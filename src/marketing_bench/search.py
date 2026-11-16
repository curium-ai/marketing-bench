"""The web search every audited model uses: one engine, one result format, one blocklist.

Every model, from every provider, searches through the same `web_search` function tool,
backed by Parallel's Search API. The brand's domains and all web archives are excluded
twice: Parallel's `source_policy.exclude_domains` keeps the result count full, and this
module drops any remaining brand or archive URL before the model sees the results. The
runner then drops any result whose page copies a cached page, since a mirror or proxy on
another host still shows the unmodified original.
"""

from __future__ import annotations

from collections.abc import Iterable

import httpx

from .brand_domains import WEB_ARCHIVES, is_brand_url
from .config import get_provider_key

ENDPOINT = "https://api.parallel.ai/v1/search"
KEY = "PARALLEL_API_KEY"
# Pinned so a change of Parallel's default cannot change the benchmark. `advanced` gives
# the highest-quality results (about 3 s); factual checks need authoritative sources more
# than low latency.
MODE = "advanced"
RESULTS = 10
# USD per request in `advanced` mode with the default 10 results (Parallel price list, 2026-09-29).
PRICE_USD = 0.005
# Parallel accepts up to 200 excluded domains.
MAX_EXCLUDED = 200


def excluded_domains(blocked: Iterable[str]) -> list[str]:
    # Parallel excludes whole domains; an owned path (a brand's docs repository) is left to the
    # client-side filter.
    domains = sorted({domain for domain in blocked if "/" not in domain} | set(WEB_ARCHIVES))
    if len(domains) > MAX_EXCLUDED:
        raise ValueError(f"Parallel excludes at most {MAX_EXCLUDED} domains, got {len(domains)}")
    return domains


class ParallelSearch:
    name = "parallel"

    def __init__(self, api_key: str | None = None, timeout: float = 60):
        # Read on the first search, so a run that never searches needs no key.
        self.api_key = api_key
        self.timeout = timeout

    def search(self, query: str, blocked: Iterable[str]) -> dict:
        """The raw Parallel response for one query."""
        response = httpx.post(
            ENDPOINT,
            headers={"x-api-key": self.api_key or get_provider_key(KEY)},
            json={
                "objective": query,
                "search_queries": [query],
                "mode": MODE,
                # No client_model: Parallel tailors results to it, and every model must get
                # the same search.
                "advanced_settings": {
                    "max_results": RESULTS,
                    "source_policy": {"exclude_domains": excluded_domains(blocked)},
                },
            },
            timeout=self.timeout,
        )
        response.raise_for_status()
        return response.json()


def shown_results(raw: dict, blocked: Iterable[str]) -> tuple[list[dict], list[str]]:
    """The results the model sees, and the brand or archive URLs dropped from them."""
    domains = set(blocked) | set(WEB_ARCHIVES)
    shown, dropped = [], []
    for result in raw.get("results") or []:
        url = result.get("url") or ""
        if not url:
            continue
        if is_brand_url(url, domains):
            dropped.append(url)
            continue
        shown.append(
            {
                "title": result.get("title"),
                "url": url,
                "published": result.get("publish_date"),
                "excerpts": result.get("excerpts") or [],
            }
        )
    return shown, dropped
