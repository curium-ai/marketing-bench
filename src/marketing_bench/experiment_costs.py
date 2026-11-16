"""The spend ledger: persistent, concurrency-safe cost admission and estimates per run.

The ledger never stores prompts or credentials. Costs are estimates from response usage and
published standard prices. A call whose outcome is unknown keeps its full reservation.
"""

from __future__ import annotations

import json
import math
import sqlite3
import uuid
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

from .agent import _input_estimate, as_dict, error_message
from .providers import SpendLimitError, is_openai, openai_model
from .search import MODE as SEARCH_MODE
from .search import PRICE_USD as SEARCH_PRICE_USD
from .storage import utc_now

PRICING_DATE = "2026-09-23"
PRICING_SOURCE = (
    "https://developers.openai.com/api/docs/pricing; other providers: their published prices"
)
# USD / million: ordinary input, cache read, output, cache-write multiplier.
RATES = {
    "gpt-5-nano": (0.05, 0.005, 0.40, 1.0),
    "gpt-5.4-mini": (0.75, 0.075, 4.50, 1.0),
    "gpt-5.6-terra": (2.0, 0.20, 12.0, 1.25),
    "gpt-5.6-sol": (4.0, 0.40, 20.0, 1.25),
    "gpt-5.6": (4.0, 0.40, 20.0, 1.25),
    "gpt-6-astra": (10.0, 1.0, 50.0, 1.25),
    "gpt-6-sol": (2.0, 0.20, 10.0, 1.25),
    "gpt-6-luna": (0.10, 0.01, 0.50, 1.25),
    # Other providers, keyed by their provider-prefixed name.
    "anthropic/claude-fable-5-1": (10.0, 0.25, 50.0, 1.25),
    "anthropic/claude-opus-5-5": (4.0, 0.20, 20.0, 1.25),
    "anthropic/claude-sonnet-5-5": (2.0, 0.10, 10.0, 1.25),
    "anthropic/claude-haiku-5-5": (0.10, 0.01, 0.50, 1.25),
    "gemini/gemini-3.8-flash": (0.75, 0.075, 3.75, 1.0),
    # Launch price until 2026-11-30; standard from December 1 is double.
    "gemini/gemini-4-argon": (2.0, 0.20, 10.0, 1.0),
    "xai/grok-4.7": (2.0, 0.50, 6.0, 1.0),
    "meta/muse-spark-1.3": (1.25, 0.15, 4.25, 1.0),
    "meta/muse-wonder-1.0": (4.0, 0.20, 20.0, 1.0),
}

# Prompts past a size are billed at higher rates: (prompt tokens, input multiplier, output multiplier).
LONG_PROMPT = {
    ("gpt-5.6", "gpt-6"): (272000, 2, 1.5),
    ("anthropic/claude-haiku-5-5",): (100000, 5, 5),
}


def rates(model: str):
    """USD per million tokens: input, cache read, output, and the cache-write multiplier."""
    if is_openai(model):
        model = openai_model(model)
    for name in sorted(RATES, key=len, reverse=True):
        if model == name or model.startswith(name + "-202"):
            return RATES[name]
    raise ValueError(f"No verified price configured for model {model}")


def estimate_cost(model: str, usage: dict) -> dict:
    price_in, price_cache, price_out, write_multiplier = rates(model)
    inputs, outputs = usage.get("input_tokens", 0), usage.get("output_tokens", 0)
    details = usage.get("input_tokens_details") or {}
    cache = details.get("cached_tokens", 0) or 0
    writes = details.get("cache_write_tokens", 0) or 0
    if (
        any(type(v) is not int for v in (inputs, outputs, cache, writes))
        or min(inputs, outputs, cache, writes) < 0
        or cache + writes > inputs
    ):
        raise ValueError("Inconsistent provider token usage")
    tier = next((t for prefixes, t in LONG_PROMPT.items() if model.startswith(prefixes)), None)
    long_context = bool(tier) and inputs > tier[0]
    in_multiplier, out_multiplier = tier[1:] if tier and long_context else (1, 1)
    input_cost = (
        (
            (inputs - cache - writes) * price_in
            + cache * price_cache
            + writes * price_in * write_multiplier
        )
        * in_multiplier
        / 1e6
    )
    output_cost = outputs * price_out * out_multiplier / 1e6
    # A missing cache-write field could hide a surcharge; keep that liability.
    uncertain_cache = (
        max(0, write_multiplier - 1) * (inputs - cache) * price_in * in_multiplier / 1e6
        if "cache_write_tokens" not in details
        else 0
    )
    amount = input_cost + output_cost
    return {
        "estimated_usd": amount,
        "conservative_usd": amount + uncertain_cache,
        "input_usd": input_cost,
        "output_usd": output_cost,
        "cache_write_uncertainty_usd": uncertain_cache,
        "long_context": long_context,
    }


def _cap(db) -> float:
    row = db.execute("SELECT value FROM settings WHERE key='cap_usd'").fetchone()
    if row is None:
        raise ValueError("Set a spend cap with set_cap before metering calls")
    return float(row[0])


class SpendLedger:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.execute("CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT)")
            db.execute(
                "CREATE TABLE IF NOT EXISTS calls (id TEXT PRIMARY KEY, scope TEXT, model TEXT, "
                "state TEXT, reserved REAL, charged REAL, estimated REAL, record TEXT)"
            )

    @contextmanager
    def _connect(self):
        # Connection.__exit__ commits/rolls back but does not close the handle.
        # Close deterministically: GC may be delayed across long model calls.
        db = sqlite3.connect(self.path, timeout=30)
        try:
            with db:
                yield db
        finally:
            db.close()

    def set_cap(self, cap_usd: float):
        if not math.isfinite(cap_usd) or cap_usd <= 0:
            raise ValueError("Spend cap must be positive")
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            committed = db.execute("SELECT COALESCE(SUM(charged),0) FROM calls").fetchone()[0]
            if cap_usd < committed:
                raise ValueError("Spend cap cannot be below existing commitments")
            db.execute("INSERT OR REPLACE INTO settings VALUES ('cap_usd', ?)", (str(cap_usd),))

    def reserve(self, scope: str, model: str, upper_usd: float, record: dict | None = None) -> str:
        if not math.isfinite(upper_usd) or upper_usd < 0:
            raise ValueError("Cost reservation must be finite and nonnegative")
        identifier = uuid.uuid4().hex
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            cap = _cap(db)
            committed = db.execute("SELECT COALESCE(SUM(charged),0) FROM calls").fetchone()[0]
            if committed + upper_usd > cap:
                raise SpendLimitError(
                    f"Cost admission stopped: ${committed:.2f} committed, "
                    f"${upper_usd:.2f} next-request reserve, ${cap:.2f} cap"
                )
            db.execute(
                "INSERT INTO calls VALUES (?,?,?,?,?,?,?,?)",
                (
                    identifier,
                    scope,
                    model,
                    "reserved",
                    upper_usd,
                    upper_usd,
                    0,
                    json.dumps({"at": utc_now(), **(record or {})}),
                ),
            )
        return identifier

    def finish(self, identifier: str, state: str, charged: float, estimated: float, record: dict):
        if any(not math.isfinite(value) or value < 0 for value in (charged, estimated)):
            raise ValueError("Recorded costs must be finite and nonnegative")
        with self._connect() as db:
            row = db.execute("SELECT record FROM calls WHERE id=?", (identifier,)).fetchone()
            if not row:
                raise ValueError("Unknown reservation")
            db.execute(
                "UPDATE calls SET state=?,charged=?,estimated=?,record=? WHERE id=?",
                (
                    state,
                    charged,
                    estimated,
                    json.dumps({**json.loads(row[0]), **record, "finished_at": utc_now()}),
                    identifier,
                ),
            )

    def summary(self) -> dict:
        with self._connect() as db:
            db.row_factory = sqlite3.Row
            rows = [dict(row) for row in db.execute("SELECT * FROM calls")]
            cap = _cap(db)
        for row in rows:
            row["record"] = json.loads(row["record"])
        return {
            "cap_usd": cap,
            "committed_conservative_usd": sum(row["charged"] for row in rows),
            "estimated_usage_usd": sum(row["estimated"] for row in rows),
            "uncertain_or_inflight_calls": sum(
                row["state"] in ("reserved", "unknown") for row in rows
            ),
            "pricing_date": PRICING_DATE,
            "pricing_source": PRICING_SOURCE,
            "calls": rows,
        }


class MeteredClient:
    """Responses client facade; the agent and the judge share one SQLite ledger."""

    def __init__(self, client, ledger: SpendLedger, scope: str, max_input_tokens: int = 360000):
        self.client, self.ledger, self.scope = client, ledger, scope
        self.max_input_tokens = max_input_tokens
        self.responses = SimpleNamespace(create=self.create)
        self.base_url = client.base_url

    def with_options(self, **kwargs):
        return MeteredClient(
            self.client.with_options(**kwargs), self.ledger, self.scope, self.max_input_tokens
        )

    def create(self, **kwargs):
        if kwargs.get("stream"):
            raise ValueError("Streaming is not supported by the spend ledger")
        model = kwargs["model"]
        rates(model)
        output_limit = kwargs.get("max_output_tokens")
        if not output_limit or output_limit > 100000:
            raise ValueError("A bounded max_output_tokens is required")
        kwargs["service_tier"] = "default"
        estimate = _input_estimate(
            model,
            kwargs.get("instructions", ""),
            kwargs.get("input", []),
            kwargs.get("tools", []),
        )
        if estimate > self.max_input_tokens:
            raise SpendLimitError("Request exceeds the spend ledger's input admission bound")
        # Reserve the full context input ceiling, at all-cache-write long-context rates.
        # This also covers encrypted reasoning absent from local token estimates.
        writes = self.max_input_tokens
        upper = estimate_cost(
            model,
            {
                "input_tokens": writes,
                "output_tokens": output_limit,
                "input_tokens_details": {"cache_write_tokens": writes, "cached_tokens": 0},
            },
        )["conservative_usd"]
        identifier = self.ledger.reserve(
            self.scope,
            model,
            upper,
            {
                "max_input_tokens": self.max_input_tokens,
                "max_output_tokens": output_limit,
                "service_tier": "default",
                "local_input_estimate": estimate,
            },
        )
        try:
            response = self.client.responses.create(**kwargs)
        except Exception as exc:
            # Rejected requests are not successful inference. Ambiguous transport outcomes
            # keep the full liability, and are never retried implicitly.
            rejected = getattr(exc, "status_code", None) in (400, 401, 403, 404, 422, 429)
            self.ledger.finish(
                identifier,
                "rejected" if rejected else "unknown",
                0 if rejected else upper,
                0,
                {"error": error_message(exc)},
            )
            raise
        raw = as_dict(response)
        usage = raw.get("usage")
        if not usage:
            self.ledger.finish(
                identifier,
                "unknown",
                upper,
                0,
                {"response_id": raw.get("id"), "error": "Missing provider usage"},
            )
            raise ValueError("Provider response missing usage; cost remains reserved")
        # OpenAI answers with a dated snapshot name; other providers answer with a bare name
        # that no longer carries the provider, so they are priced by the requested model.
        priced = raw.get("model", model) if is_openai(model) else model
        costs = estimate_cost(priced, usage)
        overrun = (
            costs["conservative_usd"] > upper + 1e-9
            or usage.get("input_tokens", 0) > self.max_input_tokens
            or usage.get("output_tokens", 0) > output_limit
        )
        self.ledger.finish(
            identifier,
            "bound_exceeded" if overrun else "completed",
            costs["conservative_usd"],
            costs["estimated_usd"],
            {
                "response_id": raw.get("id"),
                "resolved_model": raw.get("model"),
                "usage": usage,
                "response_status": raw.get("status"),
                "cost": costs,
            },
        )
        if overrun:
            raise SpendLimitError(
                "Provider response exceeded reserved request cost or input ceiling"
            )
        return response


class MeteredSearch:
    """The audited agent's web search, recorded in the same spend ledger as model calls."""

    def __init__(self, search, ledger: SpendLedger, scope: str):
        self.inner, self.ledger, self.scope = search, ledger, scope
        self.name = search.name

    def search(self, query: str, blocked) -> dict:
        identifier = self.ledger.reserve(
            self.scope, f"search/{self.name}", SEARCH_PRICE_USD, {"mode": SEARCH_MODE}
        )
        try:
            raw = self.inner.search(query, blocked)
        except Exception as exc:
            # A failed request may still be billed, so the reservation stands.
            self.ledger.finish(
                identifier, "unknown", SEARCH_PRICE_USD, 0, {"error": error_message(exc)}
            )
            raise
        self.ledger.finish(
            identifier,
            "completed",
            SEARCH_PRICE_USD,
            SEARCH_PRICE_USD,
            {"results": len(raw.get("results") or []), "search_id": raw.get("search_id")},
        )
        return raw
