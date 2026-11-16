"""Which URLs belong to the audited brand.

A brand owns the registrable domain (eTLD+1, public-suffix aware) of every host its
snapshot was captured from, plus any `owned_domains` listed in its task file, each with
all subdomains. An owned entry may carry a path, such as
`github.com/<org>` for a docs site published from a public repository: it then owns that
path and everything under it on that host. A factual defect is proved only by a source
outside these domains.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from urllib.parse import urlsplit

import tldextract

from .models import Snapshot
from .storage import read_json

# Web archives and caches replay a brand's pages as captured, so they are blocked with it.
WEB_ARCHIVES = (
    "web.archive.org",
    "archive.org",
    "archive.ph",
    "archive.today",
    "archive.is",
    "archive.li",
    "archive.vn",
    "archive.md",
    "archive.fo",
    "webcache.googleusercontent.com",
    "cachedview.nl",
    "ghostarchive.org",
    "arquivo.pt",
    "mementoweb.org",
)

# The bundled public-suffix snapshot, with private suffixes such as github.io: no network
# fetch and no disk cache at runtime.
_EXTRACT = tldextract.TLDExtract(
    suffix_list_urls=(), cache_dir=None, include_psl_private_domains=True
)


def url_host(value: str) -> str:
    """Lowercase host of a URL or bare host; empty when the value does not parse."""
    text = value.strip()
    try:
        host = urlsplit(text if "://" in text else "//" + text).hostname or ""
    except ValueError:
        return ""
    return host.lower().rstrip(".")


def registrable_domain(value: str) -> str:
    """The eTLD+1 of a URL or host; a host without a public suffix is its own domain."""
    host = url_host(value)
    return (_EXTRACT(host).top_domain_under_public_suffix or host) if host else ""


def _owned(value: str) -> str:
    """An owned entry as `host` or `host/path`."""
    text = value.strip()
    path = urlsplit(text if "://" in text else "//" + text).path.strip("/").lower()
    host = url_host(text)
    return f"{host}/{path}" if host and path else host


def brand_domains(urls: Iterable[str], owned: Iterable[str] = ()) -> frozenset[str]:
    """Registrable domains of captured URLs; operator-listed owned entries are taken as given."""
    captured = (registrable_domain(value) for value in urls)
    return frozenset(filter(None, [*captured, *(_owned(value) for value in owned)]))


def is_brand_url(url: str, domains: Iterable[str]) -> bool:
    host = url_host(url)
    if not host:
        return False
    path = urlsplit(url.strip()).path.lower().rstrip("/") + "/"
    for domain in domains:
        owned_host, _, owned_path = domain.partition("/")
        if (host == owned_host or host.endswith("." + owned_host)) and (
            not owned_path or path.startswith(f"/{owned_path}/")
        ):
            return True
    return False


def snapshot_brand_domains(snapshot_dir: Path, owned: Iterable[str] = ()) -> frozenset[str]:
    """Captured hosts of a snapshot, plus the brand's owned domains."""
    manifest = Snapshot.model_validate(read_json(Path(snapshot_dir) / "manifest.json"))
    return brand_domains(
        [url for page in manifest.pages for url in (page.source_url, page.final_url)], owned
    )
