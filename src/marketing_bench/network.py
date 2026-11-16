"""Bounded HTTP retrieval of public web pages, for the agent's fetch_external tool."""

from __future__ import annotations

import ipaddress
import socket
import time
from dataclasses import dataclass
from urllib.parse import urljoin, urlsplit, urlunsplit

import httpx

from .storage import utc_now


class FetchError(ValueError):
    """A resource could not be retrieved within the permitted network boundary."""


class _TransientFetchError(FetchError):
    """A timeout, connection failure, 429 or 5xx that one retry may clear."""


HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; MarketingBench/0.4; public website research)",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}
RETRY_BACKOFF_SECONDS = 2.0


@dataclass(frozen=True)
class FetchResult:
    url: str
    final_url: str
    redirects: list[str]
    status_code: int
    content_type: str
    content: bytes
    fetched_at: str

    @property
    def text(self) -> str:
        encoding = "utf-8"
        for part in self.content_type.split(";")[1:]:
            if part.strip().lower().startswith("charset="):
                encoding = part.split("=", 1)[1].strip(" \"'")
        try:
            return self.content.decode(encoding, errors="replace")
        except LookupError:
            return self.content.decode("utf-8", errors="replace")


def normalize_url(url: str) -> str:
    """Remove fragments and normalize the origin without altering URL semantics."""
    parts = urlsplit(url)
    if parts.scheme.lower() not in {"http", "https"} or not parts.hostname:
        raise FetchError("Only absolute HTTP(S) URLs are supported")
    if parts.username is not None or parts.password is not None:
        raise FetchError("URLs with credentials are not supported")
    try:
        port = parts.port
    except ValueError as exc:
        raise FetchError("Invalid URL port") from exc
    host = parts.hostname.encode("idna").decode("ascii").lower()
    if ":" in host:
        host = f"[{host}]"
    authority = host
    if port is not None and (parts.scheme.lower(), port) not in {("http", 80), ("https", 443)}:
        authority += f":{port}"
    return urlunsplit((parts.scheme.lower(), authority, parts.path or "/", parts.query, ""))


def validate_public_url(url: str) -> str:
    normalized = normalize_url(url)
    parts = urlsplit(normalized)
    try:
        addresses = socket.getaddrinfo(
            parts.hostname,
            parts.port or (443 if parts.scheme == "https" else 80),
            type=socket.SOCK_STREAM,
        )
    except OSError as exc:
        raise FetchError(f"DNS resolution failed for {parts.hostname}") from exc
    if not addresses:
        raise FetchError("DNS returned no addresses")
    for address in addresses:
        try:
            parsed = ipaddress.ip_address(address[4][0].split("%", 1)[0])
        except ValueError as exc:
            raise FetchError("Invalid resolved address") from exc
        mapped = getattr(parsed, "ipv4_mapped", None)
        if not parsed.is_global or (mapped is not None and not mapped.is_global):
            raise FetchError("Only public Internet addresses may be fetched")
    return normalized


def fetch_url(
    url: str,
    timeout: float = 30,
    max_bytes: int = 8_000_000,
    retries: int = 1,
) -> FetchResult:
    """Fetch a bounded resource, validating every redirect and rejecting HTTP errors.

    No environment proxy, cookies, credentials or authorization headers are inherited.
    DNS validation is an application guard; untrusted execution should additionally use
    an egress-filtered network to prevent DNS rebinding at the transport boundary.
    Timeouts, connection errors, 429 and 5xx are retried ``retries`` times after a short
    backoff; 403, 404 and other client errors fail immediately.
    """
    for attempt in range(retries + 1):
        try:
            return _fetch_once(url, timeout, max_bytes)
        except _TransientFetchError as exc:
            if attempt == retries:
                raise FetchError(str(exc)) from exc
            time.sleep(RETRY_BACKOFF_SECONDS)
    raise AssertionError("unreachable")


def _fetch_once(url: str, timeout: float, max_bytes: int) -> FetchResult:
    if max_bytes < 1:
        raise ValueError("max_bytes must be positive")
    original = normalize_url(url)
    current = original
    redirects: list[str] = []
    try:
        with httpx.Client(
            timeout=timeout,
            follow_redirects=False,
            trust_env=False,
            headers=HEADERS,
        ) as client:
            for _ in range(11):
                current = validate_public_url(current)
                with client.stream("GET", current) as response:
                    if response.status_code in {301, 302, 303, 307, 308}:
                        location = response.headers.get("location")
                        if not location:
                            raise FetchError("Redirect response has no Location header")
                        following = normalize_url(urljoin(current, location))
                        if following == current or following in redirects:
                            raise FetchError("Redirect loop")
                        redirects.append(current)
                        current = following
                        continue
                    if response.status_code == 429 or response.status_code >= 500:
                        raise _TransientFetchError(f"HTTP {response.status_code} for {current}")
                    if response.status_code >= 400:
                        raise FetchError(f"HTTP {response.status_code} for {current}")
                    if response.status_code < 200 or response.status_code >= 300:
                        raise FetchError(f"Unexpected HTTP {response.status_code}")
                    chunks: list[bytes] = []
                    size = 0
                    for chunk in response.iter_bytes():
                        size += len(chunk)
                        if size > max_bytes:
                            raise FetchError(f"Response exceeds {max_bytes} bytes")
                        chunks.append(chunk)
                    return FetchResult(
                        url=original,
                        final_url=current,
                        redirects=redirects,
                        status_code=response.status_code,
                        content_type=response.headers.get("content-type", ""),
                        content=b"".join(chunks),
                        fetched_at=utc_now(),
                    )
            raise FetchError("Too many redirects")
    except httpx.TransportError as exc:
        raise _TransientFetchError(f"HTTP retrieval failed: {type(exc).__name__}") from exc
    except httpx.HTTPError as exc:
        raise FetchError(f"HTTP retrieval failed: {type(exc).__name__}") from exc
