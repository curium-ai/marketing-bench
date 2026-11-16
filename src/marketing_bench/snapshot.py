"""Read access to a cached site: anchored text, block markup, search and a scoped HTTP server."""

from __future__ import annotations

import html as html_lib
import json
import mimetypes
import re
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

from bs4 import BeautifulSoup, Comment, NavigableString, Tag

from .models import Snapshot
from .storage import read_json

_PAGE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,119}\Z")
_ASSET_NAME = re.compile(r"[a-f0-9]{16,64}\.[A-Za-z0-9]{1,8}\Z")
_BLOCK_TAGS = {
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "p",
    "li",
    "dt",
    "dd",
    "blockquote",
    "pre",
    "figcaption",
    "caption",
    "address",
    "summary",
    "label",
    "button",
    "div",
    "section",
    "article",
    "header",
    "footer",
    "nav",
    "main",
    "aside",
    "body",
}
CSP = "default-src 'none'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; font-src 'self'; media-src 'self'; connect-src 'none'; form-action 'none'; frame-src 'none'; base-uri 'none'; object-src 'none'"


def _normalized_text(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip()


def _text_groups(soup: BeautifulSoup) -> list[tuple[Tag, str]]:
    """Group each visible text node once, keeping table rows in a single passage."""
    groups: OrderedDict[int, tuple[Tag, list[str]]] = OrderedDict()
    for node in soup.descendants:
        if not isinstance(node, NavigableString) or isinstance(node, Comment):
            continue
        if not _normalized_text(str(node)):
            continue
        ancestors = [p for p in node.parents if isinstance(p, Tag)]
        if any(
            p.name in {"head", "script", "style", "noscript", "template"}
            or p.has_attr("data-snapshot-ui")
            for p in ancestors
        ):
            continue
        owner = next((p for p in ancestors if p.name == "tr"), None)
        if owner is None:
            owner = next((p for p in ancestors if p.name in _BLOCK_TAGS), node.parent)
        if owner is None or owner.name == "[document]":
            continue
        key = id(owner)
        if key not in groups:
            groups[key] = (owner, [])
        groups[key][1].append(str(node))
    return [(tag, _normalized_text(" ".join(parts))) for tag, parts in groups.values()]


def materialize_html(html: str) -> str:
    """Render known server-supplied article data without executing any JavaScript.

    Some help centers ship their authored CMS article as Next.js hydration data. Materialize
    only its documented-by-payload title/body/card structure, never arbitrary script
    strings or inferred content. Other sites retain their original rendered DOM.
    """
    soup = BeautifulSoup(html, "html.parser")
    payload = soup.find("script", id="__NEXT_DATA__")
    if payload is None or soup.find(attrs={"data-materialized-article": True}):
        return html
    try:
        data = json.loads(payload.get_text())
        article = (
            data.get("props", {}).get("pageProps", {}).get("articleData", {}).get("cmsPost", {})
        )
    except (json.JSONDecodeError, AttributeError, TypeError):
        return html
    if not isinstance(article, dict) or not article.get("cards") or soup.body is None:
        return html
    first_body = next(
        (
            card.get("body", "")
            for card in article["cards"]
            if isinstance(card, dict) and card.get("body")
        ),
        "",
    )
    body_text = BeautifulSoup(first_body, "html.parser").get_text(" ", strip=True)
    if body_text and _normalized_text(body_text[:100]) in _normalized_text(
        soup.body.get_text(" ", strip=True)
    ):
        return html
    main = soup.new_tag(
        "main",
        attrs={
            "data-materialized-article": "",
            "style": "display:block;position:relative;padding:2rem;max-width:80rem;margin:auto;background:white;color:black",
        },
    )
    if article.get("title"):
        heading = soup.new_tag("h1")
        heading.string = str(article["title"])
        main.append(heading)

    def append_cards(cards: list[dict], depth: int = 2) -> None:
        for card in cards:
            if not isinstance(card, dict):
                continue
            for key in ("title", "subtitle"):
                value = card.get(key)
                if value:
                    heading = soup.new_tag(f"h{min(depth, 6)}")
                    heading.string = BeautifulSoup(str(value), "html.parser").get_text(
                        " ", strip=True
                    )
                    main.append(heading)
            body = card.get("body")
            if isinstance(body, str) and body:
                fragment = BeautifulSoup(body, "html.parser")
                for child in list(fragment.contents):
                    main.append(child.extract())
            if isinstance(card.get("cards"), list):
                append_cards(card["cards"], depth + 1)

    append_cards(article["cards"])
    soup.body.insert(0, main)
    return str(soup)


_CHROME = {"nav", "header", "footer", "aside"}


def in_page_chrome(element) -> bool:
    """Site navigation, headers, footers and the snapshot's own additions: everything outside page
    content."""
    return any(
        node.name in _CHROME
        or "navigation" in str(node.get("role", "")).split()
        or node.has_attr("data-snapshot-ui")
        or node.has_attr("data-snapshot-metadata")
        for node in [element, *element.parents]
        if node.name
    )


def _assign_anchors(soup: BeautifulSoup) -> None:
    seen: set[str] = set()
    for count, (tag, _) in enumerate(_text_groups(soup), 1):
        anchor = str(tag.get("data-page-anchor") or f"block-{count:04d}")
        if anchor in seen or not re.fullmatch(r"[A-Za-z0-9_-]+", anchor):
            anchor = f"block-{count:04d}"
            while anchor in seen:
                anchor += "x"
        tag["data-page-anchor"] = anchor
        if not tag.get("id"):
            tag["id"] = anchor
        seen.add(anchor)


_MARKUP_LIMIT = 6000
_DROPPED_TAGS = ("script", "style", "noscript", "template", "svg")
_CAPTURE_LINK_TITLES = ("Uncached internal link:", "External link disabled:")
_CACHED_HREF = re.compile(r"/pages/([A-Za-z0-9][A-Za-z0-9_-]{0,119})\.html(#.*)?")


_CAPTURE_ATTRIBUTES = (
    "data-page-anchor",
    "data-link-status",
    "data-original-url",
    "data-snapshot-ui",
    "data-snapshot-metadata",
    "data-materialized-article",
)
_DISABLED_FORM = "Disabled form in cached snapshot"
_FORM_CONTROLS = {"input", "button", "select", "textarea", "option", "fieldset"}


def original_tag(tag: Tag) -> str:
    """The tag's name on the live page: the capture renders every form as a marked div."""
    if tag.name == "div" and tag.get("aria-label") == _DISABLED_FORM:
        return "form"
    return tag.name


def original_attributes(tag: Tag, page_urls: dict[str, str]) -> dict:
    """A tag's attributes as the live page had them: the capture's own anchors, markers,
    disabled-form flags and link rewriting are removed or undone; everything else is kept."""
    attrs = dict(tag.attrs)
    if attrs.get("id") is not None and attrs.get("id") == attrs.get("data-page-anchor"):
        attrs.pop("id")
    rewritten = "data-link-status" in attrs or "data-original-url" in attrs
    original = attrs.get("data-original-url")
    for key in _CAPTURE_ATTRIBUTES:
        attrs.pop(key, None)
    if attrs.get("aria-label") == _DISABLED_FORM:
        attrs.pop("aria-label")
    # The capture writes these as "disabled" and "open"; a live page's own flags are almost
    # always bare (parsed as ""), so an XHTML-style disabled="disabled" is the only loss.
    if tag.name in _FORM_CONTROLS and attrs.get("disabled") == "disabled":
        attrs.pop("disabled")
    if tag.name == "details" and attrs.get("open") == "open":
        attrs.pop("open")
    if tag.name != "a":
        return attrs
    if rewritten:
        if attrs.get("aria-disabled") == "true":
            attrs.pop("aria-disabled")
        if str(attrs.get("title", "")).startswith(_CAPTURE_LINK_TITLES):
            attrs.pop("title")
        if original:
            attrs["href"] = original
    elif cached := _CACHED_HREF.fullmatch(str(attrs.get("href", ""))):
        if url := page_urls.get(cached.group(1)):
            attrs["href"] = url + (cached.group(2) or "")
    return attrs


def _clean_markup(
    tag: Tag, page_urls: dict[str, str], anchors: frozenset[str] = frozenset()
) -> str:
    """One block's live markup, without scripts or event handlers. A nested block in `anchors`
    owns its own text, as read_page credits it, so it shows as a comment naming its anchor."""
    fragment = BeautifulSoup(str(tag), "html.parser")
    root = fragment.find(True)
    for node in root.find_all(attrs={"data-page-anchor": True}) if root else []:
        if node["data-page-anchor"] in anchors:
            node.replace_with(Comment(f" {node['data-page-anchor']} "))
    for node in fragment.find_all(_DROPPED_TAGS):
        node.decompose()
    for node in fragment.find_all(attrs={"data-snapshot-ui": True}):
        node.decompose()
    for node in fragment.find_all(True):
        node.name = original_tag(node)
        node.attrs = {
            key: value
            for key, value in original_attributes(node, page_urls).items()
            if not key.startswith("on")
        }
    return str(fragment)


def build_text(html: str, page_id: str, title: str, source_url: str) -> dict:
    soup = BeautifulSoup(html, "html.parser")
    _assign_anchors(soup)
    blocks = [
        {"anchor": str(tag["data-page-anchor"]), "text": text, "tag": tag.name}
        for tag, text in _text_groups(soup)
    ]
    return {
        "page_id": page_id,
        "title": title,
        "source_url": source_url,
        "blocks": blocks,
        "text": "\n\n".join(block["text"] for block in blocks),
    }


class SnapshotView:
    def __init__(self, root: Path):
        self.root = Path(root).resolve(strict=True)
        manifest_path = self._contained(self.root / "manifest.json")
        self.manifest = Snapshot.model_validate(read_json(manifest_path))
        self._pages = {page.page_id: page for page in self.manifest.pages}
        self._content_offsets: dict[str, int] = {}
        if len(self._pages) != len(self.manifest.pages):
            raise ValueError("Snapshot manifest contains duplicate page IDs")
        if any(not _PAGE_ID.fullmatch(page_id) for page_id in self._pages):
            raise ValueError("Snapshot manifest contains an unsafe page ID")
        if self.manifest.entry_page_id not in self._pages:
            raise ValueError("Snapshot entry page is missing")

    def _contained(self, path: Path) -> Path:
        resolved = path.resolve(strict=True)
        if not resolved.is_relative_to(self.root):
            raise ValueError("Snapshot path escapes the selected snapshot")
        return resolved

    def index(self) -> list[dict]:
        return [
            {"page_id": page.page_id, "title": page.title, "source_url": page.source_url}
            for page in self.manifest.pages
        ]

    def html(self, page_id: str) -> str:
        if not _PAGE_ID.fullmatch(page_id) or page_id not in self._pages:
            raise ValueError("Unknown or invalid page ID")
        path = self._contained(self.root / "pages" / f"{page_id}.html")
        return path.read_text(encoding="utf-8")

    def _text(self, page_id: str) -> dict:
        content = self.html(page_id)
        page = self._pages[page_id]
        # HTML is the authoritative audit surface, preventing stale extraction after edits.
        return build_text(content, page_id, page.title, page.source_url)

    def read_html(self, page_id: str, anchor: str, context: int = 1) -> dict:
        """Cleaned markup of one anchored block and its neighboring blocks."""
        if type(context) is not int or not 0 <= context <= 3:
            raise ValueError("context must be 0..3")
        soup = BeautifulSoup(self.html(page_id), "html.parser")
        _assign_anchors(soup)
        tags = [tag for tag, _ in _text_groups(soup)]
        index = next((i for i, tag in enumerate(tags) if tag["data-page-anchor"] == anchor), None)
        if index is None:
            raise ValueError("Unknown anchor for this page")
        anchors = frozenset(str(tag["data-page-anchor"]) for tag in tags)
        page_urls = {p.page_id: p.source_url for p in self.manifest.pages}
        blocks = []
        for tag in tags[max(0, index - context) : index + context + 1]:
            markup = _clean_markup(tag, page_urls, anchors)
            blocks.append(
                {
                    "anchor": tag["data-page-anchor"],
                    "parent": tag.parent.name if isinstance(tag.parent, Tag) else None,
                    "html": markup[:_MARKUP_LIMIT],
                    "truncated": len(markup) > _MARKUP_LIMIT,
                }
            )
        return {"page_id": page_id, "anchor": anchor, "blocks": blocks}

    def read_page(self, page_id: str, offset: int = 0, limit: int = 20000) -> dict:
        if offset < 0 or limit < 1 or limit > 100000:
            raise ValueError("offset must be nonnegative and limit must be 1..100000")
        result = self._text(page_id)
        page = self._pages[page_id]
        result.update(
            {
                "captured_at": page.captured_at,
                "published_at": page.published_at,
                "updated_at": page.updated_at,
                "context": page.context,
                "final_url": page.final_url,
            }
        )
        full_text = result["text"]
        end = min(offset + limit, len(full_text))
        blocks = []
        position = 0
        for block in result["blocks"]:
            block_end = position + len(block["text"])
            if block_end > offset and position < end:
                start_in_block = max(0, offset - position)
                end_in_block = min(len(block["text"]), end - position)
                blocks.append({**block, "text": block["text"][start_in_block:end_in_block]})
            position = block_end + 2
        return {
            **result,
            "text": full_text[offset:end],
            "blocks": blocks,
            "offset": offset,
            "next_offset": end if end < len(full_text) else None,
            "total_chars": len(full_text),
            "main_content_offset": self.main_content_offset(page_id),
        }

    def main_content_offset(self, page_id: str) -> int:
        """Where the page's own content starts: its first block outside site navigation,
        within the page's main element when it has one."""
        if page_id not in self._content_offsets:
            soup = BeautifulSoup(self.html(page_id), "html.parser")
            main = soup.find("main") or soup.find(attrs={"role": "main"})
            position, start = 0, 0
            for block in self._text(page_id)["blocks"]:
                element = soup.find(attrs={"data-page-anchor": block["anchor"]})
                if (
                    element is not None
                    and not in_page_chrome(element)
                    and (main is None or element is main or main in element.parents)
                ):
                    start = position
                    break
                position += len(block["text"]) + 2
            self._content_offsets[page_id] = start
        return self._content_offsets[page_id]

    def search(self, query: str) -> list[dict]:
        terms = _normalized_text(query).casefold().split()
        if not terms:
            return []
        if len(query) > 500:
            raise ValueError("Search query is too long")
        hits = []
        for page in self.manifest.pages:
            text = self._text(page.page_id)
            for block in text["blocks"]:
                lower = block["text"].casefold()
                if all(term in lower for term in terms):
                    first = min(lower.find(term) for term in terms)
                    start = max(0, first - 120)
                    hits.append(
                        {
                            "page_id": page.page_id,
                            "title": page.title,
                            "anchor": block["anchor"],
                            "snippet": block["text"][start : start + 600],
                        }
                    )
                    if len(hits) >= 50:
                        return hits
        return hits


def snapshot_handler(root: Path) -> type[BaseHTTPRequestHandler]:
    """Build a handler scoped to a single snapshot."""
    view = SnapshotView(root)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:
            return

        def do_GET(self) -> None:
            try:
                split = urlsplit(self.path)
                path = unquote(split.path)
                if ".." in path.split("/") or "\\" in path or "\x00" in path:
                    raise ValueError("Invalid path")
                query = parse_qs(split.query)
                content_type = "application/json; charset=utf-8"
                if path == "/":
                    title = html_lib.escape(view.manifest.brand_name)
                    entries = "".join(
                        f'<li><a href="/pages/{p["page_id"]}.html">{html_lib.escape(p["title"])}</a></li>'
                        for p in view.index()
                    )
                    body = f"<!doctype html><html><head><title>{title} - cached website</title></head><body><h1>{title}</h1><p>Audit date: {html_lib.escape(view.manifest.audit_date)}</p><ul>{entries}</ul></body></html>"
                    content_type = "text/html; charset=utf-8"
                elif path == "/index.json":
                    body = json.dumps(view.index(), ensure_ascii=False)
                elif path == "/search":
                    body = json.dumps(view.search(query.get("q", [""])[0]), ensure_ascii=False)
                elif path.startswith("/pages/") and path.endswith(".html"):
                    body = view.html(path[len("/pages/") : -5])
                    content_type = "text/html; charset=utf-8"
                elif path.startswith("/text/") and path.endswith(".json"):
                    body = json.dumps(
                        view.read_page(
                            path[len("/text/") : -5],
                            int(query.get("offset", ["0"])[0]),
                            int(query.get("limit", ["100000"])[0]),
                        ),
                        ensure_ascii=False,
                    )
                elif path.startswith("/assets/"):
                    filename = path[len("/assets/") :]
                    if not _ASSET_NAME.fullmatch(filename):
                        raise ValueError("Invalid asset")
                    asset = view._contained(view.root / "assets" / filename)
                    body = asset.read_bytes()
                    content_type = mimetypes.guess_type(filename)[0] or "application/octet-stream"
                else:
                    self.send_error(404, "Resource not available in this snapshot")
                    return
                payload = body if isinstance(body, bytes) else body.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(payload)))
                self.send_header("Content-Security-Policy", CSP)
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("Referrer-Policy", "no-referrer")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(payload)
            except (ValueError, FileNotFoundError, OSError):
                self.send_error(404, "Resource not available in this snapshot")

    return Handler


def serve_snapshot(root: Path, host: str = "127.0.0.1", port: int = 8000) -> None:
    server = ThreadingHTTPServer((host, port), snapshot_handler(root))
    try:
        print(f"Serving selected snapshot at http://{host}:{server.server_port}/", flush=True)
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
