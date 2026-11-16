"""How each text block looks on screen: the cached page rendered with the site's own CSS.

Markup alone cannot say whether a tag change is visible, because a site can style an h1
exactly like a paragraph. The on-screen style of a block (font size, weight and display)
answers that when the grader judges a claim about one.
"""

from __future__ import annotations

import threading
from contextlib import contextmanager
from http.server import ThreadingHTTPServer
from pathlib import Path

from playwright.sync_api import sync_playwright

from .snapshot import SnapshotView, snapshot_handler
from .storage import read_json, write_json

RENDER_VERSION = "rendered-style-v1"
_STYLES_JS = """() => Object.fromEntries([...document.querySelectorAll('[data-page-anchor]')].map(
  (e) => { const s = getComputedStyle(e);
           return [e.dataset.pageAnchor, {font_size: s.fontSize, font_weight: s.fontWeight, display: s.display}]; }))"""


@contextmanager
def _served(snapshot_dir: Path):
    server = ThreadingHTTPServer(("127.0.0.1", 0), snapshot_handler(snapshot_dir))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()


def render_styles(snapshot_dir: Path) -> dict[str, dict]:
    """Every block's on-screen style, per page."""
    snapshot_dir = Path(snapshot_dir)
    view = SnapshotView(snapshot_dir)
    styles = {}
    with _served(snapshot_dir) as base, sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        tab = browser.new_page(viewport={"width": 1280, "height": 900})
        for page in view.manifest.pages:
            tab.goto(f"{base}/pages/{page.page_id}.html", wait_until="load")
            styles[page.page_id] = tab.evaluate(_STYLES_JS)
        browser.close()
    return styles


def snapshot_styles(snapshot_dir: Path, path: Path) -> dict[str, dict]:
    """Rendered once per snapshot and cached at `path`, outside the unchanged snapshot."""
    path = Path(path)
    if path.exists() and read_json(path).get("version") == RENDER_VERSION:
        return read_json(path)["pages"]
    styles = render_styles(snapshot_dir)
    write_json(path, {"version": RENDER_VERSION, "pages": styles})
    return styles
