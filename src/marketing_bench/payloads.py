"""Compact, neutral agent views over the same complete snapshot passages.

The snapshot's canonical text/HTML stays unchanged. Only the transport representation
changes: each piece of text appears once, retaining paragraph IDs and semantic tags.
"""

from __future__ import annotations

import re

HEADING_PREFIXES = {f"h{level}": "#" * level + " " for level in range(1, 7)}
# Row markers agent_page_payload adds; a quote copied from that view may carry them.
_ROW_MARKER = re.compile(r"(?m)^[ \t]*(?:#{1,6} |\[(?:li|dt|dd|table row)\] ?)")


def without_row_markers(quote: str) -> str:
    """The quote as page text: the transport's row markers removed."""
    return _ROW_MARKER.sub("", quote)


def agent_page_payload(page: dict) -> dict:
    result = {key: value for key, value in page.items() if key not in {"blocks", "text"}}
    if "blocks" not in page:
        result["text"] = page.get("text", "")
    else:
        rows = []
        for block in page["blocks"]:
            tag = block.get("tag", "p")
            prefix = HEADING_PREFIXES.get(tag, "")
            if tag == "tr":
                prefix = "[table row] "
            elif tag in {"li", "dt", "dd"}:
                prefix = f"[{tag}] "
            rows.append(f"[{block['anchor']}] {prefix}{block['text']}")
        result["text"] = "\n".join(rows)
    result["text_format"] = "anchored-text-v2"
    return result


class PageCoverage:
    """Track retrieved character intervals without counting repeated reads twice."""

    def __init__(self):
        self.pages: dict[str, dict] = {}

    def add(self, page: dict) -> None:
        page_id = page["page_id"]
        total = page.get("total_chars", len(page.get("text", "")))
        offset = page.get("offset", 0)
        end = min(total, offset + len(page.get("text", "")))
        if end <= offset:
            return
        entry = self.pages.setdefault(page_id, {"total_chars": total, "intervals": []})
        entry["intervals"].append((offset, end))
        entry["intervals"].sort()
        merged = []
        for left, right in entry["intervals"]:
            if merged and left <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(right, merged[-1][1]))
            else:
                merged.append((left, right))
        entry["intervals"] = merged

    def summary(self) -> dict:
        return {
            page_id: {
                **entry,
                "chars_read": sum(end - start for start, end in entry["intervals"]),
                "fraction_read": sum(end - start for start, end in entry["intervals"])
                / entry["total_chars"],
                "complete": entry["intervals"] == [(0, entry["total_chars"])],
            }
            for page_id, entry in sorted(self.pages.items())
        }
