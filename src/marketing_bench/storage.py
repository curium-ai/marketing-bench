"""Small deterministic, atomic storage primitives; no secret handling here."""

import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from pydantic import BaseModel


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(value: str | bytes) -> str:
    return hashlib.sha256(value.encode("utf-8") if isinstance(value, str) else value).hexdigest()


def write_json(path: Path, value) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(value, BaseModel):
        value = value.model_dump(mode="json")
    content = json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    fd, name = tempfile.mkstemp(prefix=".tmp-", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


_QUOTE_FOLD = str.maketrans(
    {"\u201c": '"', "\u201d": '"', "\u2018": "'", "\u2019": "'", "`": None, "*": None}
    # Invisible characters a capture keeps (heading permalinks, soft hyphens) that no one
    # can type into a quote.
    | dict.fromkeys(["\u2060", "\u200b", "\u200c", "\u200d", "\ufeff", "\u00ad"])
)


def quote_form(text: str) -> str:
    return "".join(text.translate(_QUOTE_FOLD).split())


def quote_in(quote: str, text: str) -> bool:
    """Exact quote match that ignores spacing, quote-mark style and Markdown emphasis.

    Archived HTML text puts spaces around inline elements ("[ RFC2617 ]", "Brand ™"), and
    quotes copied from rendered search results carry straight quotes, backticks and bullets.
    The words and their order must still match exactly.
    """
    needle = quote_form(quote)
    return bool(needle) and needle in quote_form(text)


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))
