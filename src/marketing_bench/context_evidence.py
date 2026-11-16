"""Bounded, exact evidence transport with immutable local originals.

Returned offsets refer to the original record's text, not to rendered metadata.
Archiving and transport never modify the caller's citation source record.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Callable

MAX_TEXT_CHARS = 8000
_ID = re.compile(r"^[0-9a-f]{64}$")
_METADATA = (
    "source_id",
    "url",
    "final_url",
    "available",
    "same_brand",
    "retrieved_at",
    "content_type",
    "sha256",
    "text_truncated",
    "publication_metadata",
    "error",
)


class EvidenceStore:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._delivered: set[tuple] = set()

    @staticmethod
    def _validate(offset: int, limit: int, query: str) -> None:
        if type(offset) is not int or offset < 0:
            raise ValueError("offset must be a nonnegative integer")
        if type(limit) is not int or not 1 <= limit <= MAX_TEXT_CHARS:
            raise ValueError("limit must be an integer from 1 through 8000")
        if not isinstance(query, str):
            raise ValueError("query must be a string")

    def _save(self, record: dict) -> str:
        encoded = json.dumps(
            record, sort_keys=True, ensure_ascii=False, separators=(",", ":")
        ).encode()
        record_id = hashlib.sha256(encoded).hexdigest()
        path = self.root / (record_id + ".json")
        if path.exists():
            if path.read_bytes() != encoded:
                raise ValueError("Stored evidence hash mismatch")
        else:
            path.write_bytes(encoded)
        return record_id

    def register(self, record: dict) -> str:
        """Archive a source for checkpoint recovery without implying delivery."""
        return self._save(record)

    def _load(self, record_id: str) -> dict:
        if not isinstance(record_id, str) or not _ID.fullmatch(record_id):
            raise ValueError("Unknown evidence record ID")
        path = self.root / (record_id + ".json")
        if not path.is_file() or path.is_symlink():
            raise ValueError("Unknown evidence record ID")
        encoded = path.read_bytes()
        if hashlib.sha256(encoded).hexdigest() != record_id:
            raise ValueError("Stored evidence hash mismatch")
        return json.loads(encoded)

    @staticmethod
    def _stub(record: dict, record_id: str, status: str) -> dict:
        result = {key: record[key] for key in ("source_id", "url") if key in record}
        result.update(
            record_id=record_id,
            delivery_status=status,
            total_chars=len(record.get("text", "")),
            text_omitted=True,
            retrieval="Use read_evidence(record_id, offset, limit, query) for exact archived text.",
        )
        return result

    def _preview(
        self,
        record: dict,
        record_id: str,
        offset: int,
        limit: int,
        query: str,
        max_tokens: int | None,
        estimator: Callable[[dict], int] | None,
    ) -> dict:
        self._validate(offset, limit, query)
        if max_tokens is not None and (
            type(max_tokens) is not int or max_tokens < 0 or estimator is None
        ):
            raise ValueError("max_tokens requires a nonnegative integer allowance and an estimator")
        text = record.get("text", "")
        if not isinstance(text, str):
            raise ValueError("Evidence text must be a string")
        if offset > len(text):
            raise ValueError("offset exceeds archived text length")
        start = offset
        match = text.find(query, offset) if query else -1
        if match >= 0:
            start = max(offset, match - min(500, limit // 4))
        metadata = {key: record[key] for key in _METADATA if key in record}

        def piece(size):
            end = min(len(text), start + size)
            return {
                **metadata,
                "record_id": record_id,
                "delivery_status": "excerpt",
                "text": text[start:end],
                "offset": start,
                "end": end,
                "total_chars": len(text),
                "next_offset": end if end < len(text) else None,
                "omitted_before": start,
                "omitted_after": len(text) - end,
                "excerpt_truncated": start > 0 or end < len(text),
                "query_found": match >= 0 if query else None,
                "retrieval": "Use read_evidence(record_id, offset, limit, query) for additional exact text.",
            }

        result = piece(limit)
        if max_tokens is None or estimator(result) <= max_tokens:
            return result
        # Estimator may include tool framing; do not assume characters equal tokens.
        low, high, best = 1, min(limit, len(text) - start), None
        while low <= high:
            mid = (low + high) // 2
            candidate = piece(mid)
            if estimator(candidate) <= max_tokens:
                best, low = candidate, mid + 1
            else:
                high = mid - 1
        return best if best is not None else self._stub(record, record_id, "deferred")

    def deliver(
        self,
        record: dict,
        *,
        query: str = "",
        offset: int = 0,
        limit: int = MAX_TEXT_CHARS,
        max_tokens: int | None = None,
        estimator: Callable[[dict], int] | None = None,
    ) -> dict:
        self._validate(offset, limit, query)
        record_id = self._save(record)
        text = record.get("text", "")
        if not isinstance(text, str):
            raise ValueError("Evidence text must be a string")
        key = (
            record.get("url", record.get("final_url", "")),
            hashlib.sha256(text.encode()).hexdigest(),
            offset,
            limit,
            query,
        )
        if key in self._delivered:
            return self._stub(record, record_id, "duplicate")
        result = self._preview(record, record_id, offset, limit, query, max_tokens, estimator)
        if result["delivery_status"] == "excerpt":
            self._delivered.add(key)
        return result

    def read_evidence(
        self,
        record_id: str,
        offset: int = 0,
        limit: int = MAX_TEXT_CHARS,
        query: str = "",
        *,
        max_tokens: int | None = None,
        estimator: Callable[[dict], int] | None = None,
    ) -> dict:
        return self._preview(
            self._load(record_id), record_id, offset, limit, query, max_tokens, estimator
        )
