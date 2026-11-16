"""Validated, auditable working-memory checkpoints; no model or network calls."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from .models import AuditReport
from .payloads import without_row_markers

Question = Annotated[str, StringConstraints(strict=True, min_length=1, max_length=1000)]
UNKNOWN_SOURCE = "Unknown source; cite a cached page by its page ID or a fetched source by its URL"


def archived_source(records: dict[str, dict], url: str) -> dict | None:
    """The one archived source fetched from, or redirected to, this URL."""
    if url in records:
        return records[url]
    matches = [record for record in records.values() if record.get("final_url") == url]
    return matches[0] if len(matches) == 1 else None


class EvidenceReference(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    source_id: str = Field(min_length=1, max_length=512)
    quote: str = Field(min_length=1, max_length=4000)
    # A page ID or a fetched source URL. A page quote is located by the anchor of the block
    # it starts in, as findings are; an offset is a character position in the page's plain
    # text, which read_page never shows.
    anchor: str | None = Field(default=None, max_length=160)
    offset: int | None = Field(default=None, ge=0)


class Checkpoint(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    notes: str = Field(max_length=12000)
    open_questions: list[Question] = Field(max_length=20)
    report: AuditReport
    evidence: list[EvidenceReference] = Field(max_length=80)


def _quoted(quote: str, text: str) -> bool:
    return quote in text or without_row_markers(quote) in text


def _encoded(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def _hash(value):
    return hashlib.sha256(value).hexdigest()


def _copy(value):
    return json.loads(_encoded(value))


class MemoryStore:
    def __init__(self, root: Path, canonical: dict, archive):
        self.root, self.canonical, self.archive = Path(root), canonical, archive

    @staticmethod
    def _resolve_offset(text, quote, offset):
        if not quote.strip():
            raise ValueError("Evidence quote must contain non-whitespace text")
        if offset is None:
            offset = text.find(quote)
            if offset < 0:
                raise ValueError("Quote is absent from the exact source")
            if text.find(quote, offset + 1) >= 0:
                raise ValueError("Quote occurs more than once; provide its absolute offset")
        if text[offset : offset + len(quote)] != quote:
            raise ValueError("Quote does not match the exact source offset")
        return offset

    @staticmethod
    def _anchored_offset(page, anchor, quote):
        """The quote's position in the page text, found inside the named block."""
        start = 0
        for block in page["blocks"]:
            if block["anchor"] == anchor:
                position = block["text"].find(quote)
                if position < 0 or not quote.strip():
                    raise ValueError(f"Quote is absent from block {anchor}")
                return start + position
            start += len(block["text"]) + 2
        raise ValueError(f"Unknown anchor {anchor}")

    def _reference(self, ref):
        source_id, page = ref.source_id, None
        if source_id.startswith("http"):
            record = archived_source(self.archive.records, source_id)
            if record is None or not record.get("available"):
                raise ValueError("Source URL must identify one available fetched source")
            source_id = record["url"]
            text = record.get("text", "")
            if text.startswith("%PDF-"):
                raise ValueError("Archived source does not contain readable evidence text")
            recovery = {"tool": "fetch_external", "url": source_id}
            extra = {"body_sha256": record.get("sha256"), "url": source_id}
        elif source_id in self.canonical:
            page = self.canonical[source_id]
            text = page["text"]
            recovery = {"tool": "read_page", "page_id": source_id}
            extra = {}
        else:
            raise ValueError(UNKNOWN_SOURCE)
        quote = ref.quote
        # A quote copied from read_page may carry its row markers ("## ", "[li] ").
        if page is not None and quote not in text:
            quote = without_row_markers(quote)
        if page is not None and ref.anchor:
            offset = self._anchored_offset(page, ref.anchor, quote)
        else:
            offset = self._resolve_offset(text, quote, ref.offset)
        return {
            "source_id": source_id,
            "quote": quote,
            "offset": offset,
            "end": offset + len(quote),
            "source_sha256": _hash(text.encode()),
            "recovery": {**recovery, "offset": offset, "limit": min(8000, len(quote))},
            **extra,
        }

    def _unverified_findings(self, report) -> list[dict]:
        """Draft findings whose citations fail; kept as unverified notes, never discarded."""
        problems = []
        for finding in report.findings:
            try:
                self._validate_finding(finding)
            except ValueError as exc:
                problems.append({"finding_id": finding.finding_id, "reason": str(exc)})
        return problems

    def _validate_finding(self, finding):
        if not finding.locations or not finding.evidence:
            raise ValueError("Checkpoint findings require exact locations and evidence")
        pages, sites = set(), set()
        for location in finding.locations:
            page = self.canonical.get(location.page_id)
            if page is None:
                raise ValueError("Report location references an unknown snapshot page")
            if location.anchor:
                block = next(
                    (block for block in page["blocks"] if block["anchor"] == location.anchor),
                    None,
                )
                text = block["text"] if block else ""
            else:
                text = page["text"]
            if not location.quote.strip() or not _quoted(location.quote, text):
                raise ValueError("Report location quote is absent from its canonical page/anchor")
            pages.add(location.page_id)
            sites.add((location.page_id, location.anchor))
        if set(finding.affected_pages) != pages:
            raise ValueError("Affected pages must match exact report locations")
        if finding.category == "cross_page_conflict" and len(sites) < 2:
            raise ValueError("A conflict needs two snapshot passages")
        for evidence in finding.evidence:
            page = self.canonical.get(evidence.url_or_page_id)
            external = archived_source(self.archive.records, evidence.url_or_page_id)
            text = (
                page["text"]
                if page
                else (external.get("text", "") if external and external.get("available") else "")
            )
            if (
                not evidence.quote.strip()
                or not _quoted(evidence.quote, text)
                or text.startswith("%PDF-")
            ):
                raise ValueError("Report evidence quote is absent from an available exact source")

    def prepare(self, args: dict, host_state: dict) -> dict:
        checkpoint = Checkpoint.model_validate(args)
        ids = [finding.finding_id for finding in checkpoint.report.findings]
        if len(set(ids)) != len(ids):
            raise ValueError("Checkpoint finding IDs must be unique")
        # One bad citation must not discard the rest: drop it and say why.
        refs, rejected = [], []
        for ref in checkpoint.evidence:
            try:
                refs.append(self._reference(ref))
            except ValueError as exc:
                rejected.append(
                    {"source_id": ref.source_id, "quote": ref.quote[:300], "reason": str(exc)}
                )
        return {
            "version": "validated-checkpoint-v3",
            "checkpoint": checkpoint.model_dump(mode="json"),
            "validated_evidence": refs,
            "rejected_evidence": rejected,
            "unverified_findings": self._unverified_findings(checkpoint.report),
            "authoritative_host_state": _copy(host_state),
            "provenance": "Notes, questions, diagnoses and recommendations are unverified working memory. "
            "Validation establishes exact source provenance, not factual truth. "
            "Authoritative phase, coverage and candidate reports are supplied by the host.",
        }

    def commit(self, history: list, new_history: list, memory: dict) -> dict:
        # Names derive exclusively from content hashes, never model-controlled paths.
        values = {"history": history, "new_history": new_history, "memory": memory}
        encoded = {name: _encoded(value) for name, value in values.items()}
        hashes = {name: _hash(value) for name, value in encoded.items()}
        self.root.mkdir(parents=True, exist_ok=True)
        files = {}
        for name, value in encoded.items():
            filename = f"{name}-{hashes[name]}.json"
            target = self.root / filename
            if target.is_symlink():
                raise ValueError("Checkpoint archive cannot use symlinks")
            if target.exists():
                if target.read_bytes() != value:
                    raise ValueError("Checkpoint archive hash mismatch")
            else:
                with target.open("xb") as stream:
                    stream.write(value)
            files[name] = filename
        return {
            "version": "validated-checkpoint-v1",
            "hashes": hashes,
            "files": files,
            "old_history_items": len(history),
            "new_history_items": len(new_history),
        }
