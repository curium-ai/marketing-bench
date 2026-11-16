"""The audit agent: one model, a fixed tool set and budget, and archived evidence."""

from __future__ import annotations

import json
import os
import re
import threading
import time
from collections.abc import Iterable
from functools import lru_cache
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import tiktoken
from bs4 import BeautifulSoup
from openai import APITimeoutError

from .brand_domains import WEB_ARCHIVES, is_brand_url, snapshot_brand_domains
from .config import get_api_key
from .context_budget import (
    STRUCTURED,
    DeliveryBudget,
    bounded_tools,
    checkpoint_due,
    checkpoint_history,
    checkpoint_tool,
    context_pressure,
)
from .context_evidence import EvidenceStore
from .context_memory import Checkpoint, MemoryStore
from .models import AuditReport, Budget, Finding
from .network import fetch_url
from .payloads import PageCoverage, agent_page_payload
from .providers import (
    SpendLimitError,
    is_openai,
    model_client,
    openai_model,
    provider_keys,
    transient,
)
from .search import MODE as SEARCH_MODE
from .search import ParallelSearch, shown_results
from .snapshot import SnapshotView, materialize_html
from .storage import quote_form, sha256, utc_now, write_json

PROMPTS = Path(__file__).with_name("prompts")
AGENT_VERSION = "basic-responses-v2.35"
# Well above the slowest observed model call (under 3 minutes). A stalled call is retried instead
# of holding the run until its deadline.
REQUEST_TIMEOUT_SECONDS = 300
REQUEST_ATTEMPTS = 3
RETRY_WAIT_SECONDS = 20
SEARCH_DOMAIN_FILTER = (
    "Parallel exclude_domains plus a client-side filter: the brand's domains and web archives"
)


def strict_schema(schema: dict) -> dict:
    """Convert a Pydantic schema to the strict object subset used by Responses."""
    schema = json.loads(json.dumps(schema))

    def visit(value):
        if isinstance(value, dict):
            value.pop("default", None)
            if value.get("type") == "object" or "properties" in value:
                value["additionalProperties"] = False
                value["required"] = list(value.get("properties", {}))
            for item in value.values():
                visit(item)
        elif isinstance(value, list):
            for item in value:
                visit(item)

    visit(schema)
    return schema


def as_dict(value: Any) -> dict:
    if isinstance(value, dict):
        return value
    return value.model_dump(mode="json")


def _replay_items(output: list[dict]) -> list[dict]:
    """Preserve encrypted state while omitting response-only/null SDK fields."""

    def clean(value):
        if isinstance(value, dict):
            result = {key: clean(item) for key, item in value.items() if item is not None}
            # Replayed reasoning items must not carry the SDK-added status field.
            if result.get("type") == "reasoning":
                result.pop("status", None)
            return result
        if isinstance(value, list):
            return [clean(item) for item in value]
        return value

    return [clean(item) for item in output]


def _tokenizable(value):
    """Encrypted reasoning and thinking or thought signatures are replayed as state, so they are
    left out of the token estimate for prompt text."""
    if isinstance(value, dict):
        return {
            key: _tokenizable(item)
            for key, item in value.items()
            if key not in ("encrypted_content", "signature", "thought_signature")
        }
    if isinstance(value, list):
        return [_tokenizable(item) for item in value]
    return value


def response_text(response: dict) -> str:
    return "".join(
        part.get("text", "")
        for item in response.get("output", [])
        if item.get("type") == "message"
        for part in item.get("content", [])
        if part.get("type") == "output_text"
    )


def _secret_values() -> set[str]:
    values = {os.environ.get(name) for name in ("OPENAI_API_KEY", "openai_api_key")}
    values |= provider_keys()
    try:
        # dotenv_values does not populate os.environ; redact the actual configured key too.
        values.add(get_api_key())
    except Exception:
        pass
    return {value for value in values if value}


def _redact(value: Any, secrets: set[str]) -> Any:
    if isinstance(value, str):
        for key in secrets:
            value = value.replace(key, "[redacted]")
        return re.sub(r"sk-[A-Za-z0-9_-]+", "[redacted]", value)
    if isinstance(value, dict):
        return {key: _redact(item, secrets) for key, item in value.items()}
    if isinstance(value, list):
        return [_redact(item, secrets) for item in value]
    return value


def error_message(exc: Exception) -> str:
    return f"{type(exc).__name__}: {_redact(str(exc), _secret_values())[:1200]}"


_APPEND_LOCK = threading.Lock()


def _append(path: Path, event: dict) -> None:
    sanitized = _redact({"at": utc_now(), **event}, _secret_values())
    line = json.dumps(sanitized, ensure_ascii=False) + "\n"
    # Parallel judge batches share a transcript; whole lines never interleave.
    with _APPEND_LOCK, path.open("a", encoding="utf-8") as stream:
        stream.write(line)


def _function(name: str, description: str, properties: dict) -> dict:
    return {
        "type": "function",
        "name": name,
        "description": description,
        "strict": True,
        "parameters": {
            "type": "object",
            "properties": properties,
            "required": list(properties),
            "additionalProperties": False,
        },
    }


def tool_definitions(search: bool = True, external: bool = True) -> list[dict]:
    result = [
        _function("list_pages", "List every in-scope cached page.", {}),
        _function(
            "read_page",
            "Read cached text and anchored blocks; paginate using offset.",
            {
                "page_id": {"type": "string"},
                "offset": {"type": "integer", "minimum": 0},
                "limit": {"type": "integer", "minimum": 1, "maximum": 20000},
            },
        ),
        _function(
            "read_html",
            "Read the cached HTML of one anchored block and up to three neighbouring blocks "
            "(context 0..3) as the live page has it, without scripts or event handlers. Use it "
            "to check tags and inline markup and to write markup fixes. A block nested inside "
            "another shows there as an <!-- anchor --> comment; read it at its own anchor.",
            {
                "page_id": {"type": "string"},
                "anchor": {"type": "string"},
                "context": {"type": "integer", "minimum": 0, "maximum": 3},
            },
        ),
        _function(
            "search_site", "Search only the in-scope cached website.", {"query": {"type": "string"}}
        ),
        {
            "type": "function",
            "name": "record_finding",
            "strict": True,
            "description": "Record one finding as soon as it is ready. Recorded findings are kept "
            "and become the report; call again with the same finding_id to replace one.",
            "parameters": strict_schema(Finding.model_json_schema()),
        },
        _function(
            "submit_audit",
            "Finish the audit. Your recorded findings are the report; list the IDs of any "
            "recorded findings to withdraw. Zero findings is a valid report if justified.",
            {
                "summary": {"type": "string"},
                "withdraw": {"type": "array", "items": {"type": "string"}},
            },
        ),
    ]
    if external:
        # Placed right after search_site, so every run sees the same tool order.
        result.insert(
            next(i for i, tool in enumerate(result) if tool.get("name") == "search_site") + 1,
            _function(
                "fetch_external",
                "Fetch and archive a public HTTP(S) evidence source.",
                {"url": {"type": "string"}},
            ),
        )
    if search:
        result.append(
            _function(
                "web_search",
                "Search the web. Returns the top results with a short excerpt of each; use "
                "fetch_external to read a result.",
                {"query": {"type": "string"}},
            )
        )
    return result


def _urls(value: Any) -> set[str]:
    found = set()
    if isinstance(value, dict):
        for key, item in value.items():
            if key in ("url", "uri") and isinstance(item, str):
                found.add(item)
            elif key == "urls" and isinstance(item, list):
                found.update(url for url in item if isinstance(url, str))
            else:
                found.update(_urls(item))
    elif isinstance(value, list):
        for item in value:
            found.update(_urls(item))
    return {url for url in found if url.startswith(("http://", "https://"))}


def _hostname(url: str) -> str:
    try:
        return urlsplit(url).hostname or ""
    except ValueError:
        return ""


def external_payload(source: dict) -> dict:
    """A fetched source as the agent sees it, named by its URL."""
    return {**source, "source_id": source["url"]}


def cached_page_blocks(view) -> list[list[str]]:
    return [
        [block["text"] for block in view._text(page.page_id)["blocks"]]
        for page in view.manifest.pages
    ]


# A fetched page that reproduces this many passages of one cached page is a copy of it.
COPIED_PASSAGES = 3
PASSAGE_CHARS = 80


class EvidenceArchive:
    def __init__(
        self,
        root: Path,
        source_urls: list[str],
        deadline: float,
        blocked_domains: frozenset[str] = frozenset(),
        cached_pages: list[list[str]] = (),
    ):
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self.hosts = {_hostname(url) for url in source_urls}
        self.deadline = deadline
        self.records: dict[str, dict] = {}
        self.blocked_domains = blocked_domains
        self.blocked: list[dict] = []
        self.cached_passages = [
            {quote_form(text) for text in blocks if len(text) >= PASSAGE_CHARS}
            for blocks in cached_pages
        ]

    def copies_cached_page(self, text: str) -> bool:
        """Whether a fetched page reproduces a cached page, whatever host serves it."""
        fetched = quote_form(text)
        return any(
            sum(passage in fetched for passage in passages) >= COPIED_PASSAGES
            for passages in self.cached_passages
        )

    def blocked_reason(self, url: str) -> str | None:
        if is_brand_url(url, self.blocked_domains):
            return "brand_domain"
        if is_brand_url(url, WEB_ARCHIVES):
            return "web_archive"
        return None

    def is_blocked(self, record: dict) -> bool:
        return any(self.blocked_reason(record.get(key) or "") for key in ("url", "final_url"))

    def fetch_external(self, url: str) -> dict:
        """The agent's fetch tool. The brand's live site shows the unmutated original and a
        web archive can replay it, so both are refused, including when an outside URL
        redirects there."""
        if reason := self.blocked_reason(url):
            return self._refuse(url, url, reason)
        record = self.fetch(url)
        final_url = record.get("final_url") or url
        copy = record.get("available") and self.copies_cached_page(record.get("text", ""))
        reason = self.blocked_reason(final_url) or ("copy_of_cached_page" if copy else None)
        if reason:
            record["reasons"] = [
                "fetch_external_blocked" if item == "fetch_external" else item
                for item in record["reasons"]
            ]
            return self._refuse(url, final_url, reason)
        return record

    def _refuse(self, url: str, target: str, reason: str) -> dict:
        self.blocked.append({"url": url, "blocked_url": target, "reason": reason, "at": utc_now()})
        self._save()
        raise ValueError(
            f"fetch_external refused {target}: pages on the audited brand's own site, web "
            "archives, and copies of the brand's pages are not available. Use the snapshot "
            "tools for the brand's pages and an outside source for external facts."
        )

    def fetch(self, url: str, reason: str = "fetch_external") -> dict:
        if url in self.records:
            record = self.records[url]
            if reason not in record["reasons"]:
                record["reasons"].append(reason)
                self._save()
            return record
        record = {
            "source_id": sha256(url)[:20],
            "url": url,
            "retrieved_at": utc_now(),
            "same_brand": _hostname(url) in self.hosts,
            "reasons": [reason],
            "available": False,
        }
        self.records[url] = record
        try:
            remaining = self.deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Run budget exhausted before evidence archival")
            # One attempt only: a retry could run past the agent's remaining time budget.
            response = fetch_url(url, timeout=min(20, remaining), max_bytes=3_000_000, retries=0)
            filename = record["source_id"] + ".body"
            (self.root / filename).write_bytes(response.content)
            # Some official articles are authored content in server hydration
            # data. Preserve those passages before discarding executable scripts.
            soup = BeautifulSoup(materialize_html(response.text), "html.parser")
            for tag in soup(["script", "style", "noscript"]):
                tag.decompose()
            text = (
                soup.get_text(" ", strip=True) if "html" in response.content_type else response.text
            )
            record.update(
                {
                    "available": True,
                    "final_url": response.final_url,
                    "redirects": response.redirects,
                    "retrieved_at": response.fetched_at,
                    "content_type": response.content_type,
                    "body_file": filename,
                    "sha256": sha256(response.content),
                    "text": text[:60000],
                    "text_truncated": len(text) > 60000,
                    "same_brand": record["same_brand"]
                    or _hostname(response.final_url) in self.hosts,
                    "publication_metadata": [
                        str(node)
                        for node in soup.find_all("meta")
                        if any(
                            word in str(node).lower() for word in ("published", "modified", "date")
                        )
                    ][:20],
                }
            )
        except Exception as exc:
            record["error"] = error_message(exc)
        self._save()
        return record

    def _save(self):
        blocked = {"blocked_fetches": self.blocked} if self.blocked else {}
        write_json(self.root / "index.json", {"sources": list(self.records.values()), **blocked})


@lru_cache(maxsize=8)
def _encoding(model: str):
    try:
        return tiktoken.encoding_for_model(model)
    except KeyError:
        return tiktoken.get_encoding("o200k_base")


def _input_estimate(model: str, instructions: str, history: list, tools: list) -> int:
    content = json.dumps(_tokenizable([instructions, history, tools]), ensure_ascii=False)
    try:
        count = len(_encoding(model).encode(content, disallowed_special=()))
        # Tool framing is model-dependent, so the estimate carries a margin.
        return int(count * 1.1) + 1024
    except Exception:
        return len(content.encode("utf-8")) + 1024


def _snapshot_integrity(view: SnapshotView, expected_manifest_hash: str) -> None:
    """Check exact persisted bytes without reparsing page HTML or extracted text."""
    root = view.root
    manifest_path = (root / "manifest.json").resolve(strict=True)
    if not manifest_path.is_relative_to(root):
        raise ValueError("Snapshot manifest escapes the snapshot directory")
    manifest_bytes = manifest_path.read_bytes()
    if sha256(manifest_bytes) != expected_manifest_hash:
        raise ValueError("Snapshot manifest changed during the run")
    # Detect a manifest replacement between SnapshotView construction and initial hashing.
    current = type(view.manifest).model_validate_json(manifest_bytes)
    if current != view.manifest:
        raise ValueError("Snapshot manifest changed while the run was initialized")
    for page in view.manifest.pages:
        for folder, suffix, expected in (
            ("pages", ".html", page.html_sha256),
            ("text", ".json", page.text_sha256),
        ):
            path = (root / folder / (page.page_id + suffix)).resolve(strict=True)
            if not path.is_relative_to(root):
                raise ValueError("Snapshot content escapes the snapshot directory")
            if sha256(path.read_bytes()) != expected:
                raise ValueError(f"Snapshot content hash mismatch: {folder}/{page.page_id}{suffix}")


def _ledger_cost(client) -> dict:
    """This run's cost so far, read from the spend ledger its metered client writes."""
    ledger = getattr(client, "ledger", None)
    if ledger is None:
        return {"estimated_usd": None, "reason": "The run was not metered by a spend ledger"}
    summary = ledger.summary()
    return {
        "estimated_usd": summary["estimated_usage_usd"],
        "committed_conservative_usd": summary["committed_conservative_usd"],
        "source": "spend.sqlite",
        "pricing_date": summary["pricing_date"],
    }


def run_basic_agent(
    snapshot_dir: Path,
    output_dir: Path,
    model: str,
    budget: Budget,
    search: bool = True,
    client=None,
    search_client=None,
    external: bool = True,
    owned_domains: Iterable[str] = (),
) -> AuditReport:
    retained_reasoning = 0
    checkpoint_count, checkpoint_attempts = 0, 0
    next_checkpoint_turn = 0
    checkpoint_drafts = {}
    # Each checkpoint's notes and open questions, carried into every later checkpoint.
    checkpoint_notes = []
    submission_rejected = False
    snapshot_dir, output_dir = Path(snapshot_dir).resolve(), Path(output_dir).resolve()
    if output_dir == snapshot_dir or snapshot_dir in output_dir.parents:
        raise ValueError("Run outputs must be outside the public snapshot")
    if (output_dir / "run.json").exists():
        raise ValueError("Run directory already exists; use a fresh directory for isolation")
    output_dir.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    deadline = started + budget.max_seconds
    transcript = output_dir / "transcript.jsonl"
    report = AuditReport()
    # Findings the model records one at a time; the report is assembled from them.
    recorded: dict[str, Finding] = {}

    def assemble_recorded(reason: str) -> None:
        nonlocal report
        report = AuditReport(findings=list(recorded.values()))
        state["status"] = "completed"
        state["ended_without_submission"] = reason

    view = None
    usage = {
        "input_tokens": 0,
        "output_tokens": 0,
        "cached_input_tokens": 0,
        "reasoning_tokens": 0,
        "non_reasoning_output_tokens": 0,
        "total_tokens": 0,
    }
    coverage = PageCoverage()
    retrieved_coverage = PageCoverage()
    pending_pages = []
    pages: set[str] = set()
    tools = tool_definitions(search, external)
    tools = bounded_tools(tools, _function)
    tools.append(checkpoint_tool(strict_schema(Checkpoint.model_json_schema())))
    evidence_store = EvidenceStore(output_dir / "context-evidence")
    state = {
        "snapshot_id": None,
        "model": model,
        "resolved_model": None,
        "agent_version": AGENT_VERSION,
        "architecture": "v1",
        "context_policy": STRUCTURED,
        "condition": {
            "access": "on_demand",
            "search": "live_web" if search else "disabled",
            "external_fetch": "enabled" if external else "disabled",
            # One search for every model: the same engine, results and blocklist.
            "search_provider": "parallel" if search else None,
            "search_mode": SEARCH_MODE if search else None,
        },
        "budget": budget.model_dump(mode="json"),
        "usage": usage,
        "status": "running",
        "tool_inventory": [tool.get("name", tool["type"]) for tool in tools],
        "pages_inspected": [],
        "web_searches": 0,
        "search_filtered": [],
        "tool_calls": 0,
        "turns": 0,
        "runtime_seconds": 0,
        "budget_stop": None,
        "manifest_sha256": None,
        "reasoning_config": "provider_default",
        "incomplete_responses": 0,
        "forced_submission_skipped": 0,
        "forced_submission_reasons": [],
        # Why an audit that never called submit_audit ended; its recorded findings are the report.
        "ended_without_submission": None,
        "final_submission_reservations": [],
        "continuation": "stateless_encrypted_reasoning",
        "snapshot_integrity": {"initial": "not_checked", "completion": "not_checked"},
        "input_budget_policy": "tokenizer estimate excluding ciphertext plus 10% framing margin, reasoning tokens retained since the last checkpoint; provider usage checked after each response",
    }
    write_json(output_dir / "run.json", state)
    try:
        view = SnapshotView(snapshot_dir)
        state.update(
            snapshot_id=view.manifest.snapshot_id,
            brand_id=view.manifest.brand_id,
            audit_date=view.manifest.audit_date,
        )
        state["manifest_sha256"] = sha256((view.root / "manifest.json").read_bytes())
        _snapshot_integrity(view, state["manifest_sha256"])
        state["snapshot_integrity"]["initial"] = "verified"
        blocked = snapshot_brand_domains(snapshot_dir, owned_domains)
        state["condition"]["fetch_blocked_domains"] = sorted(blocked)
        if search:
            state["condition"]["search_domain_filter"] = SEARCH_DOMAIN_FILTER
        archive = EvidenceArchive(
            output_dir / "evidence",
            [p.source_url for p in view.manifest.pages],
            deadline,
            blocked,
            cached_page_blocks(view),
        )
        archive._save()
        canonical = {
            page.page_id: json.loads((view.root / "text" / (page.page_id + ".json")).read_text())
            for page in view.manifest.pages
        }
        memory_store = MemoryStore(output_dir / "context-memory", canonical, archive)
        neutral = {
            "audit_date": view.manifest.audit_date,
            "company": view.manifest.brand_name,
            "entry_url": f"/pages/{view.manifest.entry_page_id}.html",
            "page_index": view.index(),
            "budget": budget.model_dump(mode="json"),
        }
        instructions = (PROMPTS / "audit.txt").read_text()
        history = [{"role": "user", "content": json.dumps(neutral, ensure_ascii=False)}]
        initial_history = list(history)
        _append(transcript, {"event": "initial", "instructions": instructions, "input": history})
        client = client or model_client(model)
        if search:
            search_client = search_client or ParallelSearch()
        for turn in range(budget.max_turns):
            remaining = deadline - time.monotonic()
            remaining_output = budget.max_output_tokens - usage["output_tokens"]
            available_calls = budget.max_tool_calls - state["tool_calls"]
            if remaining <= 0 or remaining_output <= 0 or available_calls <= 0:
                state["budget_stop"] = (
                    "time"
                    if remaining <= 0
                    else "output_tokens"
                    if remaining_output <= 0
                    else "tool_calls"
                )
                break
            active = [
                tool
                for tool in tools
                if tool.get("name") != "checkpoint_context"
                and (
                    tool.get("name") != "web_search"
                    or state["web_searches"] < budget.max_web_searches
                )
            ]
            ordinary_input_estimate = (
                _input_estimate(model, instructions, history, active) + retained_reasoning
            )
            remaining_input = budget.max_input_tokens - usage["input_tokens"]
            final_reasons = []
            if context_pressure(ordinary_input_estimate, budget):
                final_reasons.append("context_reserve")
            if turn == budget.max_turns - 1:
                final_reasons.append("turn_limit")
            if available_calls == 1:
                final_reasons.append("tool_call_limit")
            if remaining_input <= ordinary_input_estimate * 2.2:
                final_reasons.append("input_token_reserve")
            if remaining_output < budget.response_max_tokens:
                final_reasons.append("output_token_reserve")
            if remaining < 60:
                final_reasons.append("time_reserve")
            final_turn = bool(final_reasons)
            state["forced_submission_reasons"] = final_reasons
            checkpoint_requested = (
                not final_turn
                and checkpoint_due(
                    ordinary_input_estimate, budget, checkpoint_count, checkpoint_attempts
                )
                # A rejected report is resubmitted before any compaction can drop it.
                and not submission_rejected
                and turn >= next_checkpoint_turn
                and budget.max_turns - turn > 2
                and available_calls > 2
                and remaining > 120
                and remaining_input > ordinary_input_estimate * 3.3
                and remaining_output > budget.response_max_tokens * 2
            )
            # Every model hears the same budget each turn, and the final turn is announced.
            if final_turn:
                history.append(
                    {
                        "role": "user",
                        "content": "Final turn: the inspection tools are closed. Record any "
                        "remaining findings with record_finding, then call submit_audit.",
                    }
                )
            elif turn or checkpoint_requested:
                # No provider is forced to call a tool: Anthropic and Meta reject it. A turn
                # that offers one tool says so in plain text, the same for every model.
                status = (
                    f"Budget left: {available_calls - 1} inspection tool calls, "
                    f"{budget.max_turns - turn} turns, {int(remaining // 60)} minutes, "
                    f"{max(0, remaining_output) // 1000}K output tokens. "
                    f"Findings recorded: {len(recorded)}."
                )
                if checkpoint_requested:
                    status = (
                        "Context checkpoint: the other tools are closed this turn. Call "
                        "checkpoint_context now. Recorded findings are kept; put candidates "
                        "you have not recorded yet in report.findings. " + status
                    )
                history.append({"role": "user", "content": status})
            if final_turn:
                active = [
                    tool for tool in tools if tool.get("name") in ("record_finding", "submit_audit")
                ]
                upper_input = (
                    _input_estimate(model, instructions, history, active) + retained_reasoning
                )
                reservation = {
                    "turn": turn + 1,
                    "reasons": final_reasons,
                    "remaining_input_tokens": remaining_input,
                    "remaining_output_tokens": remaining_output,
                    "remaining_seconds": round(remaining, 3),
                    "ordinary_request_estimate": ordinary_input_estimate,
                    "submission_request_estimate": upper_input,
                }
                state["final_submission_reservations"].append(reservation)
                _append(transcript, {"event": "final_submission_reservation", **reservation})
            else:
                upper_input = ordinary_input_estimate
            response_limit = min(budget.response_max_tokens, remaining_output)
            if checkpoint_requested:
                active = [tool for tool in tools if tool.get("name") == "checkpoint_context"]
                upper_input = (
                    _input_estimate(model, instructions, history, active) + retained_reasoning
                )
            context_limit = getattr(budget, "max_context_tokens", None)
            if context_limit and upper_input + response_limit > context_limit:
                state["budget_stop"] = "context_tokens"
                break
            if usage["input_tokens"] + upper_input > budget.max_input_tokens:
                state["budget_stop"] = "input_tokens"
                break
            kwargs = {
                "model": openai_model(model) if is_openai(model) else model,
                "instructions": instructions,
                "input": history,
                "tools": active,
                "store": False,
                "parallel_tool_calls": not final_turn,
                "max_output_tokens": response_limit,
                "include": ["reasoning.encrypted_content"],
            }
            if checkpoint_requested:
                kwargs["parallel_tool_calls"] = False
            _append(
                transcript,
                {
                    "event": "request",
                    "turn": turn + 1,
                    "input_upper_estimate": upper_input,
                    "max_output_tokens": kwargs["max_output_tokens"],
                    "input_tokens_used": usage["input_tokens"],
                    "output_tokens_used": usage["output_tokens"],
                    "prior_reasoning_tokens_reserved": retained_reasoning,
                    "context_limit": context_limit,
                    "forced_submission_reasons": final_reasons,
                    "reasoning_items_replayed": sum(
                        item.get("type") == "reasoning" for item in history
                    ),
                    "tool_inventory": [tool.get("name", tool["type"]) for tool in active],
                },
            )
            for attempt in range(1, REQUEST_ATTEMPTS + 1):
                left = deadline - time.monotonic()
                kwargs["timeout"] = max(0.1, min(REQUEST_TIMEOUT_SECONDS, left))
                try:
                    raw = as_dict(client.responses.create(**kwargs))
                    break
                except Exception as exc:
                    if not transient(exc):
                        raise
                    timed_out = isinstance(exc, APITimeoutError)
                    _append(
                        transcript,
                        {
                            "event": "request_timeout" if timed_out else "request_retry",
                            "turn": turn + 1,
                            "attempt": attempt,
                            "error": error_message(exc),
                        },
                    )
                    if attempt == REQUEST_ATTEMPTS or left <= REQUEST_TIMEOUT_SECONDS:
                        raise
                    # A rate limit or server error is the provider's fault: wait it out, and give
                    # the model back the time spent waiting.
                    if not timed_out:
                        wait = RETRY_WAIT_SECONDS * attempt
                        time.sleep(wait)
                        deadline += wait
                        archive.deadline = deadline
            state["turns"] += 1
            state["resolved_model"] = raw.get("model", model)
            _append(transcript, {"event": "response", "turn": turn + 1, "response": raw})
            current_usage = raw.get("usage") or {}
            if (
                raw.get("status") in ("completed", "incomplete")
                and current_usage.get("input_tokens", 0) > 0
            ):
                for page in pending_pages:
                    coverage.add(page)
                    pages.add(page["page_id"])
                pending_pages.clear()
            usage["input_tokens"] += current_usage.get("input_tokens", 0)
            usage["output_tokens"] += current_usage.get("output_tokens", 0)
            usage["cached_input_tokens"] += (current_usage.get("input_tokens_details") or {}).get(
                "cached_tokens", 0
            )
            reasoning_tokens = (current_usage.get("output_tokens_details") or {}).get(
                "reasoning_tokens", 0
            )
            usage["reasoning_tokens"] += reasoning_tokens
            retained_reasoning += reasoning_tokens
            usage["non_reasoning_output_tokens"] += max(
                0, current_usage.get("output_tokens", 0) - reasoning_tokens
            )
            usage["total_tokens"] += current_usage.get(
                "total_tokens",
                current_usage.get("input_tokens", 0) + current_usage.get("output_tokens", 0),
            )
            if raw.get("reasoning"):
                state["reasoning_config"] = raw["reasoning"]
            output = raw.get("output", [])
            history.extend(_replay_items(output))
            for item in output:
                for url in sorted(_urls(item)):
                    archive.fetch(url, "citation")
            submitted = False
            submission_call_completed = False
            function_calls = [item for item in output if item.get("type") == "function_call"]
            prepared_checkpoint = None
            current_estimate = (
                _input_estimate(model, instructions, history, tools) + retained_reasoning
            )
            delivery = DeliveryBudget(
                current_estimate,
                budget,
                len(function_calls),
                lambda text: (
                    int(len(_encoding(model).encode(text, disallowed_special=())) * 1.1) + 16
                ),
            )
            submission_rejected = False
            for call in function_calls:
                delivered_page = None
                args = {}
                if call.get("name") == "checkpoint_context":
                    checkpoint_attempts += 1
                    next_checkpoint_turn = turn + 2
                result: Any
                # Recording and submitting write the report; they never spend the inspection
                # budget. The last inspection call stays unspent, so the final turn still comes.
                reporting = call.get("name") in ("record_finding", "submit_audit")
                calls_spent = state["tool_calls"] + 1 >= budget.max_tool_calls
                if not reporting and (calls_spent or time.monotonic() >= deadline):
                    state["budget_stop"] = "tool_calls" if calls_spent else "time"
                    result = {
                        "error": "Inspection budget exhausted; only record_finding and "
                        "submit_audit remain."
                        if calls_spent
                        else "Time budget exhausted; only record_finding and submit_audit remain."
                    }
                else:
                    state["tool_calls"] += not reporting
                    try:
                        args = json.loads(call.get("arguments", "{}"))
                        name = call["name"]
                        if not isinstance(args, dict):
                            raise ValueError("Tool arguments must be a JSON object")
                        if name == "list_pages":
                            result = view.index()
                        elif name == "read_page":
                            offset, limit = args.get("offset", 0), args.get("limit", 20000)
                            if (
                                type(offset) is not int
                                or type(limit) is not int
                                or offset < 0
                                or not 1 <= limit <= 20000
                            ):
                                raise ValueError(
                                    "offset must be nonnegative; limit must be 1..20000"
                                )
                            page = view.read_page(args["page_id"], offset, limit)
                            delivered_page = page
                            result = agent_page_payload(page)
                        elif name == "read_html":
                            result = view.read_html(
                                args["page_id"], args["anchor"], args["context"]
                            )
                        elif name == "search_site":
                            result = view.search(args["query"])
                        elif name in ("web_search", "fetch_external") and not (
                            search if name == "web_search" else external
                        ):
                            raise ValueError(f"{name} is not available in this audit")
                        elif name == "web_search":
                            if state["web_searches"] >= budget.max_web_searches:
                                raise ValueError("Web search budget exhausted")
                            query = args["query"]
                            if not isinstance(query, str) or not query.strip():
                                raise ValueError("query must be a nonempty string")
                            state["web_searches"] += 1
                            raw_search = search_client.search(query, blocked)
                            results, dropped = shown_results(raw_search, blocked)
                            for found in results:
                                archive.fetch(found["url"], "search_source")
                            # A mirror, proxy or repository copy of a cached page still shows the
                            # unmutated original, on any host; its excerpts would leak it.
                            copies = [
                                found["url"]
                                for found in results
                                if archive.copies_cached_page(
                                    " ".join(
                                        [
                                            archive.records[found["url"]].get("text", ""),
                                            *found["excerpts"],
                                        ]
                                    )
                                )
                            ]
                            results = [found for found in results if found["url"] not in copies]
                            dropped += copies
                            _append(
                                output_dir / "searches.jsonl",
                                {
                                    "event": "web_search",
                                    "retrieved_at": utc_now(),
                                    "provider": search_client.name,
                                    "mode": SEARCH_MODE,
                                    "query": query,
                                    "response": raw_search,
                                    "dropped": dropped,
                                },
                            )
                            if dropped:
                                # Removed before the model saw them; nothing is exposed.
                                state["search_filtered"].append(
                                    {"turn": state["turns"], "urls": dropped}
                                )
                            result = {"query": query, "results": results}
                        elif name == "fetch_external":
                            result = external_payload(archive.fetch_external(args["url"]))
                            result = evidence_store.deliver(result)
                        elif name == "read_evidence":
                            result = evidence_store.read_evidence(**args)
                        elif name == "checkpoint_context":
                            if (
                                not checkpoint_requested
                                or len(function_calls) != 1
                                or raw.get("status") != "completed"
                            ):
                                raise ValueError(
                                    "Checkpoint requires a completed standalone requested tool call"
                                )
                            prepared_checkpoint = memory_store.prepare(
                                args,
                                {
                                    "phase": "audit",
                                    "coverage": coverage.summary(),
                                    "previous_drafts": list(checkpoint_drafts.values()),
                                    "previous_notes": list(checkpoint_notes),
                                    "recorded_findings": [
                                        {
                                            "finding_id": finding.finding_id,
                                            "category": finding.category,
                                            "diagnosis": finding.diagnosis[:200],
                                        }
                                        for finding in recorded.values()
                                    ],
                                },
                            )
                            prepared_checkpoint["source_catalog"] = [
                                {
                                    "source_id": source["url"],
                                    "record_id": evidence_store.register(source),
                                }
                                for source in archive.records.values()
                                if source.get("available")
                                and not archive.is_blocked(source)
                                # Saved search results were never copy-checked; fetch_external is.
                                and not archive.copies_cached_page(source.get("text", ""))
                            ]
                            recovery_ids = {
                                item["source_id"]: item["record_id"]
                                for item in prepared_checkpoint["source_catalog"]
                            }
                            for reference in prepared_checkpoint["validated_evidence"]:
                                if reference["source_id"] in recovery_ids:
                                    reference["recovery"] = {
                                        "tool": "read_evidence",
                                        "record_id": recovery_ids[reference["source_id"]],
                                        "offset": reference["offset"],
                                        "limit": min(8000, len(reference["quote"])),
                                        "query": "",
                                    }
                            replacement_history = checkpoint_history(
                                initial_history, prepared_checkpoint
                            )
                            replacement_estimate = _input_estimate(
                                model, instructions, replacement_history, tools
                            )
                            if replacement_estimate > min(60000, budget.max_context_tokens * 0.3):
                                prepared_checkpoint = None
                                raise ValueError(
                                    "Checkpoint is too large; shorten notes/questions without clipping findings or exact quotes"
                                )
                            current_memory_estimate = _input_estimate(
                                model, instructions, history, tools
                            )
                            if replacement_estimate + 2000 >= current_memory_estimate:
                                prepared_checkpoint = None
                                raise ValueError("Checkpoint does not reclaim sufficient context")
                            result = {
                                "accepted": True,
                                "next_step": "continue_audit_from_checkpoint",
                            }
                        elif name == "record_finding":
                            finding = Finding.model_validate(args)
                            recorded[finding.finding_id] = finding
                            result = {
                                "recorded": finding.finding_id,
                                "findings_recorded": len(recorded),
                            }
                        elif name == "submit_audit":
                            unknown = sorted(set(args.get("withdraw", [])) - set(recorded))
                            if unknown:
                                raise ValueError(f"No recorded findings with IDs {unknown}")
                            report = AuditReport(
                                findings=[
                                    finding
                                    for finding_id, finding in recorded.items()
                                    if finding_id not in args.get("withdraw", [])
                                ],
                                summary=args.get("summary", ""),
                            )
                            submitted = True
                            submission_call_completed = call.get("status") == "completed"
                            result = {"accepted": True, "findings": len(report.findings)}
                        else:
                            raise ValueError(f"Unknown tool: {name}")
                    except SpendLimitError:
                        raise
                    except Exception as exc:
                        if call.get("name") == "checkpoint_context":
                            prepared_checkpoint = None
                        submission_rejected |= call.get("name") == "submit_audit"
                        result = {"error": error_message(exc)}
                admitted = True
                if call.get("name") in {
                    "read_page",
                    "read_html",
                    "list_pages",
                    "search_site",
                    "fetch_external",
                    "read_evidence",
                    "web_search",
                }:
                    result, admitted = delivery.admit(result, call.get("name"), args)
                if delivered_page is not None and admitted:
                    retrieved_coverage.add(delivered_page)
                    pending_pages.append(delivered_page)
                _append(
                    transcript,
                    {
                        "event": "tool_result",
                        "name": call.get("name"),
                        "call_id": call.get("call_id"),
                        "result": result,
                    },
                )
                history.append(
                    {
                        "type": "function_call_output",
                        "call_id": call["call_id"],
                        "output": json.dumps(result, ensure_ascii=False),
                    }
                )
            if prepared_checkpoint is not None:
                # Every output is now paired in the archived history. Start a fresh
                # public conversation rather than replaying orphan tool/reasoning items.
                artifact = memory_store.commit(history, replacement_history, prepared_checkpoint)
                for finding in args.get("report", {}).get("findings", []):
                    checkpoint_drafts[finding["finding_id"]] = finding
                checkpoint_notes.append(
                    {
                        "notes": args.get("notes", ""),
                        "open_questions": args.get("open_questions", []),
                    }
                )
                old_reasoning = retained_reasoning
                history = replacement_history
                retained_reasoning = 0
                checkpoint_count += 1
                state["context_compactions"] = checkpoint_count
                _append(
                    transcript,
                    {
                        "event": "context_compaction",
                        "policy": STRUCTURED,
                        "count": checkpoint_count,
                        "retained_reasoning_removed": old_reasoning,
                        "cumulative_usage": dict(usage),
                        "new_input_estimate": replacement_estimate,
                        "previous_input_estimate": current_memory_estimate,
                        **artifact,
                    },
                )
            _append(
                transcript,
                {
                    "event": "context_delivery",
                    "policy": STRUCTURED,
                    "delivered_tokens_upper": delivery.delivered,
                    "deferred_results": delivery.deferred,
                },
            )
            if (
                usage["input_tokens"] > budget.max_input_tokens
                or usage["output_tokens"] > budget.max_output_tokens
            ):
                state["budget_stop"] = "provider_token_budget"
                state["status"] = "budget_exhausted"
                break
            complete_submission_in_incomplete_response = (
                raw.get("status") == "incomplete" and submitted and submission_call_completed
            )
            if raw.get("status") == "incomplete":
                state["incomplete_responses"] += 1
                if complete_submission_in_incomplete_response:
                    state["response_incomplete_but_submission_complete"] = True
                    _append(
                        transcript,
                        {
                            "event": "complete_submission_from_incomplete_response",
                            "turn": turn + 1,
                            "incomplete_details": raw.get("incomplete_details"),
                            "reason": "submit_audit function item is completed and the complete report validates",
                        },
                    )
                recoverable = (
                    (raw.get("incomplete_details") or {}).get("reason") == "max_output_tokens"
                    # Retained reasoning: OpenAI-style encrypted state, or the native turn content
                    # (signed thinking, thought signatures) that the next turn replays.
                    and any(
                        item.get("type") == "reasoning"
                        and (item.get("encrypted_content") or item.get("content"))
                        for item in output
                    )
                    and turn + 1 < budget.max_turns
                    and not submitted
                    and usage["output_tokens"] < budget.max_output_tokens
                )
                if recoverable:
                    _append(
                        transcript,
                        {
                            "event": "reasoning_continuation",
                            "turn": turn + 1,
                            "reason": "Per-response output limit; episode resources remain",
                        },
                    )
                    history.append(
                        {
                            "role": "user",
                            "content": "Continue from the retained reasoning state. Use the available tools and submit the structured audit when finished.",
                        }
                    )
                    continue
            if (
                raw.get("status") in ("failed", "cancelled", "incomplete")
                and not complete_submission_in_incomplete_response
            ):
                state["status"] = "failed"
                state["error"] = error_message(
                    RuntimeError(
                        f"Response status {raw.get('status')}: {raw.get('incomplete_details') or raw.get('error')}"
                    )
                )
                break
            if final_turn and not any(
                call.get("name") == "submit_audit" for call in function_calls
            ):
                # A provider that cannot force a tool may answer in text instead.
                state["forced_submission_skipped"] += 1
            if submitted:
                for finding in report.findings:
                    for evidence in finding.evidence:
                        if evidence.url_or_page_id.startswith(("http://", "https://")):
                            archive.fetch(evidence.url_or_page_id, "report_citation")
                state["status"] = "completed"
                break
            if not function_calls:
                history.append(
                    {
                        "role": "user",
                        "content": "Continue inspection, record findings with record_finding, or "
                        "call submit_audit when finished.",
                    }
                )
            write_json(output_dir / "report.json", report)
        else:
            state["budget_stop"] = "turns"
        if state["status"] in ("running", "budget_exhausted"):
            assemble_recorded(state["budget_stop"] or "budget")
    except Exception as exc:
        state["error"] = error_message(exc)
        _append(transcript, {"event": "error", "error": state["error"]})
        if transient(exc):
            # The provider never answered; the findings recorded before it failed still count.
            assemble_recorded(
                "request_timeout" if isinstance(exc, APITimeoutError) else "provider_error"
            )
        else:
            state["status"] = "failed"
    finally:
        if view is not None and state["snapshot_integrity"]["initial"] == "verified":
            try:
                _snapshot_integrity(view, state["manifest_sha256"])
                state["snapshot_integrity"]["completion"] = "verified"
            except Exception as exc:
                state["snapshot_integrity"]["completion"] = "failed"
                state["status"] = "failed"
                state["error"] = error_message(exc)
                _append(transcript, {"event": "snapshot_integrity_error", "error": state["error"]})
        elif view is not None:
            state["snapshot_integrity"]["initial"] = "failed"
        state["page_coverage"] = coverage.summary()
        state["page_retrieval_coverage"] = retrieved_coverage.summary()
        state["page_coverage_definition"] = (
            "Canonical character intervals included in a successfully processed API request; local retrieval alone is separate"
        )
        state["pages_fully_read"] = [
            page_id for page_id, item in state["page_coverage"].items() if item["complete"]
        ]
        state.update(
            pages_inspected=sorted(pages),
            runtime_seconds=round(time.monotonic() - started, 3),
            completed_at=utc_now(),
            cost=_ledger_cost(client),
        )
        write_json(output_dir / "report.json", report)
        write_json(output_dir / "run.json", state)
    return report
