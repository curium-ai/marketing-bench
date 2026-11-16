"""Context reservations for the agent loop: delivery allowances, pressure and checkpoints."""

from __future__ import annotations

import json
import math

# Recorded in run.json to name how the agent manages its context.
STRUCTURED = "structured-v1"
BATCH_TOKENS = 24000
FRAMING_RESERVE = 8192


def finishing_reserve(budget):
    # Room for two more full responses (the report and one check) with framing and reasoning.
    return math.ceil(2 * budget.response_max_tokens * 1.2) + FRAMING_RESERVE


def context_pressure(estimate, budget):
    return estimate + finishing_reserve(budget) >= budget.max_context_tokens


def bounded_tools(tools, function):
    return tools + [
        function(
            "read_evidence",
            "Read an exact archived external text window. Use query to locate a passage, then paginate with offset. "
            "Offsets refer to archived text; omissions are explicit. Summaries are not evidence.",
            {
                "record_id": {"type": "string"},
                "offset": {"type": "integer", "minimum": 0},
                "limit": {"type": "integer", "minimum": 1, "maximum": 8000},
                "query": {"type": "string"},
            },
        )
    ]


class DeliveryBudget:
    """Admit a whole result or return a denial; never silently clip snapshot spans."""

    def __init__(self, estimate, budget, call_count, count_tokens):
        self.available = max(
            0,
            min(
                BATCH_TOKENS,
                budget.max_context_tokens - estimate - finishing_reserve(budget),
            )
            - 256 * call_count,
        )
        self.count_tokens = count_tokens
        self.delivered = 0
        self.deferred = 0

    def admit(self, result, name, args):
        needed = self.count_tokens(json.dumps(result, ensure_ascii=False)) + 128
        if needed <= self.available:
            self.available -= needed
            self.delivered += needed
            return result, True
        self.deferred += 1
        return {
            "deferred": True,
            "reason": "Tool-result context allowance exhausted; this content was not delivered.",
            "tool": name,
            "retry": {
                key: (value[:256] if isinstance(value, str) else value)
                for key, value in args.items()
                if key
                in {"page_id", "offset", "limit", "anchor", "context", "record_id", "url", "query"}
            },
            "instruction": "Request a smaller window on a later turn if resources permit; otherwise finish with partial coverage.",
        }, False


def checkpoint_due(estimate, budget, count, attempts):
    return estimate >= budget.max_context_tokens * 0.4 and count < 3 and attempts < 5


def checkpoint_tool(schema):
    return {
        "type": "function",
        "name": "checkpoint_context",
        "strict": True,
        "parameters": schema,
        "description": "Save structured working memory before older history is removed. Include draft findings, "
        "open questions, and exact supporting quotes. Notes are unverified. Name evidence by page ID "
        "for a cached page or by URL for a fetched source; for a page quote give the anchor of the "
        "block it starts in and leave offset null. A citation that cannot be verified is dropped and listed back with "
        "its reason; the rest is kept. Use this tool alone; do not drop unresolved candidates. Earlier "
        "source text remains retrievable.",
    }


def checkpoint_history(initial, prepared):
    neutral = json.loads(initial[0]["content"])
    neutral.pop("pages", None)
    return [
        {"role": "user", "content": json.dumps(neutral, ensure_ascii=False)},
        {
            "role": "user",
            "content": json.dumps(
                {
                    "context_checkpoint": prepared,
                    "instruction": "Continue the same audit from these unverified working notes. Preserve exact citations, "
                    "retrieve source windows when needed, and respect authoritative phase and coverage state.",
                },
                ensure_ascii=False,
            ),
        },
    ]
