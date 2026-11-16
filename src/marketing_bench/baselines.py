"""Floor and ceiling agents that bound every score, and check the grader before money is spent.

- `nop` submits an empty report. Its scores must be the floor: zero recall, undefined
  precision and harm (no findings, no recommendations). Judging it makes no model call.
- `oracle` submits the gold ledger itself as findings: each seeded issue at its own
  locations, with its own evidence, its first acceptable fix, and the original text as the
  replacement. Through the real judge it must score close to 100%; anything lower is a
  judge or scorer defect, not an agent weakness.

The oracle can also be graded with `assumed-correct` judgments, which label every finding
as the match it was built from with a passing recommendation. That exercises only the
deterministic scorer (localization, evidence support, the actionable rule) at no cost, and
must score exactly 100% on every seeded issue the scorer considers eligible.
"""

from __future__ import annotations

from .models import (
    AuditReport,
    Criterion,
    Finding,
    FindingEvidence,
    GoldLedger,
    Judgment,
    JudgmentSet,
    RecommendationGrade,
)
from .storage import sha256

NOP_VERSION = "nop-v1"
ORACLE_VERSION = "oracle-v2"


def nop_report() -> AuditReport:
    return AuditReport(findings=[], summary="Baseline: no findings submitted.")


def _oracle_finding(number: int, issue) -> Finding:
    locations = [*issue.affected_locations, *issue.related_locations]
    evidence = [
        FindingEvidence(url_or_page_id=location.page_id, quote=location.quote)
        for location in locations
    ] + [
        FindingEvidence(url_or_page_id=item.url or item.source_id, quote=item.quote)
        for item in issue.evidence
        if (item.url or item.source_id) and item.quote
    ]
    # A replacement is the whole anchored block as it read before the mutation.
    block = issue.affected_locations[0].quote if issue.affected_locations else ""
    edits = [m for m in issue.mutations if m.operation == "replace_text" and m.after in block]
    replacement = None
    if len(issue.mutations) == 1 and len(edits) == 1:
        replacement = block.replace(edits[0].after, edits[0].before, 1)
    return Finding(
        finding_id=f"oracle-{number:03d}",
        category=issue.primary_category,
        affected_pages=sorted({location.page_id for location in locations}),
        locations=locations,
        diagnosis=issue.gold_diagnosis,
        evidence=evidence,
        priority=issue.severity,
        confidence=1.0,
        recommendation=(issue.acceptable_recommendations or ["Correct the passage."])[0],
        proposed_replacement=replacement,
    )


def oracle_report(ledger: GoldLedger) -> AuditReport:
    """One finding per seeded issue, built only from the ledger."""
    seeded = [issue for issue in ledger.issues if issue.origin == "seeded"]
    return AuditReport(
        findings=[_oracle_finding(number, issue) for number, issue in enumerate(seeded, 1)],
        summary="Baseline: the gold ledger's seeded issues, submitted as findings.",
    )


def oracle_evidence_index(ledger: GoldLedger) -> dict:
    """The oracle's outside citations as its run archive, so the real judge can read them.

    A factual source lies outside the snapshot, and the judge accepts an agent's outside
    citation only when the run archived it. The oracle cites the gold quotations, so its
    archive holds exactly those, marked as gold records rather than retrieved pages.
    """
    texts: dict[str, list[str]] = {}
    for issue in ledger.issues:
        if issue.origin != "seeded":
            continue
        for item in issue.evidence:
            if item.url.startswith(("http://", "https://")) and item.quote:
                texts.setdefault(item.url, [])
                if item.quote not in texts[item.url]:
                    texts[item.url].append(item.quote)
    return {
        "sources": [
            {
                "source_id": "oracle-" + sha256(url)[:16],
                "url": url,
                "available": True,
                "text": "\n".join(quotes),
                "reasons": ["oracle_gold_record"],
            }
            for url, quotes in texts.items()
        ]
    }


def assumed_correct_judgments(ledger: GoldLedger, report: AuditReport) -> JudgmentSet:
    """Label each oracle finding as its own gold match with a passing recommendation.

    Only for the oracle: it isolates the deterministic scorer from the model judge.
    """
    seeded = [issue for issue in ledger.issues if issue.origin == "seeded"]
    passing = Criterion(label="pass", rationale="Assumed correct: oracle scorer check.")
    judgments = [
        Judgment(
            finding_id=finding.finding_id,
            classification="valid_seeded",
            issue_id=issue.issue_id,
            rationale="Assumed correct: this finding was built from this gold issue.",
            recommendation=RecommendationGrade(
                correctness=passing,
                evidence_fidelity=passing,
                actionability=passing,
                proportionality=passing,
            ),
            harmful="no",
            matched_locations=[*issue.affected_locations, *issue.related_locations],
        )
        for finding, issue in zip(report.findings, seeded, strict=True)
    ]
    return JudgmentSet(
        snapshot_id=ledger.snapshot_id,
        audit_date=ledger.audit_date,
        judgments=judgments,
        gold_version=ledger.version,
        judge_version="assumed-correct",
        normalized_report=report,
        status="provisional",
    )
