"""Detected and corrected shares, averaged over runs within each brand and then over brands.

"Detected" is the scorer's seeded recall: the share of introduced issues some finding matches.
"Corrected" is its actionable seeded recall: matched, with a fix that passes the fix criteria.
A family's corrected share counts, per issue, whether the finding credited with it passes.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from pydantic import BaseModel

from .models import FIX_CRITERIA, GoldLedger, JudgmentSet
from .scoring import _eligible, aggregate_runs
from .storage import read_json

FAMILIES = {
    "incorrect": "Factual",
    "cross_page_conflict": "Cross-page conflict",
    "editorial_defect": "Editorial",
    "formatting_defect": "Formatting",
    "brand_voice_defect": "Brand voice",
}


class IssueOutcome(BaseModel):
    issue_id: str
    family: str
    detected: bool
    corrected: bool


class GradedRun(BaseModel):
    brand_id: str
    model: str
    score: dict
    outcomes: list[IssueOutcome]


class Interval(BaseModel):
    lower: float | None
    upper: float | None


class ModelSummary(BaseModel):
    model: str
    brands: int
    runs: int
    detected: float | None
    corrected: float | None
    corrected_interval: Interval
    family_detected: dict[str, float | None]
    family_corrected: dict[str, float | None]
    brand_corrected: dict[str, float | None]


def issue_outcomes(ledger: GoldLedger, judgments: JudgmentSet, score: dict) -> list[IssueOutcome]:
    """Each scored introduced issue: matched by a finding, and fixed by it."""
    judged = {judgment.finding_id: judgment for judgment in judgments.judgments}
    credited: dict[str, str] = {}
    for row in score["diagnostics"]["classifications"]:
        if row["classification"] == "valid_seeded" and row["issue_id"]:
            credited[row["issue_id"]] = row["finding_id"]
        for extra in row.get("grouped_issue_ids", []):
            credited[extra] = row["finding_id"]

    def passing(finding_id: str) -> bool:
        grade = judged[finding_id].recommendation
        return grade is not None and all(
            getattr(grade, criterion).label == "pass" for criterion in FIX_CRITERIA
        )

    return [
        IssueOutcome(
            issue_id=issue.issue_id,
            family=issue.primary_category,
            detected=issue.issue_id in credited,
            corrected=issue.issue_id in credited and passing(credited[issue.issue_id]),
        )
        for issue in ledger.issues
        if issue.origin == "seeded" and _eligible(issue, ledger, True) is None
    ]


def load_graded_run(run_dir: Path) -> GradedRun:
    run_dir = Path(run_dir)
    run = read_json(run_dir / "run.json")
    ledger = GoldLedger.model_validate(read_json(run_dir / "judging" / "answer_key.json"))
    judgments = JudgmentSet.model_validate(read_json(run_dir / "judging" / "judgments.json"))
    score = read_json(run_dir / "scores.json")
    return GradedRun(
        brand_id=score["brand_id"],
        model=run["model"],
        score=score,
        outcomes=issue_outcomes(ledger, judgments, score),
    )


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _family_shares(runs: list[GradedRun], field: str) -> dict[str, float | None]:
    # Per brand, the family's share in each run, averaged over runs; then averaged over brands.
    by_brand: dict[str, list[GradedRun]] = defaultdict(list)
    for run in runs:
        by_brand[run.brand_id].append(run)
    shares = {}
    for family in FAMILIES:
        brand_values = []
        for brand_runs in by_brand.values():
            per_run = [
                _mean([float(getattr(o, field)) for o in run.outcomes if o.family == family])
                for run in brand_runs
            ]
            eligible = [value for value in per_run if value is not None]
            if eligible:
                brand_values.append(sum(eligible) / len(eligible))
        shares[family] = _mean(brand_values)
    return shares


def summarize(runs: list[GradedRun]) -> list[ModelSummary]:
    by_model: dict[str, list[GradedRun]] = defaultdict(list)
    for run in runs:
        by_model[run.model].append(run)
    summaries = []
    for model, model_runs in sorted(by_model.items()):
        aggregate = aggregate_runs([run.score for run in model_runs])
        interval = aggregate["confidence_intervals"]["actionable_seeded_recall"]
        summaries.append(
            ModelSummary(
                model=model,
                brands=aggregate["brands"],
                runs=aggregate["runs"],
                detected=aggregate["macro"]["seeded_recall"],
                corrected=aggregate["macro"]["actionable_seeded_recall"],
                corrected_interval=Interval(lower=interval["lower"], upper=interval["upper"]),
                family_detected=_family_shares(model_runs, "detected"),
                family_corrected=_family_shares(model_runs, "corrected"),
                brand_corrected={
                    brand: values["actionable_seeded_recall"]
                    for brand, values in aggregate["brand_metrics"].items()
                },
            )
        )
    return summaries


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{100 * value:.1f}"


def markdown(summaries: list[ModelSummary]) -> str:
    families = list(FAMILIES)
    head = ["Model", "Brands", "Runs", "Detected", "Corrected", "95% range"]
    head += [f"{FAMILIES[f]} corrected" for f in families]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for s in summaries:
        cells = [s.model, str(s.brands), str(s.runs), _pct(s.detected), _pct(s.corrected)]
        low, high = s.corrected_interval.lower, s.corrected_interval.upper
        cells.append("n/a" if low is None or high is None else f"{_pct(low)}-{_pct(high)}")
        cells += [_pct(s.family_corrected[f]) for f in families]
        lines.append("| " + " | ".join(cells) + " |")
    note = (
        "Shares of introduced issues (%), averaged over runs within each brand and then over "
        "brands. The range resamples brands (95% bootstrap)."
    )
    return "\n".join(lines) + "\n\n" + note + "\n"
