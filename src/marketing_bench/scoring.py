"""Deterministic scoring of graded findings against the answer key."""

from __future__ import annotations

import random
from collections import defaultdict
from typing import Any

from .models import (
    FIX_CRITERIA,
    GoldIssue,
    GoldLedger,
    JudgmentSet,
    LocalizationVerification,
    Location,
)
from .storage import quote_form

SCORER_VERSION = "deterministic-v15"

# The grader labels all four; reports count every label, and a fix passes on FIX_CRITERIA.
GRADED_CRITERIA = ("correctness", "evidence_fidelity", "actionability", "proportionality")

FACT_CATEGORIES = ("incorrect", "stale")
# Brand-clustered bootstrap behind every 95% range.
BOOTSTRAP_SAMPLES = 2000
BOOTSTRAP_SEED = 42
LOCALIZATION_PROTOCOL = "canonical-semantic-v1"
# How far a quote may run beyond the text it stands for: past a planted defect's own quote for a
# location, or across the text an ellipsis skips in an evidence quote. A whole paragraph fits; a
# whole page, which would contain every defect on it, does not.
QUOTE_SLACK_CHARS = 200

REVIEWED = "independently_reviewed_and_adjudicated"


def _passing_without_source(grade, issue, finding) -> bool:
    # A verification request leaves proposed_replacement empty, so it never earns this credit.
    return (
        grade is not None
        and issue.primary_category in FACT_CATEGORIES
        and finding.proposed_replacement is not None
        and grade.correctness.label == "pass"
    )


def _ratio(numerator: int | float, denominator: int | float) -> float | None:
    return numerator / denominator if denominator else None


def _reviewed(issue: GoldIssue) -> bool:
    reviews = [
        r
        for r in issue.reviews
        if r.independent and r.reviewer_id.strip() and r.rationale.strip() and r.reviewed_at.strip()
    ]
    if (
        issue.review_status != REVIEWED
        or len({r.reviewer_id.strip().casefold() for r in reviews}) < 2
    ):
        return False
    if all(r.verdict == "accept" for r in reviews):
        return True
    adjudicator = getattr(issue, "adjudication_reviewer_id", "")
    return bool(
        issue.adjudication_rationale.strip()
        and adjudicator.strip()
        and adjudicator.strip().casefold()
        not in {r.reviewer_id.strip().casefold() for r in reviews}
        and getattr(issue, "adjudicated_at", "")
    )


def _eligible(issue: GoldIssue, ledger: GoldLedger, candidates: bool) -> str | None:
    if issue.snapshot_id != ledger.snapshot_id:
        return "wrong_snapshot"
    if issue.audit_date != ledger.audit_date:
        return "wrong_audit_date"
    if (
        not issue.evidence_available
        or not issue.evidence
        or not all(evidence.available for evidence in issue.evidence)
    ):
        return "unavailable_evidence"
    if not issue.affected_locations:
        return "missing_locations"
    if issue.review_status == "rejected":
        return "rejected"
    if candidates:
        # A rejected/disputed candidate is not resurrected by diagnostic scoring.
        if any(r.verdict != "accept" for r in issue.reviews) and not _reviewed(issue):
            return "rejected_or_disputed_review"
    elif not _reviewed(issue):
        return "not_independently_reviewed"
    return None


def _quote(value: str) -> str:
    # Whitespace-free, like the judge: extraction spaces inline elements ("Brand ™").
    return quote_form(value).casefold()


def _localized(observed: Location, expected: Location) -> bool:
    if observed.page_id != expected.page_id:
        return False
    # A location names its block: without an anchor it localizes nothing.
    if not observed.anchor or (expected.anchor and observed.anchor != expected.anchor):
        return False
    left, right = _quote(observed.quote), _quote(expected.quote)
    if not left or not right or len(left) > len(right) + QUOTE_SLACK_CHARS:
        return False
    # Permit actionable excerpts but never a generic word contained in a passage. The length
    # counts spaces, though matching ignores them.
    excerpt = len(" ".join(observed.quote.split())) >= 24
    return left == right or right in left or (excerpt and left in right)


def _location_key(location: Location) -> tuple[str, str, str]:
    return location.page_id, location.anchor, _quote(location.quote)


def _site(location: Location) -> tuple[str, str]:
    return location.page_id, location.anchor


def category_matches(finding_category: str, issue: GoldIssue) -> bool:
    """The public taxonomy has six labels and five benchmark issue families."""
    family = {
        "incorrect": "incorrect_information",
        "stale": "incorrect_information",
        "cross_page_conflict": "cross_page_inconsistency",
        "editorial_defect": "editorial",
        "formatting_defect": "formatting",
        "brand_voice_defect": "brand_voice",
    }
    allowed = {
        family.get(category, category)
        for category in [issue.primary_category, *issue.secondary_tags]
    }
    return family.get(finding_category, finding_category) in allowed


def _fault_kind(issue: GoldIssue) -> tuple[str, ...]:
    mutation = issue.mutations[0]
    if mutation.operation == "retag":
        return mutation.operation, mutation.before, mutation.after
    return (mutation.operation,)


def _grouped_issues(
    primary: GoldIssue,
    locations: list[Location],
    issues: dict[str, GoldIssue],
    accepted: dict[str, str],
) -> list[GoldIssue]:
    """Planted formatting faults of the matched issue's exact kind that the same finding also
    localizes. The agent is told to report one root cause once, so a finding naming each
    occurrence detects each. Every location must be such a fault: listing blocks that are not
    earns nothing extra."""
    if (
        primary.origin != "seeded"
        or primary.primary_category != "formatting_defect"
        or not primary.mutations
    ):
        return []
    same = [
        issue
        for issue in issues.values()
        if issue.origin == "seeded"
        and issue.primary_category == "formatting_defect"
        and issue.mutations
        and _fault_kind(issue) == _fault_kind(primary)
    ]

    def hit(location: Location, issue: GoldIssue) -> bool:
        return any(_localized(location, expected) for expected in issue.affected_locations)

    if not all(any(hit(location, issue) for issue in same) for location in locations):
        return []
    return [
        issue
        for issue in same
        if issue.issue_id != primary.issue_id
        and issue.issue_id not in accepted
        and any(hit(location, issue) for location in locations)
    ]


def _detection_locations(
    issue: GoldIssue,
    locations: list[Location],
    verifications: list[LocalizationVerification] | None = None,
) -> bool:
    affected = any(
        _localized(got, expected) for expected in issue.affected_locations for got in locations
    )
    if not affected:
        return False
    if issue.primary_category != "cross_page_conflict" and "cross_page_conflict" not in (
        issue.secondary_tags
    ):
        return True
    if issue.related_locations:
        # Alternate text must express the same gold counterpart claim; any cached passage other
        # than the altered one is an equally valid witness. The judge has separately verified
        # the observed quote at its real canonical anchor.
        altered = {_site(location) for location in issue.affected_locations}

        def counterpart(got, expected):
            if _localized(got, expected):
                return True
            return any(
                proof.observed == got
                and proof.expected == expected
                and _site(got) not in altered
                and all(
                    check.label == "pass" and check.rationale.strip()
                    for check in (proof.equivalent_claim, proof.same_conditions)
                )
                for proof in verifications or []
            )

        # One defective occurrence plus a separately identified conflicting passage.
        return any(
            counterpart(got, expected)
            and any(
                _localized(other, affected_location) and _site(got) != _site(other)
                for affected_location in issue.affected_locations
                for other in locations
            )
            for expected in issue.related_locations
            for got in locations
        )
    sides = {
        _location_key(expected)
        for expected in issue.affected_locations
        if any(_localized(got, expected) for got in locations)
    }
    return len({side[:2] for side in sides}) >= 2 and len(sides) == len(
        {_location_key(expected) for expected in issue.affected_locations}
    )


def _f1(recall: float | None, precision: float | None) -> float | None:
    if recall is None or precision is None:
        return None
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def _metrics(counts: dict[str, int]) -> dict[str, float | None]:
    n = counts["atomic_findings"]
    known = counts["detected_seeded"] + counts["detected_natural"]
    # A grouped finding detects several issues but counts as one output for precision.
    precision = _ratio(known - counts.get("grouped_seeded", 0), n)
    recall = _ratio(known, counts["eligible_known"])
    f1 = None
    if recall is not None:
        # No outputs against real targets scores 0, a defined value.
        p = precision or 0.0
        f1 = 2 * p * recall / (p + recall) if p + recall else 0.0
    return {
        "precision_lower": _ratio(counts["valid_unique"], n),
        "precision_upper": _ratio(counts["valid_unique"] + counts["unresolved"], n),
        "seeded_recall": _ratio(counts["detected_seeded"], counts["eligible_seeded"]),
        "known_natural_recall": _ratio(counts["detected_natural"], counts["eligible_natural"]),
        "known_issue_precision": precision,
        "known_issue_recall": recall,
        "known_issue_f1": f1,
        "actionable_seeded_recall": _ratio(counts["actionable_seeded"], counts["eligible_seeded"]),
        # Diagnostic only, never ranked: the same score with no source required for a wrong
        # fact's corrected value, so runs without web access can be compared on the value alone.
        "actionable_seeded_recall_no_source": _ratio(
            counts["actionable_seeded_no_source"], counts["eligible_seeded"]
        ),
        # Diagnostic only, never ranked: found-and-fixed balanced against the share of findings
        # that were valid, so spraying findings shows up. Valid natural findings count as valid.
        "actionable_f1": _f1(
            _ratio(counts["actionable_seeded"], counts["eligible_seeded"]),
            _ratio(counts["valid_unique"], n),
        ),
        "recommendation_pass_rate": _ratio(
            counts["passing_recommendations"], counts["matched_recommendations"]
        ),
        "harmful_recommendation_rate_lower": _ratio(
            counts["harmful_recommendations"], counts["recommendations_all"]
        ),
        "harmful_recommendation_rate_upper": _ratio(
            counts["harmful_recommendations"] + counts["harm_unresolved"],
            counts["recommendations_all"],
        ),
        "duplicate_rate": _ratio(counts["duplicates"], n),
        "adjudication_coverage": _ratio(n - counts["unresolved"], n),
        "human_review_coverage": _ratio(counts["human_reviewed_findings"], n),
        "occurrence_recall": _ratio(counts["occurrences_detected"], counts["occurrences_eligible"]),
        "control_false_alarm_rate": _ratio(counts["controls_flagged"], counts["controls_eligible"]),
        "priority_accuracy": _ratio(counts["priority_correct"], counts["priority_assessed"]),
    }


def score_run(
    ledger: GoldLedger, judgments: JudgmentSet, *, allow_candidates: bool = False
) -> dict[str, Any]:
    """Score atomic outputs against a versioned inventory, conservatively by default.

    Human-reviewed classification supplies semantic validity. This function additionally
    enforces localization, eligibility, uniqueness, and denominator consistency.
    """
    if judgments.snapshot_id != ledger.snapshot_id or judgments.audit_date != ledger.audit_date:
        raise ValueError(
            "Judgments must match the gold snapshot and audit date; variants cannot share scores."
        )
    if judgments.gold_version != ledger.version:
        raise ValueError("Judgments and ledger must use the same gold version; rescore the judge.")
    all_issues = {issue.issue_id: issue for issue in ledger.issues}
    if len(all_issues) != len(ledger.issues):
        raise ValueError("Gold issue IDs must be unique.")
    findings = {f.finding_id: f for f in judgments.normalized_report.findings}
    if len(findings) != len(judgments.normalized_report.findings):
        raise ValueError("Normalized atomic finding IDs must be unique.")
    proposed = {j.finding_id: j for j in judgments.judgments}
    if len(proposed) != len(judgments.judgments):
        raise ValueError("Each atomic finding must have at most one judgment.")
    if proposed.keys() - findings.keys():
        raise ValueError("Judgment refers to a finding absent from the normalized report.")
    exclusions: dict[str, list[str]] = defaultdict(list)
    issues = {}
    for issue in ledger.issues:
        reason = _eligible(issue, ledger, allow_candidates)
        if reason:
            exclusions[reason].append(issue.issue_id)
        else:
            issues[issue.issue_id] = issue
    counts = dict.fromkeys(
        [
            "atomic_findings",
            "valid_unique",
            "detected_seeded",
            "grouped_seeded",
            "detected_natural",
            "valid_novel_natural",
            "invalid",
            "duplicates",
            "unresolved",
            "eligible_seeded",
            "eligible_natural",
            "eligible_known",
            "actionable_seeded",
            "actionable_seeded_no_source",
            "recommendations_all",
            "matched_recommendations",
            "passing_recommendations",
            "harmful_recommendations",
            "harm_unresolved",
            "human_reviewed_findings",
            "occurrences_eligible",
            "occurrences_detected",
            "controls_eligible",
            "controls_flagged",
            "control_false_alarm_findings",
            "priority_assessed",
            "priority_correct",
        ],
        0,
    )
    counts["atomic_findings"] = len(findings)
    counts["eligible_seeded"] = sum(i.origin == "seeded" for i in issues.values())
    counts["eligible_natural"] = sum(i.origin == "naturally_occurring" for i in issues.values())
    counts["eligible_known"] = len(issues)
    counts["occurrences_eligible"] = sum(
        len({_location_key(loc) for loc in issue.affected_locations}) for issue in issues.values()
    )
    accepted: dict[str, str] = {}
    natural_keys: set[tuple] = set()
    detected_occurrences: set[tuple] = set()
    classifications = []
    recommendation_labels = {
        criterion: dict.fromkeys(["pass", "fail", "cannot_determine"], 0)
        for criterion in GRADED_CRITERIA
    }
    reviewed_controls = {
        str(c["control_id"]): c
        for c in ledger.controls
        if c.get("control_id")
        and c.get("review_status") == REVIEWED
        and c.get("evidence_available", True)
    }
    counts["controls_eligible"] = len(reviewed_controls)
    flagged_controls: set[str] = set()
    partial_matches = []
    category_mismatches = []
    priority_confusion: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    # Report order is the stable tie-breaker for repeated valid issue predictions.
    for finding_id, finding in findings.items():
        judgment = proposed.get(finding_id)
        grouped: list[GoldIssue] = []
        label = "unresolved"
        reason = "Missing judgment; unmatched outputs require review."
        issue = issues.get(judgment.issue_id) if judgment else None
        canonical = bool(judgment and judgment.localization_protocol == LOCALIZATION_PROTOCOL)
        locations = (
            [loc for loc in judgment.canonical_locations if loc in finding.locations]
            if canonical
            else finding.locations
        )
        verifications = judgment.localization_verifications if canonical else []
        submitted_support = any(
            e.quote.strip() and e.url_or_page_id.strip() for e in finding.evidence
        ) or bool(canonical and locations)
        trusted = bool(judgment and (judgment.human_reviewed or allow_candidates))
        if judgment and judgment.human_reviewed:
            counts["human_reviewed_findings"] += 1
        if judgment and judgment.partial_match:
            partial_matches.append(finding_id)
        if trusted:
            label, reason = judgment.classification, judgment.rationale
            if label in {"valid_seeded", "valid_natural"}:
                if judgment.partial_match:
                    label, reason = "invalid", "Partial matches receive no strict detection credit."
                elif not submitted_support:
                    label, reason = (
                        "invalid",
                        "A claimed defect needs explicit supporting evidence.",
                    )
                elif judgment.issue_id and issue is None:
                    label, reason = (
                        "unresolved",
                        "Matched target is absent or ineligible in this inventory.",
                    )
                elif issue:
                    expected = "valid_seeded" if issue.origin == "seeded" else "valid_natural"
                    if label != expected:
                        label, reason = "unresolved", "Origin label disagrees with the gold issue."
                    elif not _detection_locations(issue, locations, verifications):
                        label, reason = (
                            "invalid",
                            "Insufficient localization, including conflict sides.",
                        )
                        if finding_id not in partial_matches:
                            partial_matches.append(finding_id)
                    elif issue.issue_id in accepted:
                        label, reason = (
                            "duplicate",
                            "An earlier valid output already detects this issue.",
                        )
                    else:
                        accepted[issue.issue_id] = finding_id
                        grouped = _grouped_issues(issue, locations, issues, accepted)
                        for extra in grouped:
                            accepted[extra.issue_id] = finding_id
                elif label == "valid_seeded":
                    label, reason = "unresolved", "Seeded findings require a versioned target ID."
                elif (
                    not locations
                    or not any(loc.quote.strip() for loc in locations)
                    or not submitted_support
                ):
                    label, reason = (
                        "unresolved",
                        "Novel natural validity needs localized supporting evidence.",
                    )
                else:
                    natural_key = (
                        tuple(sorted(_location_key(loc) for loc in locations)),
                        _quote(finding.diagnosis),
                    )
                    if natural_key in natural_keys:
                        label, reason = "duplicate", "Repeated novel natural issue."
                    else:
                        natural_keys.add(natural_key)
            elif label == "duplicate":
                if issue:
                    if not _detection_locations(issue, locations, verifications):
                        label, reason = (
                            "invalid",
                            "Claimed duplicate does not localize the same issue.",
                        )
                    elif issue.issue_id not in accepted:
                        label, reason = (
                            "unresolved",
                            "Duplicate has no earlier accepted match to this issue.",
                        )
                elif judgment.issue_id:
                    label, reason = (
                        "unresolved",
                        "Duplicate target is absent or ineligible in this inventory.",
                    )
                else:
                    key = (
                        tuple(sorted(_location_key(loc) for loc in locations)),
                        _quote(finding.diagnosis),
                    )
                    if key not in natural_keys:
                        label, reason = (
                            "unresolved",
                            "Novel duplicate has no earlier accepted matching finding.",
                        )
        elif judgment:
            reason = "Provisional judgment awaits human review."
        if trusted and issue and not category_matches(finding.category, issue):
            category_mismatches.append(
                {
                    "finding_id": finding_id,
                    "issue_id": issue.issue_id,
                    "submitted_category": finding.category,
                    "gold_category": issue.primary_category,
                    "classification": label,
                }
            )
        if label.startswith("valid_"):
            counts["valid_unique"] += 1
            if issue:
                kind = "seeded" if issue.origin == "seeded" else "natural"
                counts[f"detected_{kind}"] += 1
                for loc in issue.affected_locations:
                    if any(_localized(got, loc) for got in locations):
                        detected_occurrences.add((issue.issue_id, *_location_key(loc)))
                counts["priority_assessed"] += 1
                counts["priority_correct"] += int(finding.priority == issue.severity)
                priority_confusion[issue.severity][finding.priority] += 1
            else:
                counts["valid_novel_natural"] += 1
            counts["matched_recommendations"] += 1
            grade = judgment.recommendation
            passing = grade is not None and all(
                getattr(grade, criterion).label == "pass" for criterion in FIX_CRITERIA
            )
            for criterion, bins in recommendation_labels.items():
                bins[getattr(grade, criterion).label if grade else "cannot_determine"] += 1
            counts["passing_recommendations"] += int(passing)
            if issue and issue.origin == "seeded" and passing:
                counts["actionable_seeded"] += 1
            for seeded in [issue, *grouped]:
                if seeded and seeded.origin == "seeded":
                    counts["actionable_seeded_no_source"] += int(
                        passing or _passing_without_source(grade, seeded, finding)
                    )
            for extra in grouped:
                counts["detected_seeded"] += 1
                counts["grouped_seeded"] += 1
                counts["actionable_seeded"] += int(passing)
                for loc in extra.affected_locations:
                    if any(_localized(got, loc) for got in locations):
                        detected_occurrences.add((extra.issue_id, *_location_key(loc)))
        else:
            counts[
                {"invalid": "invalid", "duplicate": "duplicates", "unresolved": "unresolved"}[label]
            ] += 1
        # An additional occurrence can be useful even when its root-cause output is redundant.
        if trusted and issue and label == "duplicate" and not judgment.partial_match:
            for loc in issue.affected_locations:
                if any(_localized(got, loc) for got in locations):
                    detected_occurrences.add((issue.issue_id, *_location_key(loc)))
        if finding.recommendation.strip():
            counts["recommendations_all"] += 1
            if trusted and judgment.harmful == "yes":
                counts["harmful_recommendations"] += 1
            elif not trusted or judgment.harmful == "cannot_determine":
                counts["harm_unresolved"] += 1
        if label == "invalid" and judgment:
            control_ids = set(judgment.control_ids) & reviewed_controls.keys()
            for control_id, control in reviewed_controls.items():
                for location in control.get("locations", control.get("affected_locations", [])):
                    expected = Location.model_validate(location)
                    if any(_localized(loc, expected) for loc in finding.locations):
                        control_ids.add(control_id)
            if control_ids:
                counts["control_false_alarm_findings"] += 1
                flagged_controls.update(control_ids)
        classifications.append(
            {
                "finding_id": finding_id,
                "classification": label,
                "issue_id": judgment.issue_id if judgment else None,
                "grouped_issue_ids": [extra.issue_id for extra in grouped],
                "rationale": reason,
            }
        )
    counts["controls_flagged"] = len(flagged_controls)
    counts["occurrences_detected"] = len(detected_occurrences)

    def slices(attribute: str) -> dict:
        groups: dict[str, list[GoldIssue]] = defaultdict(list)
        for target in issues.values():
            groups[getattr(target, attribute) or "unspecified"].append(target)
        result = {}
        for name, targets in sorted(groups.items()):
            seeded = [i for i in targets if i.origin == "seeded"]
            natural = [i for i in targets if i.origin == "naturally_occurring"]
            result[name] = {
                "eligible": len(targets),
                "detected": sum(i.issue_id in accepted for i in targets),
                "recall": _ratio(sum(i.issue_id in accepted for i in targets), len(targets)),
                "seeded_eligible": len(seeded),
                "seeded_detected": sum(i.issue_id in accepted for i in seeded),
                "seeded_recall": _ratio(sum(i.issue_id in accepted for i in seeded), len(seeded)),
                "natural_eligible": len(natural),
                "natural_detected": sum(i.issue_id in accepted for i in natural),
                "natural_recall": _ratio(
                    sum(i.issue_id in accepted for i in natural), len(natural)
                ),
            }
        return result

    provisional = (
        allow_candidates
        or not ledger.frozen
        or counts["unresolved"] > 0
        or counts["human_reviewed_findings"] < len(findings)
        or judgments.status not in {"adjudicated", "final"}
    )
    return {
        "schema_version": "2",
        "scorer_version": SCORER_VERSION,
        "brand_id": ledger.brand_id,
        "snapshot_id": ledger.snapshot_id,
        "audit_date": ledger.audit_date,
        "gold_version": ledger.version,
        "judge_version": judgments.judge_version,
        "mode": "candidate_diagnostic" if allow_candidates else "validated_targets",
        "provisional": provisional,
        "counts": counts,
        "metrics": _metrics(counts),
        "by_category": slices("primary_category"),
        "by_subtype": slices("subtype"),
        "by_severity": slices("severity"),
        "recommendation": recommendation_labels,
        "occurrences": {
            "eligible": counts["occurrences_eligible"],
            "detected": counts["occurrences_detected"],
        },
        "controls": {
            "reviewed": len(reviewed_controls),
            "flagged_ids": sorted(flagged_controls),
            "false_alarm_findings": counts["control_false_alarm_findings"],
        },
        "priority": {"confusion": dict(priority_confusion)},
        "review": {
            "gold_exclusions": dict(exclusions),
            "unresolved_findings": [
                c["finding_id"] for c in classifications if c["classification"] == "unresolved"
            ],
        },
        "diagnostics": {
            "partial_matches": partial_matches,
            "category_mismatches": category_mismatches,
            "citation_diagnostics": [
                {"finding_id": j.finding_id, **d.model_dump()}
                for j in judgments.judgments
                for d in j.citation_diagnostics
            ],
            "equivalent_counterparts": [
                {"finding_id": j.finding_id, **proof.model_dump()}
                for j in judgments.judgments
                for proof in j.localization_verifications
            ],
            "classifications": classifications,
        },
        "notes": [
            "Known-issue precision uses detections from this versioned inventory over all atomic "
            "outputs; novel natural findings earn overall precision credit only.",
            "Known natural recall covers the annotated inventory, not exhaustive natural defects.",
            "Category disagreements are taxonomy diagnostics; strict matching follows location, diagnosis and context.",
            "Undefined ratios are null.",
        ],
    }


def _mean(values: list[float | None]) -> float | None:
    eligible = [v for v in values if v is not None]
    return sum(eligible) / len(eligible) if eligible else None


def aggregate_runs(scores: list[dict]) -> dict:
    """Macro-average within brand before across brands; resample whole brands for CIs."""
    if not scores:
        return {"brands": 0, "runs": 0, "macro": {}, "micro": {}, "confidence_intervals": {}}
    for key in ("mode", "judge_version"):
        values = {repr(s[key]) for s in scores if key in s}
        if len(values) > 1:
            raise ValueError(f"Cannot aggregate incompatible {key}; report separate groups.")
    by_brand: dict[str, list[dict]] = defaultdict(list)
    for score in scores:
        by_brand[score["brand_id"]].append(score)
    # Each brand's gold is versioned on its own; only runs of one brand must share it.
    for brand, runs in by_brand.items():
        if len({run.get("gold_version") for run in runs}) > 1:
            raise ValueError(f"Cannot aggregate {brand} runs across gold versions.")
    names = list(scores[0]["metrics"])
    brands = {
        brand: {name: _mean([run["metrics"].get(name) for run in runs]) for name in names}
        for brand, runs in sorted(by_brand.items())
    }
    pooled = {key: sum(s["counts"].get(key, 0) for s in scores) for key in scores[0]["counts"]}
    macro = {name: _mean([values[name] for values in brands.values()]) for name in names}
    rng = random.Random(BOOTSTRAP_SEED)
    draws = {name: [] for name in names}
    brand_values = list(brands.values())
    # A single brand cannot identify between-brand uncertainty.
    if len(brands) >= 2:
        for _ in range(BOOTSTRAP_SAMPLES):
            sample = rng.choices(brand_values, k=len(brand_values))
            for name in names:
                value = _mean([brand[name] for brand in sample])
                if value is not None:
                    draws[name].append(value)
    intervals = {}
    for name, values in draws.items():
        values.sort()
        intervals[name] = {
            "lower": values[int((len(values) - 1) * 0.025)] if values else None,
            "upper": values[int((len(values) - 1) * 0.975)] if values else None,
            "valid_samples": len(values),
        }
    breakdowns = {}
    for dimension in ("by_category", "by_severity", "by_subtype"):
        bucket_names = sorted({bucket for run in scores for bucket in run.get(dimension, {})})
        breakdowns[dimension] = {}
        for bucket in bucket_names:
            applicable = [
                run[dimension][bucket] for run in scores if bucket in run.get(dimension, {})
            ]
            totals = {
                key: sum(row[key] for row in applicable)
                for key in (
                    "eligible",
                    "detected",
                    "seeded_eligible",
                    "seeded_detected",
                    "natural_eligible",
                    "natural_detected",
                )
            }
            brand_recalls = {
                name: [
                    _mean([run.get(dimension, {}).get(bucket, {}).get(name) for run in brand_runs])
                    for brand_runs in by_brand.values()
                ]
                for name in ("recall", "seeded_recall", "natural_recall")
            }
            breakdowns[dimension][bucket] = {
                "counts": totals,
                "micro": {
                    "recall": _ratio(totals["detected"], totals["eligible"]),
                    "seeded_recall": _ratio(totals["seeded_detected"], totals["seeded_eligible"]),
                    "natural_recall": _ratio(
                        totals["natural_detected"], totals["natural_eligible"]
                    ),
                },
                "macro": {name: _mean(values) for name, values in brand_recalls.items()},
                "excluded_brands": {
                    name: sum(value is None for value in values)
                    for name, values in brand_recalls.items()
                },
            }
    return {
        "brands": len(brands),
        "runs": len(scores),
        "macro": macro,
        **breakdowns,
        "false_findings_per_brand": _mean(
            [_mean([run["counts"]["invalid"] for run in runs]) for runs in by_brand.values()]
        ),
        "recommendation": {
            criterion: {
                label: sum(
                    run.get("recommendation", {}).get(criterion, {}).get(label, 0) for run in scores
                )
                for label in ("pass", "fail", "cannot_determine")
            }
            for criterion in GRADED_CRITERIA
        },
        "macro_excluded_brands": {
            name: sum(v[name] is None for v in brands.values()) for name in names
        },
        "macro_excluded_runs": {
            name: sum(s["metrics"].get(name) is None for s in scores) for name in names
        },
        "micro": {"counts": pooled, "metrics": _metrics(pooled)},
        "brand_metrics": brands,
        "confidence_intervals": intervals,
        "bootstrap": {
            "unit": "brand",
            "samples": BOOTSTRAP_SAMPLES,
            "seed": BOOTSTRAP_SEED,
            "confidence": 0.95,
        },
        "provisional": any(s.get("provisional", True) for s in scores),
    }
