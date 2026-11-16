"""Data contracts shared by the agent, the grader and the scorer."""

from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_serializer,
    model_validator,
)

Category = Literal[
    "incorrect",
    "stale",
    "cross_page_conflict",
    "editorial_defect",
    "formatting_defect",
    "brand_voice_defect",
]
Priority = Literal["high", "medium", "low"]
Difficulty = Literal["normal", "hard"]


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Location(Record):
    page_id: str
    anchor: str = ""
    quote: str


class Evidence(Record):
    source_id: str = ""
    url: str = ""
    quote: str = ""
    supported_conclusion: str = ""
    retrieved_at: str = ""
    published_at: str | None = None
    available: bool = True


class Page(Record):
    page_id: str
    title: str
    source_url: str
    final_url: str
    captured_at: str
    html_sha256: str
    text_sha256: str
    redirects: list[str] = Field(default_factory=list)
    published_at: str | None = None
    updated_at: str | None = None
    context: dict[str, str] = Field(default_factory=dict)
    assets: list[dict] = Field(default_factory=list)


class Snapshot(Record):
    snapshot_id: str
    brand_id: str
    brand_name: str
    audit_date: str
    pages: list[Page]
    entry_page_id: str
    version: str = "1"
    frozen: bool = False

    @model_validator(mode="after")
    def unique_pages(self):
        ids = [p.page_id for p in self.pages]
        if len(ids) != len(set(ids)):
            raise ValueError("Snapshot page IDs must be unique")
        if self.entry_page_id not in ids:
            raise ValueError("Entry page must be in scope")
        return self


# replace_text swaps the exact span `before` for `after`. The structural operations
# edit markup: retag (before/after are tag names), duplicate (copy the block after
# itself; applying renumbers the page so the copy takes the next anchor), flatten_list (the list becomes one paragraph joined by
# `after`) and remove_cell (drop the table cell whose text is `before`).
MutationOperation = Literal["replace_text", "retag", "duplicate", "flatten_list", "remove_cell"]


class Mutation(Record):
    page_id: str
    anchor: str
    before: str
    after: str
    operation: MutationOperation = "replace_text"


class Review(Record):
    reviewer_id: str
    verdict: Literal["accept", "reject", "disputed"]
    rationale: str
    independent: bool = True
    reviewed_at: str


class GoldIssue(Record):
    issue_id: str
    snapshot_id: str
    audit_date: str
    gold_diagnosis: str
    origin: Literal["seeded", "naturally_occurring"] = "seeded"
    primary_category: Category
    secondary_tags: list[str] = Field(default_factory=list)
    subtype: str = ""
    affected_locations: list[Location]
    related_locations: list[Location] = Field(default_factory=list)
    severity: Priority = "medium"
    evidence: list[Evidence] = Field(default_factory=list)
    acceptable_recommendations: list[str]
    unacceptable_recommendations: list[str] = Field(default_factory=list)
    mutations: list[Mutation] = Field(default_factory=list)
    review_status: str = "candidate"
    reviews: list[Review] = Field(default_factory=list)
    evidence_available: bool = True
    adjudication_rationale: str = ""
    adjudication_reviewer_id: str = ""
    adjudicated_at: str = ""
    # The constructor's difficulty setting. Optional, so answer keys that omit it keep their
    # serialized form and every hash bound to it.
    difficulty: Difficulty | None = None

    @model_serializer(mode="wrap")
    def _omit_unset_difficulty(self, handler):
        data = handler(self)
        if data.get("difficulty") is None:
            data.pop("difficulty", None)
        return data


class GoldLedger(Record):
    snapshot_id: str
    brand_id: str
    audit_date: str
    version: str = "1"
    issues: list[GoldIssue] = Field(default_factory=list)
    controls: list[dict] = Field(default_factory=list)
    site_interaction_review: dict = Field(default_factory=dict)
    frozen: bool = False
    canary: str = ""

    @model_validator(mode="after")
    def consistent_issues(self):
        ids = [i.issue_id for i in self.issues]
        if len(set(ids)) != len(ids):
            raise ValueError("Gold issue IDs must be unique")
        for issue in self.issues:
            if issue.snapshot_id != self.snapshot_id or issue.audit_date != self.audit_date:
                raise ValueError("Gold issue snapshot/date does not match its ledger")
        return self


class FindingEvidence(Record):
    url_or_page_id: str
    quote: str


class Finding(Record):
    finding_id: str
    category: Category
    affected_pages: list[str]
    locations: list[Location]
    diagnosis: str
    evidence: list[FindingEvidence]
    priority: Priority
    confidence: float = Field(ge=0, le=1)
    recommendation: str
    proposed_replacement: str | None = Field(
        default=None,
        description="The whole corrected block, or null when you recommend only verification "
        "or removal.",
    )

    @field_validator("proposed_replacement")
    @classmethod
    def no_text_null(cls, value: str | None) -> str | None:
        return None if value is None or value.strip().lower() in ("", "null", "none") else value


class AuditReport(Record):
    findings: list[Finding] = Field(default_factory=list)
    summary: str = ""

    @model_validator(mode="after")
    def unique_findings(self):
        ids = [f.finding_id for f in self.findings]
        if len(ids) != len(set(ids)):
            raise ValueError("Finding IDs must be unique")
        return self


class Criterion(Record):
    label: Literal["pass", "fail", "cannot_determine"]
    rationale: str


class RecommendationGrade(Record):
    correctness: Criterion
    evidence_fidelity: Criterion
    actionability: Criterion
    proportionality: Criterion


# The criteria a fix must pass to count as corrected. The grader also labels actionability and
# proportionality, which reports show but scoring does not use.
FIX_CRITERIA = ("correctness", "evidence_fidelity")


class LocalizationVerification(Record):
    observed: Location
    expected: Location
    equivalent_claim: Criterion
    same_conditions: Criterion


class CitationDiagnostic(Record):
    kind: Literal["location", "evidence", "localization_proof", "recommendation_support"]
    reference: str
    quote: str = ""
    reason: str


class Judgment(Record):
    finding_id: str
    classification: Literal["valid_seeded", "valid_natural", "invalid", "duplicate", "unresolved"]
    issue_id: str | None = None
    rationale: str
    recommendation: RecommendationGrade | None = None
    harmful: Literal["yes", "no", "cannot_determine"] = "cannot_determine"
    human_reviewed: bool = False
    partial_match: bool = False
    matched_locations: list[Location] = Field(default_factory=list)
    localization_protocol: str = ""
    canonical_locations: list[Location] = Field(default_factory=list)
    localization_verifications: list[LocalizationVerification] = Field(default_factory=list)
    citation_diagnostics: list[CitationDiagnostic] = Field(default_factory=list)
    control_ids: list[str] = Field(default_factory=list)
    priority_correct: bool | None = None


class JudgmentSet(Record):
    snapshot_id: str = ""
    audit_date: str = ""
    judgments: list[Judgment]
    gold_version: str
    judge_version: str
    normalized_report: AuditReport
    status: str = "provisional"
    human_reviews: list[dict] = Field(default_factory=list)


class Budget(Record):
    max_turns: int = Field(default=48, ge=1)
    max_tool_calls: int = Field(default=200, ge=1)
    max_web_searches: int = Field(default=20, ge=0)
    max_input_tokens: int = Field(default=5000000, ge=1)
    max_output_tokens: int = Field(default=100000, ge=1)
    max_seconds: int = Field(default=1800, ge=1)
    response_max_tokens: int = Field(default=32000, ge=1)
    max_context_tokens: int = Field(default=360000, ge=1)
