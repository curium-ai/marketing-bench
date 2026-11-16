"""Locate one brand's task in the dataset folder.

Each brand directory holds everything a run needs:

    <data>/<split>/<brand>/
        task.json             brand id and name, split, audit date, snapshot id, owned domains
        site/                 the test site the agent audits (manifest.json, pages/, text/, assets/)
        answer_key.json       the answer key, which only the grader reads
        sources/              archived sources the answer key cites, for the grader
        rendered_styles.json  each block's on-screen style, for the grader
"""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel

from .models import GoldLedger, Snapshot
from .storage import read_json

SPLITS = ("train", "validation")
DATA_ENV = "MARKETING_BENCH_DATA"


class Task(BaseModel):
    brand_id: str
    brand_name: str
    split: str
    audit_date: str
    snapshot_id: str
    gold_version: str
    owned_domains: list[str] = []


class TaskPaths(BaseModel):
    root: Path
    task: Task

    @property
    def site(self) -> Path:
        return self.root / "site"

    @property
    def answer_key(self) -> Path:
        return self.root / "answer_key.json"

    @property
    def sources(self) -> Path:
        return self.root / "sources"

    @property
    def rendered_styles(self) -> Path:
        return self.root / "rendered_styles.json"


def load_task(data_root: Path, brand_id: str) -> TaskPaths:
    matches = [Path(data_root) / split / brand_id for split in SPLITS]
    found = [path for path in matches if (path / "task.json").is_file()]
    if not found:
        known = ", ".join(list_brands(data_root)) or "none"
        raise ValueError(f"No task for brand {brand_id!r} under {data_root} (known: {known})")
    paths = TaskPaths(root=found[0], task=Task.model_validate(read_json(found[0] / "task.json")))
    if paths.task.brand_id != brand_id:
        raise ValueError(f"{found[0]}/task.json names brand {paths.task.brand_id!r}")
    return paths


def list_brands(data_root: Path, split: str | None = None) -> list[str]:
    splits = [split] if split else list(SPLITS)
    return sorted(
        path.parent.name for name in splits for path in (Path(data_root) / name).glob("*/task.json")
    )


def check_task(paths: TaskPaths) -> tuple[Snapshot, GoldLedger]:
    """Read the site manifest and answer key and check they belong to this task."""
    task = paths.task
    manifest = Snapshot.model_validate(read_json(paths.site / "manifest.json"))
    ledger = GoldLedger.model_validate(read_json(paths.answer_key))
    expected = (task.brand_id, task.snapshot_id, task.audit_date)
    for name, actual in (
        ("site manifest", (manifest.brand_id, manifest.snapshot_id, manifest.audit_date)),
        ("answer key", (ledger.brand_id, ledger.snapshot_id, ledger.audit_date)),
    ):
        if actual != expected:
            raise ValueError(f"{paths.root}: {name} does not match task.json")
    if ledger.version != task.gold_version:
        raise ValueError(f"{paths.root}: answer key version {ledger.version} != task.json")
    return manifest, ledger
