"""Command line: run the audit agent on a brand's task, grade the run, and summarize scores."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

from openai import OpenAI, OpenAIError

from .agent import _snapshot_integrity, run_basic_agent, tool_definitions
from .baselines import (
    NOP_VERSION,
    ORACLE_VERSION,
    assumed_correct_judgments,
    nop_report,
    oracle_evidence_index,
    oracle_report,
)
from .brand_domains import snapshot_brand_domains
from .config import get_api_key, get_model, get_provider_key, get_setting, load_budget
from .experiment_costs import MeteredClient, MeteredSearch, SpendLedger
from .judge import JUDGE_MAX_INPUT_TOKENS, JUDGE_VERSION, judge_report
from .models import AuditReport, GoldLedger, JudgmentSet
from .providers import PROVIDER_KEYS, model_client
from .rendering import RENDER_VERSION, snapshot_styles
from .results import load_graded_run, markdown, summarize
from .scoring import SCORER_VERSION, score_run
from .search import KEY as SEARCH_KEY
from .search import ParallelSearch, excluded_domains
from .snapshot import SnapshotView, serve_snapshot
from .storage import read_json, sha256, utc_now, write_json
from .tasks import DATA_ENV, SPLITS, TaskPaths, check_task, list_brands, load_task

JUDGE_MODEL_HELP = (
    "Grader model (default gpt-6-sol, the published grader). The grader runs on OpenAI's API, "
    "so this must be an OpenAI model name, with or without the openai/ prefix"
)
# Per run, agent and grader together. The paper's costliest model averaged under $16 an audit.
DEFAULT_SPEND_CAP_USD = 50.0


def _data_root(value: Path | None) -> Path:
    return (value or Path(get_setting(DATA_ENV) or "data")).resolve()


def _brands(args) -> list[str]:
    if args.brand and args.split:
        raise ValueError("Pass --brand or --split, not both")
    if args.split:
        brands = list_brands(args.data, args.split)
        if not brands:
            raise ValueError(f"No {args.split} tasks under {args.data}")
        return brands
    if not args.brand:
        raise ValueError("Pass --brand BRAND (repeatable) or --split {train,validation}")
    return args.brand


def _slug(model: str) -> str:
    return model.replace("/", "--")


def _ledger(run_dir: Path, cap: float) -> SpendLedger:
    ledger = SpendLedger(run_dir / "spend.sqlite")
    ledger.set_cap(cap)
    return ledger


def _dry_run(paths: TaskPaths, search: bool, external: bool) -> dict:
    """Load every input a run and its grading read, and call no model."""
    manifest, ledger = check_task(paths)
    view = SnapshotView(paths.site)
    _snapshot_integrity(view, sha256((paths.site / "manifest.json").read_bytes()))
    blocked = snapshot_brand_domains(paths.site, paths.task.owned_domains)
    cited = {
        item.source_id.removesuffix(".json")
        for issue in ledger.issues
        for item in issue.evidence
        if item.source_id
    }
    archived = {path.stem for path in paths.sources.glob("*.json")}
    styles = read_json(paths.rendered_styles) if paths.rendered_styles.exists() else {}
    return {
        "brand": paths.task.brand_id,
        "split": paths.task.split,
        "pages": len(manifest.pages),
        "issues": len(ledger.issues),
        "answer_key_version": ledger.version,
        "blocked_domains": len(blocked),
        "search_excluded_domains": len(excluded_domains(blocked)),
        "cited_sources_archived": f"{len(cited & archived)}/{len(cited)}",
        "rendered_styles": styles.get("version") == RENDER_VERSION
        and set(styles.get("pages", {})) == {page.page_id for page in manifest.pages},
        "tools": [tool.get("name") for tool in tool_definitions(search, external)],
    }


def _record_run(run_dir: Path, paths: TaskPaths, model: str, index: int) -> None:
    write_json(
        run_dir / "task.json",
        {**paths.task.model_dump(mode="json"), "model": model, "run": index, "at": utc_now()},
    )


def _run_one(paths: TaskPaths, run_dir: Path, model: str, args, budget) -> str:
    ledger = _ledger(run_dir, args.spend_cap)
    client = MeteredClient(model_client(model), ledger, "agent")
    search_client = None
    if not args.no_web:
        search_client = MeteredSearch(
            ParallelSearch(get_provider_key(SEARCH_KEY)), ledger, "search"
        )
    run_basic_agent(
        paths.site,
        run_dir,
        model,
        budget,
        search=not args.no_web,
        external=not args.no_web,
        client=client,
        search_client=search_client,
        owned_domains=paths.task.owned_domains,
    )
    return read_json(run_dir / "run.json")["status"]


def _grade(run_dir: Path, data: Path, judge_model: str, spend_cap: float, workers: int) -> dict:
    record = read_json(run_dir / "task.json")
    paths = load_task(data, record["brand_id"])
    _, ledger = check_task(paths)
    judging = run_dir / "judging"
    if (judging / "judgments.json").exists():
        raise ValueError(f"{judging} is already graded; use `score` to re-score it")
    # The judge reads the sources the answer key cites from judging/gold_evidence.
    if paths.sources.is_dir():
        shutil.copytree(paths.sources, judging / "gold_evidence", dirs_exist_ok=True)
    write_json(judging / "answer_key.json", ledger)
    styles_path = paths.rendered_styles
    if not styles_path.exists():
        styles_path = judging / "rendered_styles.json"
    client = MeteredClient(
        OpenAI(api_key=get_api_key(), max_retries=0),
        _ledger(run_dir, spend_cap),
        "judge",
        max_input_tokens=JUDGE_MAX_INPUT_TOKENS,
    )
    judgments = judge_report(
        paths.site,
        ledger,
        AuditReport.model_validate(read_json(run_dir / "report.json")),
        judging,
        judge_model,
        client=client,
        workers=workers,
        styles=snapshot_styles(paths.site, styles_path),
    )
    write_json(judging / "judgments.json", judgments)
    return _score(run_dir)


def _score(run_dir: Path) -> dict:
    judging = run_dir / "judging"
    ledger = GoldLedger.model_validate(read_json(judging / "answer_key.json"))
    judgments = JudgmentSet.model_validate(read_json(judging / "judgments.json"))
    scores = score_run(ledger, judgments, allow_candidates=True)
    write_json(run_dir / "scores.json", scores)
    return scores["metrics"]


def _headline(metrics: dict) -> dict:
    return {
        "detected": metrics["seeded_recall"],
        "corrected": metrics["actionable_seeded_recall"],
        "harmful_fix_rate_upper": metrics["harmful_recommendation_rate_upper"],
    }


def _graded_dirs(paths: list[Path]) -> list[Path]:
    """Run directories holding judging/judgments.json, given the runs or folders above them."""
    found = []
    for path in paths:
        if (path / "judging" / "judgments.json").exists():
            found.append(path)
        else:
            found += sorted(p.parent.parent for p in path.rglob("judging/judgments.json"))
    return found


def _key_status(name: str) -> bool:
    try:
        if name == "OPENAI_API_KEY":
            get_api_key()
        else:
            get_provider_key(name)
        return True
    except ValueError:
        return False


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="marketing-bench",
        description="Marketing-Bench: audit a brand website snapshot and grade the findings.",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=None,
        help=f"Dataset folder with train/ and validation/ (default: ${DATA_ENV} or ./data)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("doctor", help="Show which keys are set (never their values) and the tasks")

    p = sub.add_parser("list", help="List the brands in the dataset")
    p.add_argument("--split", choices=SPLITS)

    p = sub.add_parser("run", help="Run the audit agent on one or more brands")
    p.add_argument("--brand", action="append", help="A brand id; repeat for several")
    p.add_argument("--split", choices=SPLITS, help="Every brand of a split")
    p.add_argument("--model", default=None, help="e.g. gpt-6-sol, anthropic/claude-opus-5-5")
    p.add_argument("--runs", type=int, default=1, help="Independent runs per brand (paper: 3)")
    p.add_argument("--output", type=Path, default=Path("runs"))
    p.add_argument("--grade", action="store_true", help="Grade each run as soon as it ends")
    p.add_argument("--judge-model", default=None, help=JUDGE_MODEL_HELP)
    p.add_argument("--no-web", action="store_true", help="Remove web_search and fetch_external")
    p.add_argument("--spend-cap", type=float, default=DEFAULT_SPEND_CAP_USD, help="USD per run")
    p.add_argument("--dry-run", action="store_true", help="Load each task; call no model")

    p = sub.add_parser("grade", help="Grade finished runs with the benchmark grader")
    p.add_argument("runs", nargs="+", type=Path, help="Run directories (each has task.json)")
    p.add_argument("--judge-model", default=None, help=JUDGE_MODEL_HELP)
    p.add_argument("--spend-cap", type=float, default=DEFAULT_SPEND_CAP_USD, help="USD per run")
    p.add_argument("--workers", type=int, default=4, help="Grader batches in flight")

    p = sub.add_parser("score", help="Re-score graded runs from their saved judgments (offline)")
    p.add_argument("runs", nargs="+", type=Path)

    p = sub.add_parser("summarize", help="Detected and corrected shares per model")
    p.add_argument("runs", nargs="+", type=Path, help="Graded run directories or their parents")
    p.add_argument("--output", type=Path, help="Also write the table (.md) and data (.json)")

    p = sub.add_parser("serve", help="Serve a brand's test site on localhost")
    p.add_argument("--brand", required=True)
    p.add_argument("--port", type=int, default=8000)

    p = sub.add_parser("baseline", help="Floor and ceiling checks of the grader")
    p.add_argument("--brand", required=True)
    p.add_argument("agent", choices=["nop", "oracle"])
    p.add_argument("--output", type=Path, required=True, help="A fresh directory")
    p.add_argument(
        "--judge",
        choices=["llm", "assumed-correct"],
        default=None,
        help="assumed-correct (oracle only, the oracle's default) checks the scorer alone with "
        "no model call; llm (the nop's default) uses the grader, which makes no call for nop",
    )
    p.add_argument("--judge-model", default=None, help=JUDGE_MODEL_HELP)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    args.data = _data_root(args.data)
    try:
        if args.command == "doctor":
            keys = ["OPENAI_API_KEY", *PROVIDER_KEYS.values(), SEARCH_KEY]
            print(
                json.dumps(
                    {
                        "keys_set": {name: _key_status(name) for name in keys},
                        "model": get_model(),
                        "judge_model": get_model(True),
                        "judge_version": JUDGE_VERSION,
                        "scorer_version": SCORER_VERSION,
                        "data": str(args.data),
                        "brands": {split: list_brands(args.data, split) for split in SPLITS},
                    },
                    indent=2,
                )
            )
        elif args.command == "list":
            for brand in list_brands(args.data, args.split):
                task = load_task(args.data, brand).task
                print(f"{task.split:<11} {task.brand_id:<12} {task.brand_name}")
        elif args.command == "run":
            model = args.model or get_model()
            budget = load_budget()
            brands = _brands(args)
            if args.runs < 1:
                raise ValueError("--runs must be at least 1")
            if args.dry_run:
                for brand in brands:
                    paths = load_task(args.data, brand)
                    report = _dry_run(paths, not args.no_web, not args.no_web)
                    print(json.dumps({**report, "model": model}, indent=2))
                print(f"Budget: {budget.model_dump()}")
                return 0
            failed = 0
            for brand in brands:
                paths = load_task(args.data, brand)
                check_task(paths)
                for index in range(1, args.runs + 1):
                    run_dir = args.output.resolve() / _slug(model) / brand / f"run-{index}"
                    if (run_dir / "run.json").exists():
                        print(f"{run_dir}: already run, skipped", flush=True)
                        continue
                    run_dir.mkdir(parents=True, exist_ok=True)
                    _record_run(run_dir, paths, model, index)
                    status = _run_one(paths, run_dir, model, args, budget)
                    print(f"{run_dir}: {status}", flush=True)
                    if status != "completed":
                        failed += 1
                        continue
                    if args.grade:
                        metrics = _grade(
                            run_dir,
                            args.data,
                            args.judge_model or get_model(True),
                            args.spend_cap,
                            4,
                        )
                        print(json.dumps(_headline(metrics)), flush=True)
            return 1 if failed else 0
        elif args.command == "grade":
            for run_dir in args.runs:
                metrics = _grade(
                    run_dir.resolve(),
                    args.data,
                    args.judge_model or get_model(True),
                    args.spend_cap,
                    args.workers,
                )
                print(f"{run_dir}: {json.dumps(_headline(metrics))}", flush=True)
        elif args.command == "score":
            for run_dir in _graded_dirs(args.runs):
                print(f"{run_dir}: {json.dumps(_headline(_score(run_dir)))}", flush=True)
        elif args.command == "summarize":
            graded = [path for path in _graded_dirs(args.runs) if (path / "scores.json").exists()]
            runs = [load_graded_run(path) for path in graded]
            if not runs:
                raise ValueError("No graded runs (scores.json) found")
            summaries = summarize(runs)
            table = markdown(summaries)
            print(table, end="")
            if args.output:
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.with_suffix(".md").write_text(table, encoding="utf-8")
                write_json(
                    args.output.with_suffix(".json"), [s.model_dump(mode="json") for s in summaries]
                )
        elif args.command == "serve":
            serve_snapshot(load_task(args.data, args.brand).site, "127.0.0.1", args.port)
        elif args.command == "baseline":
            if args.output.exists():
                raise ValueError(f"Use a fresh directory; {args.output} already exists")
            args.judge = args.judge or ("assumed-correct" if args.agent == "oracle" else "llm")
            if args.agent == "nop" and args.judge == "assumed-correct":
                raise ValueError("assumed-correct judging applies to the oracle only")
            paths = load_task(args.data, args.brand)
            _, ledger = check_task(paths)
            report = oracle_report(ledger) if args.agent == "oracle" else nop_report()
            args.output.mkdir(parents=True)
            write_json(args.output / "report.json", report)
            if args.agent == "oracle":
                write_json(args.output / "evidence" / "index.json", oracle_evidence_index(ledger))
            judging = args.output / "judging"
            if args.judge == "assumed-correct":
                judgments = assumed_correct_judgments(ledger, report)
            else:
                if paths.sources.is_dir():
                    shutil.copytree(paths.sources, judging / "gold_evidence")
                judgments = judge_report(
                    paths.site, ledger, report, judging, args.judge_model or get_model(True)
                )
            # The same layout as a graded run, so `score` and `summarize` read it.
            version = ORACLE_VERSION if args.agent == "oracle" else NOP_VERSION
            write_json(judging / "answer_key.json", ledger)
            write_json(judging / "judgments.json", judgments)
            write_json(
                args.output / "run.json",
                {
                    "model": version,
                    "agent_version": version,
                    "judge": args.judge,
                    "status": "completed",
                    "at": utc_now(),
                },
            )
            scores = {"metrics": _score(args.output)}
            print(
                json.dumps(
                    {
                        "agent": version,
                        "judge": args.judge,
                        "findings": len(report.findings),
                        **_headline(scores["metrics"]),
                    },
                    indent=2,
                )
            )
        return 0
    except (ValueError, OSError, RuntimeError, OpenAIError) as exc:
        # Never echo provider exception bodies: they can contain authentication material.
        if type(exc).__module__.startswith("openai"):
            print(
                f"Model request failed ({type(exc).__name__}). Check keys and quota.",
                file=sys.stderr,
            )
        else:
            print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
