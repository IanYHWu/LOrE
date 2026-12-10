"""Command-line runner for v4 collection and deferred target synthesis."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .assemble import BuildPolicy, trajectory_exclusion_reason
from .config import RunConfig
from .parsing import stable_hash
from .pipeline import PipelineRunner
from .schema import F0Record, ProblemRecord


def load_problems(path: str | Path) -> list[ProblemRecord]:
    source = Path(path)
    text = source.read_text(encoding="utf-8")
    if source.suffix == ".jsonl":
        raw_rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    else:
        parsed = json.loads(text)
        raw_rows = parsed if isinstance(parsed, list) else parsed.get("problems", [])
    rows: list[ProblemRecord] = []
    # Skipped rather than fatal.  A batch of 501 problems is a day of GPU time,
    # and refusing to start over one malformed row throws all of it away to save
    # nothing: two rows in a 5,220-problem pool had an empty rubric, and each
    # one killed its whole shard at launch -- one of them on another cluster
    # entirely, hours after the run was handed over.  The skipped ids are
    # reported so a silent shortfall is still visible.
    skipped: list[str] = []
    for index, raw in enumerate(raw_rows):
        problem_id = str(raw.get("problem_id", raw.get("id", index)))
        problem = raw.get("problem", raw.get("question"))
        rubric = raw.get("rubric")
        if not isinstance(problem, str) or not problem.strip():
            skipped.append(f"{problem_id} (row {index}: empty problem)")
            continue
        if not isinstance(rubric, str) or not rubric.strip():
            skipped.append(f"{problem_id} (row {index}: empty rubric)")
            continue
        metadata = dict(raw.get("metadata", {}))
        for name in ("reference_solution", "reference_answer"):
            if name in raw and name not in metadata:
                metadata[name] = raw[name]
        rows.append(
            ProblemRecord(
                problem_id=problem_id,
                problem=problem,
                rubric=rubric,
                source=str(raw.get("source", "")),
                metadata=metadata,
            )
        )
    if skipped:
        print(
            f"WARNING: skipped {len(skipped)} malformed input row(s): "
            + ", ".join(skipped[:10])
            + ("..." if len(skipped) > 10 else ""),
            file=sys.stderr,
            flush=True,
        )
    if not rows:
        raise ValueError(f"{source}: no usable problems ({len(raw_rows)} rows read)")
    return rows


TrajectoryIdentity = tuple[str, str, str]


@dataclass
class ResumePlan:
    """Per-trajectory work selection plus an unchanged F0 corpus snapshot."""

    trajectory_indices: dict[str, set[int]] = field(default_factory=dict)
    preserved_f0: dict[str, F0Record] = field(default_factory=dict)
    skipped_by_verdict: dict[str, int] = field(default_factory=dict)
    requested: int = 0
    rerunning: int = 0


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _resume_verdict(bundle: dict[str, Any], policy: BuildPolicy) -> str:
    reason = trajectory_exclusion_reason(bundle, policy)
    if reason is None:
        return "complete"
    # Preserve the user-facing phase reason accepted by --retry-reason.
    return reason.removeprefix("outcome_")


def build_resume_plan(
    out_dir: Path,
    problems: list[ProblemRecord],
    config: RunConfig,
    retry_reasons: set[str] | None = None,
) -> ResumePlan:
    """Select unfinished expected identities without disturbing valid siblings."""

    state_path = out_dir / "collection_state.json"
    state = (
        json.loads(state_path.read_text(encoding="utf-8"))
        if state_path.exists()
        else {}
    )
    old_problems = state.get("problems") or {}

    # Two passes over byte offsets rather than one pass into memory.  A bundle
    # embeds every execution's reasoning and runs to several megabytes, and the
    # log is append-only, so superseded copies accumulate: a shard whose
    # trajectories had been amended twice held 1,310 lines for 435 identities,
    # 6.1GB on disk, and loading them all cost 47GB of RSS -- enough to be
    # OOM-killed mid-resume, which the supervisor then read as the run finishing.
    # Only the newest bundle per identity is ever used, so only that one is
    # resident here.
    offsets: dict[TrajectoryIdentity, int] = {}
    f0_by_hash: dict[str, F0Record] = {}
    path = out_dir / "trajectories.jsonl"
    if path.exists():
        with path.open("rb") as handle:
            position = 0
            for raw in handle:
                try:
                    bundle = json.loads(raw.decode("utf-8", "replace"))
                except ValueError:
                    position += len(raw)
                    continue
                outcome = bundle.get("outcome") or {}
                identity = (
                    str(outcome.get("problem_id", "")),
                    str(outcome.get("trajectory_id", "")),
                    str(outcome.get("version_id", "main")),
                )
                if all(identity):
                    offsets[identity] = position
                f0_data = bundle.get("f0")
                if isinstance(f0_data, dict):
                    f0_by_hash[stable_hash(f0_data)] = F0Record.from_dict(f0_data)
                position += len(raw)

    class _Bundles:
        """Lazy view: reads one bundle from disk on demand."""

        def __init__(self, path: Path, offsets: dict[TrajectoryIdentity, int]):
            self._path = path
            self._offsets = offsets

        def __contains__(self, identity: object) -> bool:
            return identity in self._offsets

        def get(self, identity: TrajectoryIdentity) -> dict[str, Any] | None:
            offset = self._offsets.get(identity)
            if offset is None:
                return None
            with self._path.open("rb") as handle:
                handle.seek(offset)
                return json.loads(handle.readline().decode("utf-8", "replace"))

    latest = _Bundles(path, offsets)
    for row in _read_jsonl(out_dir / "filtered_problems.jsonl"):
        f0_data = row.get("f0")
        if isinstance(f0_data, dict):
            f0_by_hash[stable_hash(f0_data)] = F0Record.from_dict(f0_data)

    policy = BuildPolicy(
        min_score=config.final_score_threshold,
        require_termination=config.require_termination_for_sft,
        allow_uncertain_f0=config.allow_uncertain_f0,
    )
    plan = ResumePlan()
    seen_problem_ids: set[str] = set()
    for problem in problems:
        if problem.problem_id in seen_problem_ids:
            raise ValueError(f"duplicate problem_id in input: {problem.problem_id!r}")
        seen_problem_ids.add(problem.problem_id)
        plan.requested += config.trajectories_per_problem
        expected_indices = set(range(config.trajectories_per_problem))
        old = old_problems.get(problem.problem_id)
        unchanged = bool(
            old and old.get("problem_hash") == stable_hash(problem.to_dict())
        )
        old_f0 = (
            f0_by_hash.get(str(old.get("f0_record_hash", "")))
            if unchanged
            else None
        )

        # A new/changed input, or a snapshot whose exact F0 record cannot be
        # recovered, must be assessed and collected as a new active problem.
        if not unchanged or old_f0 is None:
            plan.trajectory_indices[problem.problem_id] = expected_indices
            plan.rerunning += len(expected_indices)
            continue

        old_reason = str(old.get("reason") or "")
        if not old.get("eligible"):
            should_retry = retry_reasons is None or old_reason in retry_reasons
            if should_retry:
                plan.trajectory_indices[problem.problem_id] = expected_indices
                plan.rerunning += len(expected_indices)
            else:
                plan.preserved_f0[problem.problem_id] = old_f0
                plan.trajectory_indices[problem.problem_id] = set()
                verdict = old_reason or "f0_filtered"
                plan.skipped_by_verdict[verdict] = (
                    plan.skipped_by_verdict.get(verdict, 0)
                    + len(expected_indices)
                )
            continue

        # Reuse the exact F0 object for the whole unchanged problem, including
        # a failed sibling being retried after an unrelated F0 prompt change.
        plan.preserved_f0[problem.problem_id] = old_f0
        selected: set[int] = set()
        for index in expected_indices:
            identity = (problem.problem_id, f"trajectory-{index:04d}", "main")
            bundle = latest.get(identity)
            if (
                bundle is None
                or stable_hash(bundle.get("problem") or {}) != old.get("problem_hash")
                or stable_hash(bundle.get("f0") or {}) != old.get("f0_record_hash")
            ):
                selected.add(index)
                continue
            verdict = _resume_verdict(bundle, policy)
            if verdict != "complete" and (
                retry_reasons is None or verdict in retry_reasons
            ):
                selected.add(index)
                continue
            plan.skipped_by_verdict[verdict] = (
                plan.skipped_by_verdict.get(verdict, 0) + 1
            )
        plan.trajectory_indices[problem.problem_id] = selected
        plan.rerunning += len(selected)
    return plan


async def _run(
    config: RunConfig,
    problems: list[ProblemRecord],
    *,
    trajectory_indices: dict[str, set[int]] | None = None,
    preserved_f0: dict[str, F0Record] | None = None,
) -> dict[str, Any]:
    runner = PipelineRunner(config)
    traces = await runner.run(
        problems,
        trajectory_indices=trajectory_indices,
        preserved_f0=preserved_f0,
    )
    terminated = sum(row.outcome.terminated for row in traces)
    guided = sum(row.outcome.guided for row in traces)
    minimum_waived = sum(row.outcome.minimum_layers_waived for row in traces)
    productive_layers = sum(row.outcome.productive_layers for row in traces)
    scored = [
        row.final_judge.score for row in traces if row.final_judge.score is not None
    ]
    return {
        "problems": len(problems),
        "trajectories": len(traces),
        "terminated": terminated,
        "incomplete": len(traces) - terminated,
        "guided": guided,
        "minimum_waived": minimum_waived,
        "productive_layers": productive_layers,
        "judged": len(scored),
        "out_dir": str(Path(config.out_dir).resolve()),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--input", required=True, help="JSON or JSONL problems")
    parser.add_argument(
        "--resume",
        action="store_true",
        help=(
            "skip expected trajectory identities already eligible for the SFT "
            "corpus and re-run missing or ineligible identities. Use after "
            "fixing a prompt: the fix reaches failures without rewriting "
            "successful sibling trajectories."
        ),
    )
    parser.add_argument(
        "--retry-reason",
        action="append",
        metavar="REASON",
        help=(
            "with --resume, re-run only trajectories excluded for this reason "
            "(repeatable, e.g. --retry-reason f4_generation_failed). Any other "
            "exclusion is left alone. Defaults to retrying every exclusion."
        ),
    )
    args = parser.parse_args(argv)
    config = RunConfig.load(args.config)
    problems = load_problems(args.input)
    out_dir = Path(config.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    resumed: dict[str, Any] = {}
    trajectory_indices: dict[str, set[int]] | None = None
    preserved_f0: dict[str, F0Record] | None = None
    if args.resume:
        plan = build_resume_plan(
            out_dir,
            problems,
            config,
            set(args.retry_reason) if args.retry_reason else None,
        )
        trajectory_indices = plan.trajectory_indices
        preserved_f0 = plan.preserved_f0
        resumed = {
            "requested": plan.requested,
            "skipped": plan.requested - plan.rerunning,
            "rerunning": plan.rerunning,
            "skipped_by_verdict": plan.skipped_by_verdict,
        }
        print(
            f"resume: {resumed['rerunning']} of {resumed['requested']} trajectories "
            f"to re-run, {resumed['skipped']} already settled "
            f"{plan.skipped_by_verdict}",
            flush=True,
        )
        if not plan.rerunning:
            print("resume: no trajectories to run; refreshing active corpus state")
    elif (out_dir / "trajectories.jsonl").exists():
        print(
            "note: out_dir already holds trajectories; without --resume every "
            "problem is collected again and stale phase records are rebuilt "
            "wherever a prompt, config or route changed.",
            flush=True,
        )
    (out_dir / "run_config.json").write_text(
        json.dumps(config.to_dict(), ensure_ascii=False, indent=2, sort_keys=True)
        + "\n",
        encoding="utf-8",
    )
    invocation_id = uuid.uuid4().hex
    started_at = datetime.now(timezone.utc).isoformat()
    started = time.perf_counter()
    summary = asyncio.run(
        _run(
            config,
            problems,
            trajectory_indices=trajectory_indices,
            preserved_f0=preserved_f0,
        )
    )
    summary.update(
        {
            "schema_version": 1,
            "invocation_id": invocation_id,
            "started_at": started_at,
            "completed_at": datetime.now(timezone.utc).isoformat(),
            "elapsed_s": time.perf_counter() - started,
        }
    )
    if resumed:
        # The summary describes this invocation, not the directory: a resumed
        # run reports only what it re-ran, so record what it deliberately left
        # untouched or the totals read as a collapse in coverage.
        summary["resumed"] = resumed
    summary_path = out_dir / "run_summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    with (out_dir / "run_invocations.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(summary, ensure_ascii=False, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
