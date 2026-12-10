#!/usr/bin/env python3
"""Summarise LOrE round-level direction roles (output of ``lore_direction_roles``).

Shares are pooled over directions: the share of ``new_approach`` in round ``r`` is the number of
round-``r`` directions labelled ``new_approach`` over all round-``r`` directions, across runs.
Two x-axes are reported:

- ``round``: the orchestrator round (0-based), so later rounds only count runs that reached them;
- ``position``: the round's relative position in its run, ``(r + 0.5) / num_rounds``, binned into
  ``--num-bins`` equal bins (default 8, comparable to CoT token octiles).

Each table is given for all runs and, when outcomes were recorded, for correct and incorrect runs.
A 95% problem-bootstrap interval is given for the new_approach share. Writes ``round_roles.csv``,
``position_roles.csv``, ``summary.json`` and ``report.md`` into ``--input-dir``.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

ROLES = ("new_approach", "continuation", "verification")


def load_runs(input_dir: Path) -> list[dict[str, Any]]:
    runs = [json.loads(p.read_text()) for p in sorted((input_dir / "runs").glob("*.json"))]
    if not runs:
        raise SystemExit(f"no labelled runs in {input_dir / 'runs'}")
    return runs


def keyed_directions(run: dict[str, Any], axis: str, num_bins: int) -> list[tuple[int, str]]:
    n = len(run["rounds"])
    out = []
    for rec in run["rounds"]:
        r = rec["round"]
        key = r if axis == "round" else min(num_bins - 1, int((r + 0.5) / n * num_bins))
        out.extend((key, d["role"]) for d in rec["directions"])
    return out


def table(runs: list[dict[str, Any]], axis: str, num_bins: int, n_boot: int, seed: int) -> list[dict[str, Any]]:
    per_run = [keyed_directions(run, axis, num_bins) for run in runs]
    keys = sorted({k for dirs in per_run for k, _ in dirs})
    counts = {k: Counter() for k in keys}
    runs_at = Counter()
    for dirs in per_run:
        for k in {k for k, _ in dirs}:
            runs_at[k] += 1
        for k, role in dirs:
            counts[k][role] += 1
    rng = random.Random(seed)
    boots: dict[int, list[float]] = {k: [] for k in keys}
    for _ in range(n_boot):
        sample = [per_run[rng.randrange(len(per_run))] for _ in per_run]
        num, den = Counter(), Counter()
        for dirs in sample:
            for k, role in dirs:
                den[k] += 1
                num[k] += role == "new_approach"
        for k in keys:
            if den[k]:
                boots[k].append(num[k] / den[k])
    rows = []
    for k in keys:
        total = sum(counts[k].values())
        b = sorted(boots[k])
        lo, hi = (b[int(0.025 * (len(b) - 1))], b[int(0.975 * (len(b) - 1))]) if b else (None, None)
        rows.append(
            {
                axis: k if axis == "round" else k + 1,
                "runs": runs_at[k],
                "directions": total,
                **{f"{role}_share": counts[k][role] / total for role in ROLES},
                "new_approach_ci_low": lo,
                "new_approach_ci_high": hi,
            }
        )
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fmt(rows: list[dict[str, Any]], axis: str) -> str:
    head = f"| {axis} | runs | directions | new_approach [95% CI] | continuation | verification |\n|---|---|---|---|---|---|\n"
    body = "".join(
        f"| {r[axis]} | {r['runs']} | {r['directions']} | {100 * r['new_approach_share']:.1f} "
        f"[{100 * r['new_approach_ci_low']:.1f}, {100 * r['new_approach_ci_high']:.1f}] | "
        f"{100 * r['continuation_share']:.1f} | {100 * r['verification_share']:.1f} |\n"
        for r in rows
    )
    return head + body


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--num-bins", type=int, default=8)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    runs = load_runs(args.input_dir)
    groups = {"all": runs}
    outcomes = [r["metadata"].get("outcome") for r in runs]
    if all(o is not None for o in outcomes):
        groups["correct"] = [r for r in runs if r["metadata"]["outcome"]["correct"]]
        groups["incorrect"] = [r for r in runs if not r["metadata"]["outcome"]["correct"]]

    summary: dict[str, Any] = {"num_runs": len(runs), "groups": {}}
    report = [f"# LOrE direction roles: {args.input_dir.name}\n",
              f"{len(runs)} runs (one per problem), "
              f"{sum(r['metadata']['num_rounds'] for r in runs)} rounds, "
              f"{sum(r['metadata']['num_directions'] for r in runs)} directions; "
              f"prompt {runs[0]['metadata']['prompt_version']}, judge {runs[0]['metadata']['judge_model']} "
              f"({runs[0]['metadata']['reasoning_effort']}).\n"]
    round_rows, position_rows = [], []
    for name, group in groups.items():
        if not group:
            continue
        by_round = table(group, "round", args.num_bins, args.bootstrap, args.seed)
        by_pos = table(group, "position", args.num_bins, args.bootstrap, args.seed)
        total = Counter(d["role"] for r in group for rec in r["rounds"] for d in rec["directions"])
        n_dirs = sum(total.values())
        summary["groups"][name] = {
            "runs": len(group),
            "mean_rounds": sum(r["metadata"]["num_rounds"] for r in group) / len(group),
            "overall_share": {role: total[role] / n_dirs for role in ROLES},
            "by_round": by_round,
            "by_position": by_pos,
        }
        round_rows += [{"group": name, **row} for row in by_round]
        position_rows += [{"group": name, **row} for row in by_pos]
        share = ", ".join(f"{role} {100 * total[role] / n_dirs:.1f}%" for role in ROLES)
        report.append(f"\n## {name} ({len(group)} runs, mean {summary['groups'][name]['mean_rounds']:.1f} rounds)\n\n"
                      f"Overall: {share}.\n\n### By round (0-based)\n\n{fmt(by_round, 'round')}\n"
                      f"### By relative position ({args.num_bins} bins)\n\n{fmt(by_pos, 'position')}")
    write_csv(args.input_dir / "round_roles.csv", round_rows)
    write_csv(args.input_dir / "position_roles.csv", position_rows)
    (args.input_dir / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    (args.input_dir / "report.md").write_text("\n".join(report))
    print("\n".join(report))


if __name__ == "__main__":
    main()
