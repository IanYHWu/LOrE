#!/usr/bin/env python3
"""Token accounting and scoring for RSA / RC budget curves.

Point t of a T-round run is "stop after round t":

* RSA (``--aggregate-every-round``): aggregate population t, i.e. ``finals[t+1]``.
  Cost = population tokens of rounds 1..t + that one aggregation; earlier points'
  aggregations are probes and are not charged to later points. A trajectory that
  stopped early has no answer at later points (scores 0).
* RC (``--every-round-finals``): round t's own candidate, ``finals[t]``. Cost =
  reasoning of rounds 1..t + the summaries of rounds 1..t-1 that fed them. A
  trajectory that stopped early (invalid reasoning/summary) keeps its last answer,
  as the RC harness itself returns it, at the tokens it actually spent.

Tokens are realized generated tokens of the saved, decoded completions (prompts
and judge calls excluded), the same accounting as the LOrE budget curve.

``slim``       one pass over full rollouts: per-round token counts + the finals the
               judges need, without the multi-MB populations.
``summarize``  join slim rollouts with --all-depths judgments into a per-round table.
"""
from __future__ import annotations

import argparse
import glob
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path


def _texts_by_round(record: dict) -> tuple[list[list[str]], list[str | None]]:
    """Population texts per round, and the aggregation text of every round."""
    populations = [
        [candidate.get("raw") or "" for candidate in population]
        for population in record.get("populations") or []
    ]
    aggregations = [
        (aggregation or {}).get("raw") if aggregation else None
        for aggregation in record.get("round_aggregations") or []
    ]
    final = record.get("final_aggregation")
    if final is not None and len(aggregations) < len(populations):
        aggregations.append(final.get("raw") or "")
    return populations, aggregations


def _rsa_points(record: dict, count) -> list[dict]:
    populations, aggregations = _texts_by_round(record)
    finals = record.get("finals") or {}
    population_tokens = [sum(count(text) for text in pop) for pop in populations]
    points = []
    for round_number in range(1, len(populations) + 1):
        aggregation = (
            aggregations[round_number - 1] if round_number <= len(aggregations) else None
        )
        depth = str(round_number + 1)
        points.append({
            "round": round_number,
            "depth": int(depth) if depth in finals and aggregation is not None else None,
            "tokens": sum(population_tokens[:round_number])
            + (count(aggregation) if aggregation is not None else 0),
        })
    return points


def _rc_points(record: dict, count) -> list[dict]:
    finals = record.get("finals") or {}
    points, spent = [], 0
    for step in record.get("steps") or []:
        spent += count(step.get("reasoning_raw") or "")
        depth = str(step["round_number"])
        points.append({
            "round": step["round_number"],
            "depth": int(depth) if depth in finals else None,
            "tokens": spent,
        })
        # Summaries (rejected attempts included) are charged to the next round.
        spent += sum(count(raw) for raw in step.get("summary_failed_raws") or [])
        spent += count(step.get("summary_raw") or "")
    return points


def slim_record(record: dict, count) -> dict:
    if record.get("algorithm") == "rc":
        return {
            "algorithm": "rc",
            "problem_id": record["problem_id"],
            "sample_idx": record.get("sample_idx", 0),
            "problem": record.get("problem"),
            "model": record.get("model"),
            "termination_reason": record.get("termination_reason"),
            "rounds_completed": record.get("rounds_completed"),
            "final_answer": record.get("final_answer"),
            "finals": record.get("finals") or {},
            "points": _rc_points(record, count),
        }
    populations, aggregations = _texts_by_round(record)
    return {
        "points": _rsa_points(record, count),
        "algorithm": record.get("algorithm"),
        "problem_id": record["problem_id"],
        "sample_idx": record.get("sample_idx", 0),
        "problem": record.get("problem"),
        "model": record.get("model"),
        "termination_reason": record.get("termination_reason"),
        "rounds_completed": record.get("rounds_completed"),
        "final_answer": record.get("final_answer"),
        "finals": record.get("finals") or {},
        "round_tokens": [sum(count(text) for text in pop) for pop in populations],
        "aggregation_tokens": [
            count(text) if text is not None else None for text in aggregations
        ],
    }


def cmd_slim(args: argparse.Namespace) -> int:
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(Path(args.tokenizer) / "tokenizer.json"))

    def count(text: str) -> int:
        return len(tokenizer.encode(text, add_special_tokens=False).ids) if text else 0

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    seen: dict[tuple, dict] = {}
    for filename in sorted(set(sum((glob.glob(p) for p in args.rollouts), []))):
        for line in Path(filename).open():
            if line.strip():
                record = json.loads(line)
                if record.get("algorithm") not in ("rsa", "rc"):
                    continue
                key = (str(record["problem_id"]), int(record.get("sample_idx", 0)))
                seen[key] = slim_record(record, count)   # a resumed retry wins
    tmp = out.with_suffix(out.suffix + ".tmp")
    with tmp.open("w") as stream:
        for key in sorted(seen):
            stream.write(json.dumps(seen[key], ensure_ascii=False) + "\n")
    tmp.replace(out)
    print(f"slimmed {len(seen)} trajectories -> {out}", flush=True)
    return 0


def point_at(slim: dict, round_number: int) -> tuple[int | None, int]:
    """(finals depth to score or None, generated tokens) if stopping after a round."""
    points = slim["points"]
    if slim.get("algorithm") == "rc":
        # RC returns its last valid answer: a round whose reasoning never closed </think>
        # (cut at the token cap -> invalid_reasoning, depth None) keeps the previous
        # round's answer, and so do the rounds after the trajectory stopped.
        seen = points[:round_number]
        valid = [p["depth"] for p in seen if p["depth"] is not None]
        return (valid[-1] if valid else None), (seen[-1]["tokens"] if seen else 0)
    if round_number <= len(points):
        point = points[round_number - 1]
        return point["depth"], point["tokens"]
    return None, sum(slim.get("round_tokens") or [])    # RSA stopped: nothing to show

def point_tokens(slim: dict, round_number: int) -> int:
    return point_at(slim, round_number)[1]


def _score(bench: str, row: dict) -> tuple[float, bool]:
    """(score in [0, 1], judge error) under the paper's metrics."""
    if bench == "imo":
        ok = bool(row.get("parse_ok")) and row.get("score_normalized") is not None
        return (row["score_normalized"] if ok else 0.0), not ok
    if bench == "arxiv":
        return float(row.get("correct") is True), row.get("status") != "done"
    bad = row.get("score") is None or bool(row.get("error"))
    return (row.get("score") or 0) / 7, bad


def summarize(bench: str, slims: list[dict], judgments: list[dict],
              rounds: int = 0) -> list[dict]:
    judged = {
        (str(row["problem_id"]), int(row.get("sample_idx", 0)), int(row["depth"])): row
        for row in judgments
        if row.get("depth") is not None
    }
    rounds = rounds or max((len(s["points"]) for s in slims), default=0)
    table = []
    for round_number in range(1, rounds + 1):
        scores, tokens = [], []
        by_replicate: dict[int, list[float]] = defaultdict(list)
        missing = errors = unjudged = 0
        for slim in slims:
            replicate = by_replicate[int(slim.get("sample_idx", 0))]
            depth, spent = point_at(slim, round_number)
            tokens.append(spent)
            if depth is None:
                missing += 1          # no answer at this point: scores 0
                scores.append(0.0)
                replicate.append(0.0)
                continue
            key = (str(slim["problem_id"]), int(slim.get("sample_idx", 0)), depth)
            row = judged.get(key)
            if row is None:
                unjudged += 1
                scores.append(0.0)
                replicate.append(0.0)
                continue
            score, error = _score(bench, row)
            errors += error
            scores.append(score)
            replicate.append(score)
        n = len(slims)
        # Each sample index is one full, independent pass over the benchmark.
        means = [sum(v) / len(v) for _k, v in sorted(by_replicate.items())]
        spread = statistics.stdev(means) if len(means) > 1 else 0.0
        table.append({
            "round": round_number,
            "n": n,
            "mean_tokens": sum(tokens) / n if n else 0.0,
            "score": sum(scores) / n if n else 0.0,
            "replicate_scores": means,
            "replicate_std": spread,
            "missing_final": missing,
            "unjudged": unjudged,
            "judge_errors": errors,
        })
    return table


def _load_jsonl(patterns: list[str]) -> list[dict]:
    rows = []
    for filename in sorted(set(sum((glob.glob(p) for p in patterns), []))):
        rows.extend(json.loads(line) for line in Path(filename).open() if line.strip())
    return rows


def cmd_summarize(args: argparse.Namespace) -> int:
    slims = _load_jsonl(args.slim)
    if args.expected and len(slims) != args.expected:
        print(f"warning: {len(slims)} trajectories, expected {args.expected}",
              file=sys.stderr)
    table = summarize(args.bench, slims, _load_jsonl(args.judgments), args.rounds)
    print(json.dumps({"bench": args.bench, "trajectories": len(slims), "rounds": table},
                     indent=2))
    print()
    print("| round | n | mean generated tokens | score | ± std over replicates | "
          "replicates | missing | unjudged | judge err |")
    print("|---:|---:|---:|---:|---:|---|---:|---:|---:|")
    for row in table:
        reps = " / ".join(f"{v:.3f}" for v in row["replicate_scores"])
        print(f"| {row['round']} | {row['n']} | {row['mean_tokens']:,.0f} | "
              f"{row['score']:.4f} | {row['replicate_std']:.4f} | {reps} | "
              f"{row['missing_final']} | {row['unjudged']} | {row['judge_errors']} |")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    slim = sub.add_parser("slim")
    slim.add_argument("--rollouts", nargs="+", required=True, help="globs")
    slim.add_argument("--tokenizer", required=True, help="dir holding tokenizer.json")
    slim.add_argument("--out", required=True)
    summ = sub.add_parser("summarize")
    summ.add_argument("--bench", choices=("tcs", "arxiv", "imo"), required=True)
    summ.add_argument("--slim", nargs="+", required=True, help="globs")
    summ.add_argument("--judgments", nargs="+", required=True, help="globs")
    summ.add_argument("--expected", type=int, default=0)
    summ.add_argument("--rounds", type=int, default=0,
                      help="Configured T (default: the longest trajectory).")
    args = parser.parse_args()
    sys.exit(cmd_slim(args) if args.cmd == "slim" else cmd_summarize(args))


if __name__ == "__main__":
    main()
