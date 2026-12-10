"""Summarize v4 generation tokens, latency, retries, and priced API cost."""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

DEFAULT_PRICING = Path(__file__).with_name("pricing_2026-08-11.json")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _percentile(values: list[float], quantile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    position = (len(ordered) - 1) * quantile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def _price(record: dict[str, Any], pricing: dict[str, Any]) -> float | None:
    rates = (pricing.get("per_million_tokens") or {}).get(record.get("model"))
    if rates is None:
        return None
    input_tokens = int(record.get("input_tokens", 0) or 0)
    cached_tokens = min(input_tokens, int(record.get("cached_input_tokens", 0) or 0))
    uncached_tokens = input_tokens - cached_tokens
    output_tokens = int(record.get("output_tokens", 0) or 0)
    threshold = int(rates.get("long_context_threshold_input_tokens", 0) or 0)
    long_context = bool(threshold and input_tokens > threshold)
    input_multiplier = (
        float(rates.get("long_context_input_multiplier", 1.0)) if long_context else 1.0
    )
    output_multiplier = (
        float(rates.get("long_context_output_multiplier", 1.0)) if long_context else 1.0
    )
    return (
        uncached_tokens * float(rates["input"]) * input_multiplier
        + cached_tokens
        * float(rates.get("cached_input", rates["input"]))
        * input_multiplier
        + output_tokens * float(rates["output"]) * output_multiplier
    ) / 1_000_000


def _aggregate(
    records: list[dict[str, Any]], pricing: dict[str, Any]
) -> dict[str, Any]:
    latencies = [float(row.get("latency_s", 0.0) or 0.0) for row in records]
    costs = [_price(row, pricing) for row in records]
    priced_costs = [value for value in costs if value is not None]
    return {
        "calls": len(records),
        "successful_calls": sum(bool(row.get("success")) for row in records),
        "failed_calls": sum(not bool(row.get("success")) for row in records),
        "attempts": sum(int(row.get("attempts", 0) or 0) for row in records),
        "usage_missing_calls": sum(
            not (
                bool(row.get("usage_available"))
                or bool(row.get("usage_estimated"))
            )
            for row in records
        ),
        "usage_estimated_calls": sum(
            bool(row.get("usage_estimated")) for row in records
        ),
        "usage_incomplete_calls": sum(
            bool(row.get("usage_incomplete")) for row in records
        ),
        "input_tokens": sum(int(row.get("input_tokens", 0) or 0) for row in records),
        "cached_input_tokens": sum(
            int(row.get("cached_input_tokens", 0) or 0) for row in records
        ),
        "output_tokens": sum(int(row.get("output_tokens", 0) or 0) for row in records),
        "reasoning_tokens": sum(
            int(row.get("reasoning_tokens", 0) or 0) for row in records
        ),
        "total_tokens": sum(int(row.get("total_tokens", 0) or 0) for row in records),
        "cumulative_call_latency_s": sum(latencies),
        "cumulative_queue_time_s": sum(
            float(row.get("queue_time_s", 0.0) or 0.0) for row in records
        ),
        "mean_call_latency_s": sum(latencies) / len(latencies) if latencies else 0.0,
        "p50_call_latency_s": _percentile(latencies, 0.5),
        "p95_call_latency_s": _percentile(latencies, 0.95),
        "estimated_priced_api_cost_usd": sum(priced_costs),
        "unpriced_models": sorted(
            {
                str(row.get("model", ""))
                for row, cost in zip(records, costs, strict=True)
                if cost is None
            }
        ),
    }


def build_report(run_dir: str | Path, pricing_path: str | Path) -> dict[str, Any]:
    run_dir = Path(run_dir)
    pricing_path = Path(pricing_path)
    pricing = json.loads(pricing_path.read_text(encoding="utf-8"))
    records = _read_jsonl(run_dir / "generation_metrics.jsonl")
    invocations = _read_jsonl(run_dir / "run_invocations.jsonl")

    by_phase: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_route: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in records:
        by_phase[str(row.get("phase", "unknown"))].append(row)
        route_key = "/".join(
            [
                str(row.get("route_name", "unknown")),
                str(row.get("model", "unknown")),
                str(row.get("reasoning_effort") or "default"),
            ]
        )
        by_route[route_key].append(row)

    overall = _aggregate(records, pricing)
    driver_elapsed = sum(float(row.get("elapsed_s", 0.0) or 0.0) for row in invocations)
    latest = invocations[-1] if invocations else {}
    problem_count = int(latest.get("problems", 0) or 0)
    trajectory_count = int(latest.get("trajectories", 0) or 0)
    cost = float(overall["estimated_priced_api_cost_usd"])
    overall.update(
        {
            "recorded_driver_elapsed_s": driver_elapsed,
            "successful_invocations": len(invocations),
            "latest_problem_count": problem_count,
            "latest_trajectory_count": trajectory_count,
            "priced_cost_per_problem_usd": (
                cost / problem_count if problem_count else None
            ),
            "priced_cost_per_trajectory_usd": (
                cost / trajectory_count if trajectory_count else None
            ),
        }
    )
    return {
        "schema_version": 1,
        "run_dir": str(run_dir.resolve()),
        "pricing": pricing,
        "notes": [
            "output_tokens already include reasoning tokens; reasoning_tokens are a diagnostic subset",
            "usage_estimated marks client-side token estimates for streams cancelled before provider usage arrived",
            "usage_incomplete marks calls containing at least one attempt with neither reported nor estimated usage",
            "priced cost excludes models absent from the pricing table, including local GPU serving",
            "cumulative call latency overlaps under concurrency and is not wall-clock runtime",
        ],
        "overall": overall,
        "by_phase": {
            name: _aggregate(rows, pricing) for name, rows in sorted(by_phase.items())
        },
        "by_route_model_effort": {
            name: _aggregate(rows, pricing) for name, rows in sorted(by_route.items())
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir")
    parser.add_argument("--pricing", default=str(DEFAULT_PRICING))
    parser.add_argument("--output", default="")
    args = parser.parse_args(argv)
    report = build_report(args.run_dir, args.pricing)
    rendered = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if args.output:
        Path(args.output).write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
