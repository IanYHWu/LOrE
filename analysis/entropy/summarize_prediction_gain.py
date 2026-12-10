"""Validate task coverage and compute restricted-minus-full H and NLL gaps."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


def validate_task_coverage(rows: list[dict], coverage: dict) -> None:
    """Require the exact task grid described by coverage.json."""
    expected = set()
    for trace in coverage["traces"]:
        rollout_id = trace["id"]
        for target in range(2, int(trace["last_target_block"]) + 1):
            expected.add((rollout_id, target, "full", None))
            for k in range(1, target):
                expected.add((rollout_id, target, "early_prefix", k))
                expected.add((rollout_id, target, "recent_window", k))
    actual = {
        (row["id"], int(row["target_block"]), row["condition"], row["k"])
        for row in rows
    }
    if len(actual) != len(rows):
        raise ValueError("duplicate prediction task identity")
    if actual != expected:
        missing = sorted(expected - actual, key=str)[:5]
        unexpected = sorted(actual - expected, key=str)[:5]
        raise ValueError(
            "prediction task grid disagrees with coverage.json: "
            f"missing={missing}, unexpected={unexpected}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    root = Path(args.results_dir)
    coverage = json.loads((root / "coverage.json").read_text())
    files = sorted((root / "tasks").glob("**/*.parquet"))
    if len(files) != coverage["total_task_count"]:
        raise ValueError(
            f"expected {coverage['total_task_count']} tasks, found {len(files)}")
    rows = [pq.read_table(path).to_pylist()[0] for path in files]
    validate_task_coverage(rows, coverage)
    if any(int(row["target_tokens"]) != int(coverage["block_size"]) for row in rows):
        raise ValueError("result target length disagrees with coverage block size")
    full = {(row["id"], row["target_block"]): row
            for row in rows if row["condition"] == "full"}
    output = []
    for row in rows:
        if row["condition"] == "full":
            continue
        baseline = full.get((row["id"], row["target_block"]))
        if baseline is None:
            raise ValueError(f"missing full arm for {row['id']} block {row['target_block']}")
        if row["target_tokens"] != baseline["target_tokens"]:
            raise ValueError("restricted and full arms have different target lengths")
        delta_h = row["mean_entropy_nats"] - baseline["mean_entropy_nats"]
        delta_l = row["mean_nll_nats"] - baseline["mean_nll_nats"]
        delta_h_sum = row["entropy_sum_nats"] - baseline["entropy_sum_nats"]
        delta_l_sum = row["nll_sum_nats"] - baseline["nll_sum_nats"]
        output.append({
            **row,
            "full_mean_entropy_nats": baseline["mean_entropy_nats"],
            "full_mean_nll_nats": baseline["mean_nll_nats"],
            "delta_entropy_nats_per_token": delta_h,
            "delta_entropy_bits_per_token": delta_h / math.log(2),
            "delta_entropy_nats": delta_h_sum,
            "delta_entropy_bits": delta_h_sum / math.log(2),
            "delta_nll_nats_per_token": delta_l,
            "delta_nll_bits_per_token": delta_l / math.log(2),
            "delta_nll_nats": delta_l_sum,
            "delta_nll_bits": delta_l_sum / math.log(2),
            "perplexity_ratio": math.exp(min(delta_l, 100.0)),
        })
    table = pa.Table.from_pylist(output).replace_schema_metadata({
        b"prediction_gain": json.dumps({
            "definition": "restricted context minus uninterrupted full prior context",
            "entropy": "pathwise exact full-vocabulary predictive entropy",
            "nll": "observed-token negative log-likelihood",
        }).encode(),
    })
    destination = Path(args.out)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    pq.write_table(table, temporary, compression="zstd")
    os.replace(temporary, destination)
    print(f"validated {len(files)} tasks; wrote {len(output)} contrasts to {destination}")


if __name__ == "__main__":
    main()
