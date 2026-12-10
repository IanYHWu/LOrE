"""Fixed-token-window and paired within-CoT analysis of saved 9B scores.

Run on a scheduled CPU node. Complete, non-overlapping windows are used for
absolute-position plots; incomplete tail windows are deliberately excluded.
Bootstrap intervals resample trajectories, not individual tokens. With more
than one dataset, also compute equal-weight dataset means and stratified
bootstrap intervals on the range with common support.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


WIDTHS = (1024, 2048, 4096, 8192)
METRICS = ("entropy_nats", "surprisal_nats", "top1_probability")


def interval(values: np.ndarray, rng: np.random.Generator,
             draws: int) -> list[float] | None:
    if len(values) < 2:
        return None
    sample = rng.integers(0, len(values), size=(draws, len(values)))
    means = values[sample].mean(axis=1)
    return [float(x) for x in np.quantile(means, [0.025, 0.975])]


def equal_dataset_stats(groups: list[np.ndarray], rng: np.random.Generator,
                        draws: int) -> tuple[float, list[float]]:
    """Equal-weight dataset means with stratified trajectory-bootstrap CI."""
    if not groups or any(len(values) < 2 for values in groups):
        raise ValueError("pooled estimates require at least two traces per dataset")
    means = [float(values.mean()) for values in groups]
    draws_by_dataset = [
        values[rng.integers(0, len(values), size=(draws, len(values)))].mean(axis=1)
        for values in groups
    ]
    pooled_draws = np.mean(np.stack(draws_by_dataset), axis=0)
    return float(np.mean(means)), [float(value) for value in
                                   np.quantile(pooled_draws, [0.025, 0.975])]


def paired_stats(traces: list[dict], key: str, rng: np.random.Generator,
                 draws: int) -> dict:
    diffs = np.asarray([trace[key] for trace in traces], dtype=np.float64)
    return {
        "trace_count": len(diffs),
        "mean": float(diffs.mean()),
        "median": float(np.median(diffs)),
        "bootstrap_95pct_ci_of_mean": interval(diffs, rng, draws),
        "fraction_decrease": float(np.mean(diffs < 0)),
        "decrease_count": int(np.sum(diffs < 0)),
    }


def correlation_with_repeat(pair_input: list[dict]) -> dict:
    entropy = np.asarray([row["delta_entropy"] for row in pair_input])
    repeat = np.asarray([row["delta_repeat8"] for row in pair_input])
    lengths = np.asarray([row["think_tokens"] for row in pair_input])
    design = np.column_stack((np.ones(len(lengths)), np.log(lengths)))
    residual_entropy = entropy - design @ np.linalg.lstsq(design, entropy, rcond=None)[0]
    residual_repeat = repeat - design @ np.linalg.lstsq(design, repeat, rcond=None)[0]
    return {
        "pearson_delta_entropy_vs_delta_repeat8": float(np.corrcoef(entropy, repeat)[0, 1]),
        "pearson_after_linear_adjustment_for_log_think_tokens": float(
            np.corrcoef(residual_entropy, residual_repeat)[0, 1]),
        "caveat": "descriptive association; 8-gram reuse grows with available history and is not a semantic-loop measure",
    }


def load_trace(path: Path, expected: dict) -> dict:
    table = pq.read_table(path, columns=list(METRICS))
    meta = json.loads(table.schema.metadata[b"cot_metrics"])
    n = int(meta["think_tokens_retokenized"])
    if meta["id"] != expected["id"] or not meta["has_close_think"]:
        raise ValueError(f"wrong ID or unclosed thinking in {path}")
    if n != int(meta["scored_tokens"]) or n != table.num_rows:
        raise ValueError(f"incomplete trace in {path}")
    arrays = {name: np.asarray(table[name].to_numpy(), dtype=np.float64)
              for name in METRICS}
    if any(not np.isfinite(values).all() for values in arrays.values()):
        raise ValueError(f"nonfinite score in {path}")
    if any((arrays[name] < 0).any() for name in ("entropy_nats", "surprisal_nats")):
        raise ValueError(f"negative entropy or surprisal in {path}")
    if (arrays["top1_probability"] < 0).any() or (arrays["top1_probability"] > 1).any():
        raise ValueError(f"invalid top-1 probability in {path}")
    return {"id": expected["id"], "dataset": expected["dataset"],
            "think_tokens": n, **arrays}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", required=True, nargs="+")
    ap.add_argument("--scores-dir", required=True, nargs="+")
    ap.add_argument("--relative-summary", required=True, nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--bootstrap", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=20260918)
    args = ap.parse_args()
    if args.bootstrap < 100:
        ap.error("bootstrap must be at least 100 draws")
    rng = np.random.default_rng(args.seed)
    manifests = [json.loads(Path(path).read_text()) for path in args.manifest]
    selected = [row for manifest in manifests for row in manifest["selected"]]
    relative_sources = [json.loads(Path(path).read_text())
                        for path in args.relative_summary]
    relative = {
        "trace_count": sum(source["trace_count"] for source in relative_sources),
        "traces": [trace for source in relative_sources for trace in source["traces"]],
    }
    if not selected or relative["trace_count"] != len(selected):
        raise ValueError("selected and relative-scored trace counts differ")
    selected_ids = {row["id"] for row in selected}
    if len(selected_ids) != len(selected):
        raise ValueError("duplicate selected trace ID")
    if {trace["id"] for trace in relative["traces"]} != selected_ids:
        raise ValueError("relative summary IDs differ from selected IDs")

    score_dirs = [Path(path) for path in args.scores_dir]

    grouped: dict[tuple[int, str], list[dict]] = defaultdict(list)
    per_trace = []
    for expected in selected:
        stem = hashlib.sha256(expected["id"].encode()).hexdigest()[:20]
        candidates = [directory / f"{stem}.parquet" for directory in score_dirs
                      if (directory / f"{stem}.parquet").is_file()]
        if len(candidates) != 1:
            raise ValueError(f"expected one score Parquet for {expected['id']}, found {candidates}")
        trace = load_trace(candidates[0], expected)
        n = trace["think_tokens"]
        for width in WIDTHS:
            count = n // width
            if count == 0:
                continue
            item = {"id": trace["id"], "dataset": trace["dataset"],
                    "think_tokens": n, "width": width, "full_window_count": count,
                    "excluded_tail_tokens": n % width}
            for metric in METRICS:
                item[metric] = trace[metric][:count * width].reshape(count, width).mean(axis=1)
            grouped[(width, trace["dataset"])].append(item)
            per_trace.append({"id": trace["id"], "dataset": trace["dataset"],
                              "width": width, "think_tokens": n,
                              "full_window_count": count,
                              "excluded_tail_tokens": n % width,
                              "first_entropy_nats": float(item["entropy_nats"][0]),
                              "last_entropy_nats": float(item["entropy_nats"][-1]),
                              "first_perplexity": math.exp(float(item["surprisal_nats"][0])),
                              "last_perplexity": math.exp(float(item["surprisal_nats"][-1]))})

    fixed_rows = []
    paired = {}
    for (width, dataset), traces in sorted(grouped.items()):
        paired_input = []
        for trace in traces:
            paired_input.append({
                "delta_entropy": float(trace["entropy_nats"][-1] - trace["entropy_nats"][0]),
                "delta_perplexity": float(math.exp(float(trace["surprisal_nats"][-1])) -
                                           math.exp(float(trace["surprisal_nats"][0]))),
                "delta_top1": float(trace["top1_probability"][-1] -
                                    trace["top1_probability"][0]),
            })
        paired[f"{dataset}/{width}"] = {
            "entropy_last_minus_first_full_window": paired_stats(
                paired_input, "delta_entropy", rng, args.bootstrap),
            "perplexity_last_minus_first_full_window": paired_stats(
                paired_input, "delta_perplexity", rng, args.bootstrap),
            "top1_last_minus_first_full_window": paired_stats(
                paired_input, "delta_top1", rng, args.bootstrap),
            "mean_excluded_tail_tokens": float(np.mean([
                trace["excluded_tail_tokens"] for trace in traces])),
        }
        for index in range(max(trace["full_window_count"] for trace in traces)):
            available = [trace for trace in traces if index < trace["full_window_count"]]
            entropy = np.asarray([trace["entropy_nats"][index] for trace in available])
            nll = np.asarray([trace["surprisal_nats"][index] for trace in available])
            top1 = np.asarray([trace["top1_probability"][index] for trace in available])
            h_ci = interval(entropy, rng, args.bootstrap)
            nll_ci = interval(nll, rng, args.bootstrap)
            fixed_rows.append({
                "width": width, "dataset": dataset, "window_index": index,
                "start_token": index * width, "end_token_exclusive": (index + 1) * width,
                "trace_count": len(available), "token_count": len(available) * width,
                "mean_entropy_nats": float(entropy.mean()),
                "entropy_ci_low": h_ci[0] if h_ci else None,
                "entropy_ci_high": h_ci[1] if h_ci else None,
                "mean_surprisal_nats": float(nll.mean()),
                "perplexity": math.exp(float(nll.mean())),
                "perplexity_ci_low": math.exp(nll_ci[0]) if nll_ci else None,
                "perplexity_ci_high": math.exp(nll_ci[1]) if nll_ci else None,
                "mean_top1_probability": float(top1.mean()),
            })

    relative_rows = []
    relative_paired = {}
    relative_trace_deltas = []
    relative_association = {}
    for dataset in sorted({row["dataset"] for row in selected}):
        traces = [trace for trace in relative["traces"] if trace["dataset"] == dataset]
        expected_count = sum(row["dataset"] == dataset for row in selected)
        if len(traces) != expected_count:
            raise ValueError(f"expected {expected_count} relative traces for {dataset}")
        for index in range(20):
            points = [trace["relative_bins"][index] for trace in traces]
            if any(point["bin"] != index for point in points):
                raise ValueError("relative bins not aligned")
            h = np.asarray([point["entropy_nats"] for point in points])
            nll = np.asarray([point["surprisal_nats"] for point in points])
            repeat = np.asarray([point["repeat8_fraction"] for point in points])
            h_ci = interval(h, rng, args.bootstrap)
            nll_ci = interval(nll, rng, args.bootstrap)
            r_ci = interval(repeat, rng, args.bootstrap)
            relative_rows.append({
                "dataset": dataset, "bin": index, "start_fraction": index / 20,
                "end_fraction": (index + 1) / 20, "trace_count": len(traces),
                "mean_entropy_nats": float(h.mean()),
                "entropy_ci_low": h_ci[0], "entropy_ci_high": h_ci[1],
                "perplexity": math.exp(float(nll.mean())),
                "perplexity_ci_low": math.exp(nll_ci[0]),
                "perplexity_ci_high": math.exp(nll_ci[1]),
                "repeat8_fraction": float(repeat.mean()),
                "repeat8_ci_low": r_ci[0], "repeat8_ci_high": r_ci[1],
            })
        pair_input = [{
            "id": trace["id"], "dataset": dataset,
            "think_tokens": trace["think_tokens"],
            "delta_entropy": trace["last_decile_entropy_nats"] -
                             trace["first_decile_entropy_nats"],
            "delta_perplexity": trace["last_decile_perplexity"] -
                                trace["first_decile_perplexity"],
            "delta_repeat8": trace["last_decile_repeat8_fraction"] -
                             trace["first_decile_repeat8_fraction"],
        } for trace in traces]
        relative_trace_deltas.extend(pair_input)
        relative_association[dataset] = correlation_with_repeat(pair_input)
        relative_paired[dataset] = {
            "entropy_last_minus_first_decile": paired_stats(
                pair_input, "delta_entropy", rng, args.bootstrap),
            "perplexity_last_minus_first_decile": paired_stats(
                pair_input, "delta_perplexity", rng, args.bootstrap),
            "repeat8_last_minus_first_decile": paired_stats(
                pair_input, "delta_repeat8", rng, args.bootstrap),
        }

    datasets = sorted({row["dataset"] for row in selected})
    pooled_fixed_rows = []
    pooled_relative_rows = []
    pooled_relative_paired = {}
    pooled_association = None
    if len(datasets) > 1:
        min_support = 8
        for width in WIDTHS:
            max_index = max(trace["full_window_count"]
                            for dataset in datasets for trace in grouped[(width, dataset)])
            for index in range(max_index):
                by_dataset = {
                    dataset: [trace for trace in grouped[(width, dataset)]
                              if index < trace["full_window_count"]]
                    for dataset in datasets
                }
                # Hold the set of contributing datasets fixed; otherwise a
                # later "pooled" trend could merely change its composition.
                if any(len(traces) < min_support for traces in by_dataset.values()):
                    break
                h_groups = [np.asarray([trace["entropy_nats"][index] for trace in
                                        by_dataset[dataset]]) for dataset in datasets]
                nll_groups = [np.asarray([trace["surprisal_nats"][index] for trace in
                                          by_dataset[dataset]]) for dataset in datasets]
                top1_groups = [np.asarray([trace["top1_probability"][index] for trace in
                                           by_dataset[dataset]]) for dataset in datasets]
                h, h_ci = equal_dataset_stats(h_groups, rng, args.bootstrap)
                nll, nll_ci = equal_dataset_stats(nll_groups, rng, args.bootstrap)
                top1, _ = equal_dataset_stats(top1_groups, rng, args.bootstrap)
                support = {dataset: len(by_dataset[dataset]) for dataset in datasets}
                pooled_fixed_rows.append({
                    "width": width, "window_index": index,
                    "start_token": index * width,
                    "end_token_exclusive": (index + 1) * width,
                    "dataset_count": len(datasets), "support_by_dataset": support,
                    "trace_count": sum(support.values()),
                    "mean_entropy_nats": h,
                    "entropy_ci_low": h_ci[0], "entropy_ci_high": h_ci[1],
                    "mean_surprisal_nats": nll, "perplexity": math.exp(nll),
                    "perplexity_ci_low": math.exp(nll_ci[0]),
                    "perplexity_ci_high": math.exp(nll_ci[1]),
                    "mean_top1_probability": top1,
                })

        traces_by_dataset = {
            dataset: [trace for trace in relative["traces"]
                      if trace["dataset"] == dataset] for dataset in datasets
        }
        for index in range(20):
            groups = {
                dataset: [trace["relative_bins"][index]
                          for trace in traces_by_dataset[dataset]]
                for dataset in datasets
            }
            if any(point["bin"] != index for points in groups.values()
                   for point in points):
                raise ValueError("pooled relative bins not aligned")
            def metric_groups(key: str) -> list[np.ndarray]:
                return [np.asarray([point[key] for point in groups[dataset]],
                                   dtype=np.float64) for dataset in datasets]
            h, h_ci = equal_dataset_stats(metric_groups("entropy_nats"), rng,
                                          args.bootstrap)
            nll, nll_ci = equal_dataset_stats(metric_groups("surprisal_nats"), rng,
                                              args.bootstrap)
            repeat, repeat_ci = equal_dataset_stats(
                metric_groups("repeat8_fraction"), rng, args.bootstrap)
            pooled_relative_rows.append({
                "bin": index, "start_fraction": index / 20,
                "end_fraction": (index + 1) / 20,
                "dataset_count": len(datasets), "trace_count": len(selected),
                "mean_entropy_nats": h,
                "entropy_ci_low": h_ci[0], "entropy_ci_high": h_ci[1],
                "perplexity": math.exp(nll),
                "perplexity_ci_low": math.exp(nll_ci[0]),
                "perplexity_ci_high": math.exp(nll_ci[1]),
                "repeat8_fraction": repeat,
                "repeat8_ci_low": repeat_ci[0],
                "repeat8_ci_high": repeat_ci[1],
            })
        for key, label in (
            ("delta_entropy", "entropy_last_minus_first_decile"),
            ("delta_perplexity", "perplexity_last_minus_first_decile"),
            ("delta_repeat8", "repeat8_last_minus_first_decile"),
        ):
            groups = [np.asarray([row[key] for row in relative_trace_deltas
                                  if row["dataset"] == dataset])
                      for dataset in datasets]
            mean, ci = equal_dataset_stats(groups, rng, args.bootstrap)
            pooled_relative_paired[label] = {
                "trace_count": len(relative_trace_deltas), "mean": mean,
                "bootstrap_95pct_ci_of_mean": ci,
                "decrease_count": int(sum(np.sum(group < 0) for group in groups)),
            }
        pooled_association = correlation_with_repeat(relative_trace_deltas)

    selection_rules = [manifest.get("selection_rule", manifest.get(
        "selection", "selected complete CoTs")) for manifest in manifests]
    result = {
        "methods": {
            "sample": selection_rules[0] if len(selection_rules) == 1 else selection_rules,
            "fixed_windows": "non-overlapping complete windows from token 0; partial tails excluded; equal weight per available trajectory",
            "absolute_survivor_bias": "later windows include only trajectories at least that long",
            "perplexity": "exp(mean observed-token surprisal), never mean per-token perplexity",
            "intervals": f"{args.bootstrap} bootstrap resamples of trajectories; descriptive for selected sample, not population confidence",
            "relative_bins": "20 equal-progress bins per trace; every trace contributes to each bin",
            "repeat8": "fraction of exact 8-token shingles seen earlier in the same trace",
            "pooled": "equal weight to each dataset at each position; stratified bootstrap resamples trajectories within datasets; absolute windows shown only while every dataset has at least eight contributing CoTs",
        },
        "widths": list(WIDTHS), "trace_count": len(selected),
        "total_thinking_tokens": int(sum(row["think_tokens"] for row in selected)),
        "fixed_windows": fixed_rows, "fixed_paired": paired,
        "relative_bins": relative_rows, "relative_paired": relative_paired,
        "relative_trace_deltas": relative_trace_deltas,
        "relative_entropy_repeat_association": relative_association,
        "per_trace_fixed": per_trace,
        "pooled_fixed_windows": pooled_fixed_rows,
        "pooled_relative_bins": pooled_relative_rows,
        "pooled_relative_paired": pooled_relative_paired,
        "pooled_entropy_repeat_association": pooled_association,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n")
    with out.with_suffix(".csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fixed_rows[0].keys())
        writer.writeheader()
        writer.writerows(fixed_rows)
    if pooled_fixed_rows:
        pooled_csv = out.with_name(out.stem + "_pooled.csv")
        with pooled_csv.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=pooled_fixed_rows[0].keys())
            writer.writeheader()
            writer.writerows(pooled_fixed_rows)
    print(f"wrote {out} and {out.with_suffix('.csv')}; "
          f"{len(selected)} traces, {len(fixed_rows)} fixed-window aggregate rows",
          flush=True)


if __name__ == "__main__":
    main()
