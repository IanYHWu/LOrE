"""Analyze target depth at fixed omitted-context gaps and plot through block 16."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq


COLORS = {1: "#77AADD", 2: "#EE8866", 4: "#44BB99"}
MARKERS = {1: "o", 2: "s", 4: "d"}


def bootstrap_mean_ci(values, rng, draws=20_000):
    values = np.asarray(values, dtype=float)
    samples = values[rng.integers(0, len(values), size=(draws, len(values)))].mean(1)
    return float(values.mean()), *np.quantile(samples, [0.025, 0.975]).tolist()


def summarize_curve(frame, metric, rng):
    rows = []
    for (target, gap), group in frame.groupby(["target_block", "hidden_blocks"], sort=True):
        mean, low, high = bootstrap_mean_ci(group[metric], rng)
        rows.append({
            "target_block": int(target), "omitted_blocks": int(gap),
            "mean": mean, "ci95_low": low, "ci95_high": high,
            "n_sources": int(group.id.nunique()),
        })
    return pd.DataFrame(rows)


def style_axis(axis):
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.grid(True, linestyle="--", alpha=0.2)
    axis.set_axisbelow(True)
    axis.axhline(0, color="#555555", linewidth=1.4, linestyle=":")
    axis.set_xticks([2, 4, 6, 8, 10, 12, 14, 16])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--max-target-block", type=int, default=16)
    parser.add_argument("--bootstrap-seed", type=int, default=20260923)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data = pq.read_table(args.input).to_pandas()
    data = data[data.target_block <= args.max_target_block].copy()
    rng = np.random.default_rng(args.bootstrap_seed)

    full = data.drop_duplicates(["id", "target_block"])
    depth_rows = []
    for target, group in full.groupby("target_block", sort=True):
        row = {"target_block": int(target), "n_sources": int(group.id.nunique())}
        for metric, label in (("full_mean_entropy_nats", "entropy"),
                              ("full_mean_nll_nats", "nll")):
            mean, low, high = bootstrap_mean_ci(group[metric], rng)
            row.update({label: mean, f"{label}_ci95_low": low,
                        f"{label}_ci95_high": high})
        depth_rows.append(row)
    depth = pd.DataFrame(depth_rows)
    depth.to_csv(out_dir / "target_depth_summary.csv", index=False)

    gaps = (1, 2, 4)
    fixed = data[data.hidden_blocks.isin(gaps)].copy()
    curve_frames = []
    for condition in ("early_prefix", "recent_window"):
        for metric, label in (("delta_entropy_nats_per_token", "entropy"),
                              ("delta_nll_nats_per_token", "nll")):
            result = summarize_curve(fixed[fixed.condition == condition], metric, rng)
            result["condition"] = condition
            result["metric"] = label
            curve_frames.append(result)
    fixed_summary = pd.concat(curve_frames, ignore_index=True)
    fixed_summary.to_csv(out_dir / "fixed_gap_depth_summary.csv", index=False)

    # Pre-specified, well-supported paired depth comparisons. For gap g, the
    # early-prefix condition omits the g blocks immediately before the target.
    comparisons = [(1, 2, 5), (2, 3, 6), (4, 5, 9)]
    paired_summary = {}
    for gap, start, end in comparisons:
        subset = fixed[(fixed.condition == "early_prefix") &
                       (fixed.hidden_blocks == gap) &
                       (fixed.target_block.isin([start, end]))]
        for metric, label in (("delta_entropy_nats_per_token", "entropy"),
                              ("delta_nll_nats_per_token", "nll")):
            paired = subset.pivot(index="id", columns="target_block", values=metric).dropna()
            change = paired[end] - paired[start]
            mean, low, high = bootstrap_mean_ci(change, rng)
            paired_summary[f"gap_{gap}_{label}"] = {
                "start_target": start, "end_target": end,
                "n_paired_sources": int(len(paired)),
                "start_mean": float(paired[start].mean()),
                "end_mean": float(paired[end].mean()),
                "change": mean, "change_ci95": [low, high],
            }
    (out_dir / "target_depth_stats.json").write_text(json.dumps({
        "input": args.input, "max_target_block": args.max_target_block,
        "bootstrap_seed": args.bootstrap_seed,
        "paired_fixed_recent_suffix_comparisons": paired_summary,
    }, indent=2) + "\n")

    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 16, "axes.labelsize": 17, "axes.titlesize": 18,
        "legend.fontsize": 13,
    })
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True,
                             sharex=True, sharey="row")
    panels = [
        ("entropy", "early_prefix", "(a) Omit recent suffix: entropy"),
        ("entropy", "recent_window", "(b) Omit earliest prefix: entropy"),
        ("nll", "early_prefix", "(c) Omit recent suffix: NLL"),
        ("nll", "recent_window", "(d) Omit earliest prefix: NLL"),
    ]
    for axis, (metric, condition, title) in zip(axes.flat, panels):
        frame = fixed_summary[(fixed_summary.metric == metric) &
                              (fixed_summary.condition == condition)]
        for gap in gaps:
            line = frame[frame.omitted_blocks == gap]
            axis.plot(line.target_block, line["mean"], color=COLORS[gap],
                      marker=MARKERS[gap], linewidth=3.2, markersize=6.5,
                      label=f"$g={gap}$")
            axis.fill_between(line.target_block, line.ci95_low, line.ci95_high,
                              color=COLORS[gap], alpha=0.18)
        axis.set_title(title)
        style_axis(axis)
    axes[0, 0].set_ylabel("Entropy penalty (nats / token)")
    axes[1, 0].set_ylabel("NLL penalty (nats / token)")
    axes[1, 0].set_xlabel("Target block $t$")
    axes[1, 1].set_xlabel("Target block $t$")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.01),
               ncol=3, frameon=False)
    fig.savefig(out_dir / "prediction_gain_fixed_gap_depth.pdf", dpi=300,
                bbox_inches="tight")
    fig.savefig(out_dir / "prediction_gain_fixed_gap_depth.png", dpi=300,
                bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
