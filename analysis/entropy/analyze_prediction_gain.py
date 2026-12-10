"""Analyze and plot the Qwen3.5-9B TCSBench H/NLL context contrasts."""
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


COLORS = {"entropy": "#77AADD", "nll": "#EE8866",
          "early_prefix": "#EE8866", "recent_window": "#44BB99"}
MARKERS = {"entropy": "o", "nll": "s",
           "early_prefix": "o", "recent_window": "d"}
LABELS = {"early_prefix": "Early prefix", "recent_window": "Recent window"}


def bootstrap_mean_ci(values, rng, draws=20_000):
    values = np.asarray(values, dtype=float)
    samples = values[rng.integers(0, len(values), size=(draws, len(values)))].mean(1)
    return float(values.mean()), *np.quantile(samples, [0.025, 0.975]).tolist()


def curve(frame, x, y, rng):
    rows = []
    for value, group in frame.groupby(x, sort=True):
        mean, low, high = bootstrap_mean_ci(group[y], rng)
        rows.append({x: value, "mean": mean, "low": low, "high": high,
                     "n_sources": group["id"].nunique()})
    return pd.DataFrame(rows)


def draw_curve(axis, data, x, label, color, marker, linestyle="-"):
    axis.plot(data[x], data["mean"], label=label, color=color, marker=marker,
              linewidth=3.2, markersize=6.5, markevery=1, linestyle=linestyle)
    axis.fill_between(data[x], data["low"], data["high"], color=color, alpha=0.18)


def style_axis(axis):
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.grid(True, linestyle="--", alpha=0.2)
    axis.set_axisbelow(True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--bootstrap-seed", type=int, default=20260923)
    parser.add_argument("--max-target-block", type=int, default=16,
                        help="Inclusive target-block cutoff used in all summaries and plots")
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data = pq.read_table(args.input).to_pandas()
    data = data[data["target_block"] <= args.max_target_block].copy()
    if data.empty:
        raise ValueError("no rows remain after applying --max-target-block")
    rng = np.random.default_rng(args.bootstrap_seed)

    full = data.drop_duplicates(["id", "target_block"]).copy()
    source_condition = data.groupby(["id", "condition"], as_index=False)[
        ["delta_entropy_nats_per_token", "delta_nll_nats_per_token"]].mean()
    source_wide = source_condition.pivot(index="id", columns="condition")

    # Primary paired summaries.
    common = full[full["target_block"].isin([2, 5])].pivot(
        index="id", columns="target_block",
        values=["full_mean_entropy_nats", "full_mean_nll_nats"]).dropna()
    summary = {"input": args.input, "max_target_block": args.max_target_block,
               "n_sources": int(data["id"].nunique()),
               "n_contrasts": int(len(data)), "bootstrap_seed": args.bootstrap_seed}
    for metric, short in (("full_mean_entropy_nats", "entropy"),
                          ("full_mean_nll_nats", "nll")):
        difference = common[(metric, 5)] - common[(metric, 2)]
        mean, low, high = bootstrap_mean_ci(difference, rng)
        summary[f"full_{short}_t2"] = float(common[(metric, 2)].mean())
        summary[f"full_{short}_t5"] = float(common[(metric, 5)].mean())
        summary[f"full_{short}_t5_minus_t2"] = mean
        summary[f"full_{short}_t5_minus_t2_ci95"] = [low, high]

    for metric, short in (("delta_entropy_nats_per_token", "entropy"),
                          ("delta_nll_nats_per_token", "nll")):
        for condition in ("early_prefix", "recent_window"):
            values = source_condition.loc[source_condition.condition == condition, metric]
            mean, low, high = bootstrap_mean_ci(values, rng)
            summary[f"source_balanced_{condition}_{short}"] = mean
            summary[f"source_balanced_{condition}_{short}_ci95"] = [low, high]
        paired = (source_wide[(metric, "early_prefix")]
                  - source_wide[(metric, "recent_window")])
        mean, low, high = bootstrap_mean_ci(paired, rng)
        summary[f"source_balanced_early_minus_recent_{short}"] = mean
        summary[f"source_balanced_early_minus_recent_{short}_ci95"] = [low, high]
        summary[f"sources_early_gt_recent_{short}"] = int((paired > 0).sum())

    summary["gap_entropy_nll_correlation"] = float(np.corrcoef(
        data["delta_entropy_nats_per_token"], data["delta_nll_nats_per_token"])[0, 1])
    summary["full_entropy_nll_correlation"] = float(np.corrcoef(
        full["full_mean_entropy_nats"], full["full_mean_nll_nats"])[0, 1])

    # One omitted block: early_prefix omits the immediately preceding block;
    # recent_window omits the earliest block. Restrict to common t=2..5.
    omit_one = data[(data.hidden_blocks == 1) & (data.target_block <= 5)]
    omit_wide = omit_one.pivot(
        index=["id", "target_block"], columns="condition",
        values=["delta_entropy_nats_per_token", "delta_nll_nats_per_token"]).dropna()
    for metric, short in (("delta_entropy_nats_per_token", "entropy"),
                          ("delta_nll_nats_per_token", "nll")):
        paired = omit_wide[(metric, "early_prefix")] - omit_wide[(metric, "recent_window")]
        # Average within source before bootstrapping sources.
        paired_source = paired.groupby(level="id").mean()
        mean, low, high = bootstrap_mean_ci(paired_source, rng)
        summary[f"omit_immediate_minus_omit_earliest_{short}_t2_t5"] = mean
        summary[f"omit_immediate_minus_omit_earliest_{short}_t2_t5_ci95"] = [low, high]

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    source_condition.to_csv(out_dir / "source_condition_means.csv", index=False)

    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 15, "axes.labelsize": 16, "axes.titlesize": 17,
        "legend.fontsize": 12,
    })
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 8.5), constrained_layout=True)

    # (a) Uninterrupted full-history predictability.
    axis = axes[0, 0]
    for metric, short, label in (("full_mean_entropy_nats", "entropy", "Entropy"),
                                 ("full_mean_nll_nats", "nll", "NLL")):
        draw_curve(axis, curve(full, "target_block", metric, rng), "target_block",
                   label, COLORS[short], MARKERS[short])
    axis.set(title="(a) Full-history predictability", xlabel="Target block $t$",
             ylabel="Nats / token")
    axis.legend(frameon=False)
    style_axis(axis)

    # Only one block visible: b0 versus b_{t-1}.
    one_visible = data[data.k == 1]
    for column, metric, title in (
            (1, "delta_entropy_nats_per_token", "(b) One visible block: entropy"),
            (2, "delta_nll_nats_per_token", "(c) One visible block: NLL")):
        axis = axes[0, column]
        for condition in ("early_prefix", "recent_window"):
            frame = one_visible[one_visible.condition == condition]
            draw_curve(axis, curve(frame, "target_block", metric, rng), "target_block",
                       LABELS[condition], COLORS[condition], MARKERS[condition])
        axis.axhline(0, color="#555555", linewidth=1.5, linestyle=":")
        axis.set(title=title, xlabel="Target block $t$", ylabel="Penalty (nats / token)")
        axis.legend(frameon=False)
        style_axis(axis)

    # Exactly one block omitted: recent block versus earliest block.
    for column, metric, title in (
            (0, "delta_entropy_nats_per_token", "(d) One omitted block: entropy"),
            (1, "delta_nll_nats_per_token", "(e) One omitted block: NLL")):
        axis = axes[1, column]
        for condition, label in (("early_prefix", "Omit immediate predecessor"),
                                 ("recent_window", "Omit earliest block")):
            frame = data[(data.hidden_blocks == 1) & (data.condition == condition)]
            draw_curve(axis, curve(frame, "target_block", metric, rng), "target_block",
                       label, COLORS[condition], MARKERS[condition])
        axis.axhline(0, color="#555555", linewidth=1.5, linestyle=":")
        axis.set(title=title, xlabel="Target block $t$", ylabel="Penalty (nats / token)")
        axis.legend(frameon=False, loc="upper right")
        style_axis(axis)

    # Source-balanced aggregate penalties.
    axis = axes[1, 2]
    metrics = ["delta_entropy_nats_per_token", "delta_nll_nats_per_token"]
    x = np.arange(2)
    width = 0.34
    for offset, condition in ((-width / 2, "early_prefix"),
                              (width / 2, "recent_window")):
        means, lows, highs = [], [], []
        frame = source_condition[source_condition.condition == condition]
        for metric in metrics:
            mean, low, high = bootstrap_mean_ci(frame[metric], rng)
            means.append(mean); lows.append(mean - low); highs.append(high - mean)
        axis.bar(x + offset, means, width, label=LABELS[condition],
                 color=COLORS[condition], edgecolor="white")
        axis.errorbar(x + offset, means, yerr=[lows, highs], fmt="none",
                      ecolor="#333333", capsize=4, linewidth=1.6)
    axis.set(title="(f) Source-balanced aggregate", ylabel="Penalty (nats / token)",
             xticks=x, xticklabels=["Entropy", "NLL"])
    axis.legend(frameon=False)
    axis.spines["top"].set_visible(False); axis.spines["right"].set_visible(False)
    axis.grid(axis="y", linestyle="--", alpha=0.2); axis.set_axisbelow(True)

    for axis in axes.flat:
        axis.set_xticks([2, 6, 10, 14, 16] if "block" in axis.get_xlabel().lower()
                        else axis.get_xticks())
    fig.savefig(out_dir / "prediction_gain.pdf", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / "prediction_gain.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
