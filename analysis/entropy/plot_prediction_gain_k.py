"""Plot the complete target-depth by visible-window-size H/NLL sweep."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq


EARLY = "#EE8866"
RECENT = "#44BB99"


def bootstrap_curve(frame, metric, seed, draws=20_000):
    rng = np.random.default_rng(seed)
    rows = []
    for k, group in frame.groupby("k", sort=True):
        values = group[metric].to_numpy(float)
        samples = values[rng.integers(0, len(values), size=(draws, len(values)))].mean(1)
        low, high = np.quantile(samples, [0.025, 0.975])
        rows.append((int(k), values.mean(), low, high))
    return np.asarray(rows)


def style_curve(axis):
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.grid(True, linestyle="--", alpha=0.2)
    axis.set_axisbelow(True)
    axis.axhline(0, color="#555555", linewidth=1.3, linestyle=":")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--bootstrap-seed", type=int, default=20260923)
    parser.add_argument("--max-target-block", type=int, default=16,
                        help="Inclusive target-block cutoff used in all plots")
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data = pq.read_table(args.input).to_pandas()
    data = data[data["target_block"] <= args.max_target_block].copy()
    if data.empty:
        raise ValueError("no rows remain after applying --max-target-block")

    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 16, "axes.labelsize": 17, "axes.titlesize": 18,
        "legend.fontsize": 13,
    })

    # Complete triangular matrices. Early/recent panels in each row share a
    # color normalization so color has the same meaning across conditions.
    metrics = [
        ("delta_entropy_nats_per_token", "Entropy penalty", 0.18),
        ("delta_nll_nats_per_token", "NLL penalty", 0.22),
    ]
    conditions = [("early_prefix", "Early prefix"),
                  ("recent_window", "Recent window")]
    targets = np.arange(int(data.target_block.min()), int(data.target_block.max()) + 1)
    ks = np.arange(1, int(data.k.max()) + 1)
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 10), constrained_layout=True,
                             sharex=True, sharey=True)
    for row, (metric, metric_label, vmax) in enumerate(metrics):
        images = []
        for column, (condition, condition_label) in enumerate(conditions):
            axis = axes[row, column]
            grouped = data[data.condition == condition].groupby(
                ["target_block", "k"])[metric].mean()
            matrix = np.full((len(targets), len(ks)), np.nan)
            for ti, target in enumerate(targets):
                for ki, k in enumerate(ks):
                    if (target, k) in grouped.index:
                        matrix[ti, ki] = grouped.loc[(target, k)]
            image = axis.imshow(
                matrix, origin="lower", aspect="auto", interpolation="none",
                extent=(ks[0] - 0.5, ks[-1] + 0.5,
                        targets[0] - 0.5, targets[-1] + 0.5),
                cmap="YlOrRd", vmin=0, vmax=vmax,
            )
            images.append(image)
            panel = chr(ord("a") + row * 2 + column)
            axis.set_title(f"({panel}) {condition_label}: {metric_label}")
            axis.set_xticks([1, 4, 7, 10, 13, 16])
            axis.set_yticks([2, 6, 10, 14, 16])
            axis.set_xlabel("Visible blocks $k$")
            if column == 0:
                axis.set_ylabel("Target block $t$")
            axis.spines["top"].set_visible(False)
            axis.spines["right"].set_visible(False)
        colorbar = fig.colorbar(images[-1], ax=axes[row, :], shrink=0.86, pad=0.02)
        colorbar.set_label("Penalty (nats / token)")
    fig.savefig(out_dir / "prediction_gain_k_heatmaps.pdf", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / "prediction_gain_k_heatmaps.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Representative target-depth slices with source-bootstrap uncertainty.
    selected_targets = [5, 8, 10]
    fig, axes = plt.subplots(2, 3, figsize=(16, 8.7), constrained_layout=True,
                             sharey="row")
    for row, (metric, metric_label, _) in enumerate(metrics):
        for column, target in enumerate(selected_targets):
            axis = axes[row, column]
            target_data = data[data.target_block == target]
            for condition, label, color, marker in (
                    ("early_prefix", "Early prefix", EARLY, "o"),
                    ("recent_window", "Recent window", RECENT, "d")):
                values = bootstrap_curve(
                    target_data[target_data.condition == condition], metric,
                    args.bootstrap_seed + row * 100 + column * 10
                    + (0 if condition == "early_prefix" else 1))
                if values.size == 0:
                    continue
                axis.plot(values[:, 0], values[:, 1], label=label, color=color,
                          marker=marker, linewidth=3.2, markersize=7)
                axis.fill_between(values[:, 0], values[:, 2], values[:, 3],
                                  color=color, alpha=0.18)
            panel = chr(ord("a") + row * 3 + column)
            axis.set_title(f"({panel}) Target block $t={target}$")
            axis.set_xlabel("Visible blocks $k$")
            axis.set_xticks(range(1, target))
            if column == 0:
                axis.set_ylabel(f"{metric_label} (nats / token)")
            style_curve(axis)
    axes[0, 0].legend(frameon=False)
    fig.savefig(out_dir / "prediction_gain_k_curves.pdf", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / "prediction_gain_k_curves.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
