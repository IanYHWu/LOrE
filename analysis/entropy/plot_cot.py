"""Plot entropy and perplexity against absolute and relative CoT position.

Consumes the small JSON from summarize_cot.py; matplotlib is needed, but no
model, GPU, or Parquet reader is required. Run on a scheduled CPU node.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def coordinates(points: list[dict], metric: str, relative: bool):
    scale = 100 if relative else 1 / 1000
    return ([(p["left"] + p["right"]) / 2 * scale for p in points],
            [p[metric] for p in points])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--summary", required=True)
    ap.add_argument("--out", required=True, help="PNG output path")
    ap.add_argument("--title", default=None, help="Optional figure title.")
    args = ap.parse_args()
    report = json.loads(Path(args.summary).read_text())
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), constrained_layout=True)
    for row, (metric, ylabel) in enumerate([
        ("entropy_nats", "Predictive entropy (nats)"),
        ("perplexity", "Realized-token perplexity"),
    ]):
        for col, (key, relative, xlabel) in enumerate([
            ("absolute_bins", False, "CoT position (thousand tokens)"),
            ("relative_bins", True, "CoT progress (%)"),
        ]):
            ax = axes[row, col]
            for trace in report["traces"]:
                x, y = coordinates(trace[key], metric, relative)
                ax.plot(x, y, color="0.62", alpha=0.45, linewidth=0.8)
            x, y = coordinates(report[key], metric, relative)
            ax.plot(x, y, color="#235f9c", linewidth=2.2,
                    label=(f"mean of {report['trace_count']} traces" if relative
                           else "mean of available traces"))
            ax.set(xlabel=xlabel, ylabel=ylabel)
            ax.grid(alpha=0.2)
            if relative:
                ax.set_xlim(0, 100)
            ax.legend(frameon=False, loc="best")
            if not relative and report["trace_count"] > 1:
                ax2 = ax.twinx()
                ax2.plot(x, [p["trace_count"] for p in report[key]],
                         color="#ba6b36", alpha=0.6, linewidth=1,
                         linestyle="--")
                ax2.set_ylabel("Contributing traces", color="#ba6b36")
                ax2.tick_params(axis="y", colors="#ba6b36")
    title = args.title or f"{report.get('model') or 'CoT'} · within-CoT uncertainty"
    fig.suptitle(title)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180)
    fig.savefig(out.with_suffix(".pdf"))
    print(f"wrote {out} and {out.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()
