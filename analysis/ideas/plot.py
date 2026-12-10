#!/usr/bin/env python3
"""Three-panel idea figure from ``analyze.py``'s ``analysis.json``.

(a) quality of ideas pursued, by round; (b) leaving an idea within three rounds, by the round it is
pursued; (c) what replaces a left bad idea (the successor named by the stage-4 judge).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

COLORS = {"GOOD": "#2a6fdb", "UNCLEAR": "#8a8f98", "BAD": "#d9480f"}
NAMES = {"GOOD": "Good", "UNCLEAR": "Unclear", "BAD": "Bad"}
BINS = ["1-3", "4-6", "7-9"]
BIN_LABELS = ["1–3", "4–6", "7–9"]


def plot(d: dict, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.axisbelow": True,
    })
    fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.1), constrained_layout=True)

    a = ax[0]
    rounds = sorted(d["panel_a"], key=int)
    x = [int(t) for t in rounds]
    for Q in ("GOOD", "UNCLEAR", "BAD"):
        m, lo, hi = ([100 * d["panel_a"][t][Q][i] for t in rounds] for i in range(3))
        a.fill_between(x, lo, hi, color=COLORS[Q], alpha=0.15, lw=0)
        a.plot(x, m, color=COLORS[Q], lw=2, marker="o", ms=3.5, label=NAMES[Q])
    a.set(xlabel="Round", ylabel="% of pursuing directions", title="(a) Quality of ideas pursued",
          ylim=(0, 85), xticks=x)
    a.legend(frameon=False, loc="upper right", ncol=3, fontsize=8)

    a = ax[1]
    offset = {"GOOD": 0.12, "UNCLEAR": 0, "BAD": -0.12}
    for Q in ("BAD", "UNCLEAR", "GOOD"):
        cells = [d["panel_b"][b][Q] for b in BINS]
        m = [100 * c[0] for c in cells]
        err = [[m[i] - 100 * c[1] for i, c in enumerate(cells)], [100 * c[2] - m[i] for i, c in enumerate(cells)]]
        a.errorbar([i + offset[Q] for i in range(3)], m, yerr=err, color=COLORS[Q], lw=2, marker="o", ms=4.5,
                   capsize=2.5, elinewidth=1.2, label=NAMES[Q])
    a.set(xticks=range(3), xticklabels=BIN_LABELS, xlabel="Round idea is pursued",
          ylabel="% left within 3 rounds", title="(b) Leaving an idea", ylim=(0, 100))
    a.legend(frameon=False, loc="upper right", fontsize=8)

    a = ax[2]
    c3 = d["panel_c"]["BAD"]
    xs = range(3)
    bars = {k: [100 * c3[b][k][0] if c3[b]["n"] else 0 for b in BINS] for k in ("new", "old", "none")}
    a.bar(xs, bars["new"], width=0.55, color="#2a6fdb", label="New idea", edgecolor="white", lw=1.5)
    a.bar(xs, bars["old"], width=0.55, bottom=bars["new"], color="#8a8f98", label="Idea already pursued",
          edgecolor="white", lw=1.5)
    a.bar(xs, bars["none"], width=0.55, bottom=[p + o for p, o in zip(bars["new"], bars["old"])],
          color="#dfe2e6", label="No replacement", edgecolor="white", lw=1.5)
    have = [i for i, b in enumerate(BINS) if c3[b]["n"]]
    a.errorbar([i - 0.19 for i in have], [bars["new"][i] for i in have],
               yerr=[[bars["new"][i] - 100 * c3[BINS[i]]["new"][1] for i in have],
                     [100 * c3[BINS[i]]["new"][2] - bars["new"][i] for i in have]],
               fmt="none", ecolor="#1a1a1a", capsize=2.5, elinewidth=1)
    for i in have:
        a.text(i + 0.08, bars["new"][i] / 2, f"{bars['new'][i]:.0f}%", ha="center", va="center",
               color="white", fontsize=8.5, fontweight="bold")
        if bars["old"][i] >= 8:  # smaller segments are too thin for a label
            a.text(i + 0.08, bars["new"][i] + bars["old"][i] / 2, f"{bars['old'][i]:.0f}%", ha="center",
                   va="center", color="white", fontsize=8.5, fontweight="bold")
    a.set(xticks=list(xs), xticklabels=[f"{lab}\n(n={c3[b]['n']})" for lab, b in zip(BIN_LABELS, BINS)],
          xlabel="Round bad idea is pursued", ylabel="% of bad ideas left",
          title="(c) What replaces a left bad idea", ylim=(0, 128), yticks=[0, 20, 40, 60, 80, 100])
    a.grid(axis="x", visible=False)
    a.legend(frameon=False, loc="upper center", ncol=3, fontsize=7.2, handlelength=1.0, columnspacing=0.6,
             handletextpad=0.4)

    out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=200)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--analysis", type=Path, required=True, help="analysis.json from analyze.py")
    p.add_argument("--out", type=Path, required=True, help="output path without extension")
    a = p.parse_args()
    plot(json.loads(a.analysis.read_text()), a.out)
    print(a.out.with_suffix(".png"))


if __name__ == "__main__":
    main()
