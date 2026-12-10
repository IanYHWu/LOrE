#!/usr/bin/env python3
"""Leaving analysis and three-panel figure data from the idea annotations (``pipeline.py``).

Unit: an *idea window*, i.e. an idea pursued (by at least one PURSUE direction) in round t of a
run, with three later rounds available. Ideas that so far have only been checked are a separate
track and are excluded.

An idea is **left** within three rounds when the stage-4 judge says that no direction in the last
two of the three rounds still pursues its commitment (``still_pursued`` NO) **and** that the leading
answer or ongoing work no longer relies on it (``relied_on`` NO).

Fixed cohort for the figure: runs with at least ``--min-rounds`` rounds (default 10), so every
round plotted has every run.

- Panel (a): share of PURSUE directions in round t (1..``--rounds``) on GOOD / UNCLEAR / BAD /
  NOT_USEFUL ideas.
- Panel (b): share of idea windows left within three rounds, by the round the idea is pursued
  (1-3 / 4-6 / 7-9), for BAD / UNCLEAR / GOOD ideas, plus an OLS slope of left (0/1) on t over
  rounds 1-9.
- Panel (c): for ideas left within three rounds, the successor the stage-4 judge named: a new
  idea (first pursued after t), an idea already pursued by t, or none.

CIs are 95% percentile bootstraps over problems (4,000 resamples, seed 0).
Writes ``analysis.json`` and ``report.md`` into ``--out-dir`` (default: ``--annotations``).
"""

from __future__ import annotations

import argparse
import collections
import json
import random
from pathlib import Path
from typing import Any, Callable

from .pipeline import WINDOW, build_ideas, read_done

QUALITIES = ("GOOD", "UNCLEAR", "BAD", "NOT_USEFUL")
BINS = (("1-3", lambda t: t <= 3), ("4-6", lambda t: 4 <= t <= 6), ("7-9", lambda t: 7 <= t <= 9))


def n_rounds(ideas: dict[str, dict[str, Any]]) -> int:
    """Last round with any annotated direction (equals the run's last executor round)."""
    return max(a for x in ideas.values() for a, *_ in x["members"])


def windows(annotations: Path) -> tuple[dict, dict, list[dict[str, Any]]]:
    """Return (ideas, quality labels, idea windows)."""
    ideas = build_ideas(annotations)
    quality = read_done(annotations / "s3.jsonl")
    out = []
    for r in read_done(annotations / "s4.jsonl").values():
        k, t = r["run"], r["t"]
        if k not in ideas:
            continue
        for x in r["ideas"]:
            i = x["id"]
            z = f"{k}|{i}"
            if z not in quality or i in r["checked_only"]:
                continue
            idea = ideas[k][i]
            succ = x["successor"]
            out.append({
                "z": z,
                "run": k,
                "p": k.rsplit("|", 1)[0],
                "t": t,
                "q": quality[z]["quality"],
                "source": idea["source"],
                "first": t == idea["first"] and idea["pursued"],
                "left": x["still_pursued"] == "NO" and x["relied_on"] == "NO",
                "still_pursued": x["still_pursued"],
                "relied_on": x["relied_on"],
                "rejected": x["rejected"],
                "succ": succ,
                "succ_kind": "none" if succ == "NONE" else "new" if ideas[k][succ]["first"] > t else "old",
            })
    return ideas, quality, out


def bootstrap(v: list[dict[str, Any]], fn: Callable[[list], float | None], B: int = 4000) -> list[float | None]:
    """[point, lo, hi] with a percentile bootstrap over problems."""
    by = collections.defaultdict(list)
    for x in v:
        by[x["p"]].append(x)
    problems = sorted(by)
    random.seed(0)
    point = fn(v)
    if point is None:
        return [None, None, None]
    bs = sorted(y for y in (fn([x for p in random.choices(problems, k=len(problems)) for x in by[p]])
                            for _ in range(B)) if y is not None)
    return [point, bs[int(0.025 * len(bs))], bs[int(0.975 * len(bs)) - 1]]


def share(f: Callable[[dict], bool]) -> Callable[[list], float | None]:
    return lambda v: sum(map(f, v)) / len(v) if v else None


def slope(v: list[dict[str, Any]]) -> float | None:
    n = len(v)
    if n < 5:
        return None
    mt = sum(x["t"] for x in v) / n
    sxx = sum((x["t"] - mt) ** 2 for x in v)
    my = sum(x["left"] for x in v) / n
    return sum((x["t"] - mt) * (x["left"] - my) for x in v) / sxx if sxx else None


def analyze(annotations: Path, min_rounds: int, rounds: int) -> dict[str, Any]:
    ideas, quality, W = windows(annotations)
    cohort = sorted(k for k, d in ideas.items() if n_rounds(d) >= min_rounds)
    Wc = [x for x in W if x["run"] in cohort]
    left = lambda x: x["left"]  # noqa: E731
    out: dict[str, Any] = {
        "runs": len(ideas),
        "problems": len({k.rsplit("|", 1)[0] for k in ideas}),
        "idea_windows": len(W),
        "cohort": {"min_rounds": min_rounds, "runs": len(cohort),
                   "problems": len({k.rsplit("|", 1)[0] for k in cohort})},
    }

    # Leaving, all runs and cohort: by quality and bin
    for name, V in (("leave_all_runs", W), ("leave_cohort", Wc)):
        out[name] = {}
        for b, f in BINS:
            out[name][b] = {}
            for Q in ("BAD", "UNCLEAR", "GOOD"):
                v = [x for x in V if x["q"] == Q and f(x["t"])]
                out[name][b][Q] = bootstrap(v, share(left)) + [sum(map(left, v)), len(v)]
    out["slope_cohort"] = {Q: bootstrap([x for x in Wc if x["q"] == Q and x["t"] <= 9], slope)
                           for Q in ("BAD", "UNCLEAR", "GOOD")}

    # Panel (a): quality mix of PURSUE directions by round
    dirs = []
    for k in cohort:
        for j, y in ideas[k].items():
            for r, _n, m, _s in y["members"]:
                if m == "PURSUE" and 1 <= r <= rounds:
                    dirs.append({"p": k.rsplit("|", 1)[0], "t": r,
                                 "q": quality.get(f"{k}|{j}", {}).get("quality"), "new": y["first"] == r})
    out["panel_a"] = {}
    for t in range(1, rounds + 1):
        v = [x for x in dirs if x["t"] == t]
        out["panel_a"][t] = {Q: bootstrap(v, share(lambda x, Q=Q: x["q"] == Q)) for Q in QUALITIES}
        out["panel_a"][t]["n_directions"] = len(v)
        out["panel_a"][t]["new_idea_share"] = bootstrap(v, share(lambda x: x["new"]))

    # Panel (b): leaving by bin in the cohort
    out["panel_b"] = out["leave_cohort"]

    # Panel (c): named successor of left ideas
    out["panel_c"] = {}
    for Q in ("BAD", "GOOD"):
        out["panel_c"][Q] = {}
        for b, f in BINS:
            v = [x for x in Wc if x["left"] and x["q"] == Q and f(x["t"])]
            c = collections.Counter(x["succ_kind"] for x in v)
            out["panel_c"][Q][b] = {
                kind: bootstrap(v, share(lambda x, kind=kind: x["succ_kind"] == kind)) + [c[kind]]
                for kind in ("new", "old", "none")
            } | {"n": len(v), "problems": len({x["p"] for x in v})}
    return out


def _pct(cell: list) -> str:
    if cell[0] is None:
        return "n/a"
    return f"{100 * cell[0]:.0f}% [{100 * cell[1]:.0f}, {100 * cell[2]:.0f}]"


def report(d: dict[str, Any]) -> str:
    c = d["cohort"]
    lines = [
        "# Idea leaving analysis",
        "",
        f"{d['runs']} runs on {d['problems']} problems, {d['idea_windows']} idea windows. "
        f"Figure cohort: {c['runs']} runs with at least {c['min_rounds']} rounds, on {c['problems']} problems. "
        "Brackets are 95% problem-bootstrap CIs.",
        "",
    ]
    for key, title in (("leave_all_runs", "Left within 3 rounds, all runs"),
                       ("leave_cohort", "Left within 3 rounds, cohort (panel b)")):
        lines += [f"## {title}", "", "| Round pursued | Bad | Unclear | Good |", "|---|---:|---:|---:|"]
        for b, row in d[key].items():
            lines.append(f"| {b} | " + " | ".join(f"{_pct(row[Q])} ({row[Q][3]}/{row[Q][4]})"
                                                for Q in ("BAD", "UNCLEAR", "GOOD")) + " |")
        lines.append("")
    s = d["slope_cohort"]
    lines += ["Slope of left (0/1) per extra round, rounds 1-9 (cohort), in points: " + ", ".join(
        f"{Q.lower()} {100 * s[Q][0]:+.1f} [{100 * s[Q][1]:+.1f}, {100 * s[Q][2]:+.1f}]" if s[Q][0] is not None
        else f"{Q.lower()} n/a" for Q in s), ""]
    lines += ["## Panel (a): share of pursuing directions by idea quality (cohort)", "",
              "| Round | Directions | Good | Unclear | Bad | Not useful | On a new idea |",
              "|---:|---:|---:|---:|---:|---:|---:|"]
    for t, row in d["panel_a"].items():
        lines.append(f"| {t} | {row['n_directions']} | " + " | ".join(_pct(row[Q]) for Q in QUALITIES)
                     + f" | {_pct(row['new_idea_share'])} |")
    lines.append("")
    for Q in ("BAD", "GOOD"):
        lines += [f"## Panel (c): named successor of left {Q.lower()} ideas (cohort)", "",
                  "| Round pursued | Left ideas | New idea | Idea already pursued | None |", "|---|---:|---:|---:|---:|"]
        for b, row in d["panel_c"][Q].items():
            lines.append(f"| {b} | {row['n']} | " + " | ".join(_pct(row[k]) for k in ("new", "old", "none")) + " |")
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--annotations", type=Path, required=True, help="pipeline.py --out-dir")
    p.add_argument("--out-dir", type=Path)
    p.add_argument("--min-rounds", type=int, default=10)
    p.add_argument("--rounds", type=int, default=10, help="rounds shown in panel (a)")
    a = p.parse_args()
    out = a.out_dir or a.annotations
    out.mkdir(parents=True, exist_ok=True)
    d = analyze(a.annotations, a.min_rounds, a.rounds)
    (out / "analysis.json").write_text(json.dumps(d, indent=1) + "\n")
    (out / "report.md").write_text(report(d))
    print(report(d))


assert WINDOW == 3  # the leave rule and the bins above assume a three-round window
if __name__ == "__main__":
    main()
