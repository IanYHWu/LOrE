"""Summarize complete per-token CoT replays for position-based analysis.

Run on a scheduled CPU node. Perplexity of a bin is exp(mean token NLL),
not the arithmetic mean of exp(token NLL). Relative curves first average
within each trajectory, then average trajectories equally.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


def bin_trace(position: np.ndarray, entropy: np.ndarray, nll: np.ndarray,
              repeat8: np.ndarray, edges: np.ndarray) -> list[dict]:
    bin_id = np.searchsorted(edges, position, side="right") - 1
    result = []
    for index in range(len(edges) - 1):
        selected = bin_id == index
        if not selected.any():
            continue
        mean_nll = float(nll[selected].mean())
        result.append({
            "bin": index,
            "left": float(edges[index]),
            "right": float(edges[index + 1]),
            "token_count": int(selected.sum()),
            "entropy_nats": float(entropy[selected].mean()),
            "surprisal_nats": mean_nll,
            "perplexity": math.exp(mean_nll),
            "repeat8_fraction": float(repeat8[selected].mean()),
        })
    return result


def aggregate_traces(traces: list[dict], key: str) -> list[dict]:
    all_bins: dict[int, list[dict]] = {}
    for trace in traces:
        for point in trace[key]:
            all_bins.setdefault(point["bin"], []).append(point)
    result = []
    for index, group in sorted(all_bins.items()):
        h = np.asarray([p["entropy_nats"] for p in group])
        nll = np.asarray([p["surprisal_nats"] for p in group])
        repeat8 = np.asarray([p["repeat8_fraction"] for p in group])
        result.append({
            "bin": index, "left": group[0]["left"], "right": group[0]["right"],
            "trace_count": len(group),
            "token_count": sum(p["token_count"] for p in group),
            "entropy_nats": float(h.mean()),
            "entropy_trace_sd": float(h.std(ddof=1)) if len(h) > 1 else None,
            "surprisal_nats": float(nll.mean()),
            "perplexity": math.exp(float(nll.mean())),
            "repeat8_fraction": float(repeat8.mean()),
        })
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scores-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--absolute-bin-width", type=int, default=1024)
    ap.add_argument("--relative-bins", type=int, default=20)
    ap.add_argument("--final-answers", help="Optional lightweight Parquet for rubric-score join")
    ap.add_argument("--include-incomplete", action="store_true")
    args = ap.parse_args()
    if args.absolute_bin_width <= 0 or args.relative_bins <= 0:
        ap.error("bin sizes must be positive")

    score_by_id = {}
    if args.final_answers:
        answer_rows = pq.read_table(args.final_answers,
                                    columns=["id", "judgement"]).to_pylist()
        for row in answer_rows:
            judgement = row["judgement"]
            if judgement is None or judgement["score"] is None:
                continue
            denom = judgement["max_score"] or judgement["rubric_max"]
            if denom:
                score_by_id[row["id"]] = float(judgement["score"]) / float(denom)

    paths = sorted(Path(args.scores_dir).glob("*.parquet"))
    if not paths:
        raise ValueError(f"no scored Parquet files in {args.scores_dir}")
    traces = []
    skipped = []
    for path in paths:
        table = pq.read_table(path)
        meta = json.loads(table.schema.metadata[b"cot_metrics"])
        if not meta["has_close_think"] and not args.include_incomplete:
            skipped.append({"id": meta["id"], "reason": "no closing </think>"})
            continue
        n = int(meta["think_tokens_retokenized"])
        complete = int(meta["scored_tokens"]) >= n
        if not complete and not args.include_incomplete:
            skipped.append({"id": meta["id"], "reason": "incomplete replay"})
            continue
        d = table.select(["phase", "token_index", "token_id", "entropy_nats",
                          "surprisal_nats"]).to_pydict()
        mask = np.asarray([p == "thinking" for p in d["phase"]])
        if not mask.any():
            skipped.append({"id": meta["id"], "reason": "no scored thinking tokens"})
            continue
        pos = np.asarray(d["token_index"], dtype=np.int64)[mask]
        h = np.asarray(d["entropy_nats"], dtype=np.float64)[mask]
        nll = np.asarray(d["surprisal_nats"], dtype=np.float64)[mask]
        ids = np.asarray(d["token_id"], dtype=np.int32)[mask]
        repeat8 = np.zeros(len(ids), dtype=np.float64)
        seen_grams: set[tuple[int, ...]] = set()
        for i in range(7, len(ids)):
            gram = tuple(int(value) for value in ids[i - 7:i + 1])
            repeat8[i] = gram in seen_grams
            seen_grams.add(gram)
        if not (np.isfinite(h).all() and np.isfinite(nll).all()):
            raise ValueError(f"nonfinite score in {path}")
        relative_pos = (pos + 0.5) / n
        abs_edges = np.arange(0, n + args.absolute_bin_width,
                              args.absolute_bin_width, dtype=np.float64)
        rel_edges = np.linspace(0, 1, args.relative_bins + 1)
        tenth = np.floor(relative_pos * 10).clip(0, 9).astype(int)
        deciles = [
            {"decile": i, "entropy_nats": float(h[tenth == i].mean()),
             "surprisal_nats": float(nll[tenth == i].mean()),
            "perplexity": math.exp(float(nll[tenth == i].mean())),
             "repeat8_fraction": float(repeat8[tenth == i].mean())}
            for i in range(10) if (tenth == i).any()
        ]
        absolute_bins = bin_trace(pos, h, nll, repeat8, abs_edges)
        relative_bins = bin_trace(relative_pos, h, nll, repeat8, rel_edges)
        centers = np.asarray([(point["left"] + point["right"]) / 2
                              for point in relative_bins])
        entropy_slope = float(np.polyfit(
            centers, [point["entropy_nats"] for point in relative_bins], 1)[0])
        surprisal_slope = float(np.polyfit(
            centers, [point["surprisal_nats"] for point in relative_bins], 1)[0])
        score_fraction = score_by_id.get(meta["id"])
        traces.append({
            "id": meta["id"], "dataset": table["dataset"][0].as_py(),
            "run_id": table["run_id"][0].as_py(),
            "rubric_score_fraction": score_fraction,
            "think_tokens": n, "has_close_think": meta["has_close_think"],
            "mean_entropy_nats": float(h.mean()),
            "mean_surprisal_nats": float(nll.mean()),
            "perplexity": math.exp(float(nll.mean())),
            "repeat8_fraction": float(repeat8.mean()),
            "first_decile_entropy_nats": deciles[0]["entropy_nats"],
            "last_decile_entropy_nats": deciles[-1]["entropy_nats"],
            "first_decile_repeat8_fraction": deciles[0]["repeat8_fraction"],
            "last_decile_repeat8_fraction": deciles[-1]["repeat8_fraction"],
            "first_decile_perplexity": deciles[0]["perplexity"],
            "last_decile_perplexity": deciles[-1]["perplexity"],
            "entropy_relative_linear_slope": entropy_slope,
            "surprisal_relative_linear_slope": surprisal_slope,
            "absolute_bins": absolute_bins,
            "relative_bins": relative_bins,
            "deciles": deciles,
        })

    if not traces:
        raise ValueError("no eligible replay found")
    delta_h = np.asarray([t["last_decile_entropy_nats"] -
                          t["first_decile_entropy_nats"] for t in traces])
    delta_ppl = np.asarray([t["last_decile_perplexity"] -
                            t["first_decile_perplexity"] for t in traces])
    summary = {
        "metric_definitions": {
            "entropy_nats": "raw full-vocabulary predictive entropy, temperature 1",
            "surprisal_nats": "negative log probability of observed token",
            "perplexity": "exp(mean surprisal), the geometric mean of token inverse probability",
            "relative_aggregation": "equal weight per trajectory in each bin",
            "absolute_aggregation": "equal weight per trajectory present in each bin; later bins are length-selected",
            "repeat8_fraction": "fraction of 8-token shingles already seen earlier in the same thinking trace",
        },
        "trace_count": len(traces), "skipped": skipped,
        "absolute_bin_width_tokens": args.absolute_bin_width,
        "relative_bin_count": args.relative_bins,
        "mean_last_minus_first_decile_entropy_nats": float(delta_h.mean()),
        "mean_last_minus_first_decile_perplexity": float(delta_ppl.mean()),
        "fraction_with_entropy_decline": float((delta_h < 0).mean()),
        "fraction_with_negative_entropy_linear_slope": float(np.mean([
            t["entropy_relative_linear_slope"] < 0 for t in traces])),
        "absolute_bins": aggregate_traces(traces, "absolute_bins"),
        "relative_bins": aggregate_traces(traces, "relative_bins"),
        "score_groups": {
            group: {
                "trace_count": len(subset),
                "mean_last_minus_first_decile_entropy_nats": float(np.mean([
                    t["last_decile_entropy_nats"] - t["first_decile_entropy_nats"]
                    for t in subset])),
                "mean_last_minus_first_decile_repeat8_fraction": float(np.mean([
                    t["last_decile_repeat8_fraction"] - t["first_decile_repeat8_fraction"]
                    for t in subset])),
                "relative_bins": aggregate_traces(subset, "relative_bins"),
            }
            for group, subset in (
                ("zero", [t for t in traces if t["rubric_score_fraction"] == 0]),
                ("nonzero", [t for t in traces if t["rubric_score_fraction"] is not None
                             and t["rubric_score_fraction"] > 0]),
            ) if subset
        },
        "traces": traces,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"wrote {out}: {len(traces)} traces, {len(skipped)} skipped; "
          f"last-first entropy={delta_h.mean():.4f} nats; "
          f"decline fraction={(delta_h < 0).mean():.3f}", flush=True)


if __name__ == "__main__":
    main()
