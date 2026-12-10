#!/usr/bin/env python3
"""Rubric-based proof judge for TCSBench (and IMO-ProofBench calibration).

For each trajectory record in the input JSONL, judges every entry of ``finals``
(and ``natural_end_final`` if present). If the candidate's ``final_raw`` is
missing ``</think>``, the judge is not called and the entry is auto-scored 0.

Usage::

    OPENAI_API_KEY=sk-... python -m inference.judges.judge_tcsbench \\
        --traj-jsonl outputs/lore_tcsbench.jsonl \\
        --out        outputs/lore_tcsbench.judged.jsonl \\
        --bench      tcsbench \\
        --model      gpt-5.6-luna \\
        --reasoning-effort high \\
        --concurrency 16
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
import time
from pathlib import Path

from inference.lore.parsers import split_fa_attribution


_SCORE_RE = re.compile(r"<score>\s*(\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)\s*</score>", re.IGNORECASE)
# Used only when the tag is absent: "score 2/7", "\boxed{\text{score }2/7}",
# "Score: 2 / 7". Deliberately anchored on the word so a stray fraction in the
# body of the critique cannot match.
_SCORE_RE_LOOSE = re.compile(
    r"score[^0-9]{0,12}?(\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)", re.IGNORECASE)


# ---------------------------------------------------------------------------
# Bench specs
# ---------------------------------------------------------------------------
BENCH_RUBRIC_SPECS: dict[str, dict] = {
    "tcsbench": {
        "repo": os.environ.get("TCSBENCH_HF_REPO", "HerrHruby/TCSBench-2026"),
        "config": None,
        "split": "test",
        "rubric_field": "rubric",
        "problem_field": "problem",
        "answer_field": "answer",
    },
    "imo_proofbench": {
        "repo": os.environ.get("IMO_PROOFBENCH_HF_REPO", "IMO_PROOFBENCH_HF_REPO_PLACEHOLDER"),
        "config": None,
        "split": "train",
        "rubric_field": "Grading_guidelines",
        "problem_field": "Problem",
        "answer_field": "Solution",
    },
}


_PROMPT_DIR = Path(__file__).parent / "prompts"

JUDGE_PROMPT_TEMPLATE = (_PROMPT_DIR / "tcsbench_rubric_prompt.txt").read_text()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def post_think_text(raw: str | None) -> str | None:
    """Return the public proof, or None when ``</think>`` is missing."""
    if not raw:
        return None
    if "</think>" not in raw:
        return None
    return split_fa_attribution(raw.rsplit("</think>", 1)[1])[1]


def parse_score(judge_reply: str) -> tuple[float | None, float | None]:
    """Score as (n, d) from the judge's reply.

    Takes the LAST match, not the first: the templates ask for the verdict at
    the end, and a reply that quotes a per-criterion tally before it would
    otherwise be read off the wrong number. Falls back to a loose pattern
    because the judge intermittently renders the verdict as LaTeX
    (``\\boxed{\\text{score }2/7}``) instead of the requested tag, and those
    replies are complete judgements -- dropping them as unparsed silently
    deletes real scores from the set.
    """
    text = judge_reply or ""
    matches = list(_SCORE_RE.finditer(text)) or list(_SCORE_RE_LOOSE.finditer(text))
    if not matches:
        return None, None
    m = matches[-1]
    n, d = float(m.group(1)), float(m.group(2))
    if n.is_integer() and d.is_integer():
        return int(n), int(d)
    return n, d


def parse_rubric_max(rubric: str | None) -> float | None:
    """The point total the rubric itself declares.

    The judge occasionally returns a denominator of its own invention (an 8 for
    a rubric that totals 7). Normalising by the judge's denominator silently
    rescales those rows; normalising by the rubric's keeps the scale fixed and
    lets the mismatch be seen and excluded.
    """
    if not rubric:
        return None
    m = re.search(r"total\s*:?\s*(\d+(?:\.\d+)?)\s*(?:points|pts)", rubric, re.IGNORECASE)
    return float(m.group(1)) if m else None


def parse_explanation(judge_reply: str | None) -> str | None:
    """The judge's visible reasoning: the reply with the ``<score>N/M</score>``
    tag stripped out."""
    if not judge_reply:
        return None
    expl = _SCORE_RE.sub("", judge_reply).strip()
    return expl or None


def _extract_rubric_and_ref(rec: dict, spec: dict) -> tuple[str, str | None]:
    """Pull (rubric_text, reference_text) for a dataset record per spec."""
    rfield = spec["rubric_field"]
    afield = spec.get("answer_field")
    rubric = rec.get(rfield) or ""
    reference = None
    if afield:
        reference = rec.get(afield)
    if reference is None:
        reference = rec.get("reference_answer") or rec.get("answer") or rec.get("Solution")

    if not isinstance(rubric, str):
        rubric = json.dumps(rubric, ensure_ascii=False)
    if reference is not None and not isinstance(reference, str):
        reference = str(reference)
    return rubric, reference


def load_bench_lookup(bench: str) -> dict[str, dict]:
    """Return ``{str(problem_id): dataset_row}`` from HuggingFace."""
    spec = BENCH_RUBRIC_SPECS[bench]
    from datasets import load_dataset

    kwargs = {"split": spec["split"]}
    if spec.get("config"):
        ds = load_dataset(spec["repo"], spec["config"], **kwargs)
    else:
        ds = load_dataset(spec["repo"], **kwargs)

    lookup: dict[str, dict] = {}
    for i, rec in enumerate(ds):
        pid = (rec.get("id") or rec.get("problem_id") or rec.get("uuid")
               or rec.get("Problem_ID") or rec.get("Problem ID") or f"{spec['split']}:{i}")
        lookup[str(pid)] = dict(rec)
    return lookup


def load_local_lookup(paths: list[str]) -> dict[str, dict]:
    """Return ``{str(problem_id): row}`` from problem jsonl(s) that carry the
    rubric and reference inline, so judging needs no Hub access and joins by
    the same ids the rollout records were written with."""
    lookup: dict[str, dict] = {}
    for path in paths:
        with open(path) as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                pid = rec.get("problem_id") if rec.get("problem_id") is not None else rec.get("id")
                if pid is None:
                    raise SystemExit(f"{path}: row without problem_id")
                lookup[str(pid)] = rec
    return lookup


# ---------------------------------------------------------------------------
# OpenAI client (async)
# ---------------------------------------------------------------------------

def _is_gemini(model: str) -> bool:
    return model.lower().startswith("gemini")


async def call_judge(client, model: str, prompt: str, reasoning_effort: str,
                     max_retries: int = 8) -> tuple[str, str | None]:
    """Single judge call. Returns (raw_reply, error_or_None).

    Routes by model name: an OpenAI model goes through the chat.completions API
    with ``reasoning_effort``; a ``gemini-*`` model goes through the google-genai
    async client with ``ThinkingConfig(thinking_level=reasoning_effort)``. Both
    receive the SAME rubric prompt, so swapping ``--model`` isolates the judge
    model with the grading prompt held fixed.

    Backoff is long and jittered because this runs at high concurrency: a
    throttled fleet that all retries on the same schedule re-collides, and four
    attempts topping out at 8s gives up while the rate limit is still in force.
    A rate-limit error is a wait, not a failure, so it does not count against the
    attempt budget the way a malformed request does. Gemini is slower to clear a
    quota, so it keeps the longer base backoff.
    """
    import random as _random

    last_err = None
    gemini = _is_gemini(model)
    attempt = 0
    rate_limit_waits = 0
    while attempt < max_retries:
        try:
            if gemini:
                from google.genai import types
                cfg = types.GenerateContentConfig(
                    thinking_config=types.ThinkingConfig(thinking_level=reasoning_effort))
                resp = await client.aio.models.generate_content(
                    model=model, contents=prompt, config=cfg)
                return (resp.text or ""), None
            resp = await client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                reasoning_effort=reasoning_effort,
            )
            content = resp.choices[0].message.content or ""
            return content, None
        except Exception as e:
            last_err = e
            status = getattr(e, "status_code", None)
            throttled = status == 429 or "rate" in str(e).lower()[:200]
            if throttled and rate_limit_waits < 20:
                rate_limit_waits += 1
                await asyncio.sleep(min(90, 5 * rate_limit_waits) + _random.uniform(0, 5))
                continue
            attempt += 1
            base = min(120, 5 * (2 ** attempt)) if gemini else min(120, 2 ** attempt)
            await asyncio.sleep(base + _random.uniform(0, 3))
    return "", f"{type(last_err).__name__}: {last_err}"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--traj-jsonl", required=True,
                    help="Path to the inference output jsonl from eval_proofs.")
    ap.add_argument("--out", required=True,
                    help="Output jsonl path (one judgement per final entry).")
    ap.add_argument("--bench", default=None,
                    choices=list(BENCH_RUBRIC_SPECS.keys()),
                    help="Bench name (used to look up rubric / reference). "
                         "Omit when --problems supplies them locally.")
    ap.add_argument("--problems", default=None,
                    help="Comma-separated problem jsonl(s) carrying problem / "
                         "rubric / answer inline, keyed by problem_id. Use "
                         "instead of --bench for a bench that is not in the "
                         "spec table, or to judge without Hub access.")
    ap.add_argument("--problem-field", default="problem")
    ap.add_argument("--rubric-field", default="rubric")
    ap.add_argument("--answer-field", default="answer")
    ap.add_argument("--model", default="gpt-5.6-luna",
                    help="Judge model id (OpenAI or gemini-*).")
    ap.add_argument("--reasoning-effort", default="high",
                    choices=("minimal", "low", "medium", "high"))
    ap.add_argument("--concurrency", type=int, default=16,
                    help="Concurrent judge requests in flight.")
    ap.add_argument("--limit", type=int, default=0,
                    help="Judge at most this many trajectories (0 = all).")
    ap.add_argument("--resume", action="store_true", default=True,
                    help="Skip judgements already completed in --out (default: on).")
    ap.add_argument("--no-resume", dest="resume", action="store_false",
                    help="Re-judge all candidates even if --out already exists.")
    return ap.parse_args()


def _existing_keys(out_path: Path) -> set[tuple]:
    if not out_path.exists():
        return set()
    keys: set[tuple] = set()
    file_size = out_path.stat().st_size
    last_good_end = 0
    last_good_had_newline = True
    with out_path.open("rb") as fh:
        while True:
            line_start = fh.tell()
            raw = fh.readline()
            if not raw:
                break
            line_end = fh.tell()
            line = raw.strip()
            if not line:
                last_good_end = line_end
                last_good_had_newline = raw.endswith(b"\n")
                continue
            try:
                r = json.loads(line)
            except Exception as exc:
                if line_end != file_size:
                    raise RuntimeError(
                        f"invalid JSON before EOF in {out_path} at byte {line_start}"
                    ) from exc
                # Slurm may terminate a judge between writing its final JSON
                # bytes and the newline. Keep every earlier complete row.
                with out_path.open("r+b") as repair:
                    repair.truncate(line_start)
                print(f"[judge] repaired incomplete JSONL tail in {out_path}",
                      flush=True)
                return keys
            # Failed or unparseable calls are not completed judgements. A
            # resumed run must retry them, while successful rows stay put.
            if r.get("error") or r.get("score") is None:
                last_good_end = line_end
                last_good_had_newline = raw.endswith(b"\n")
                continue
            keys.add((str(r.get("problem_id")), r.get("sample_idx"),
                      r.get("final_kind"), r.get("depth")))
            last_good_end = line_end
            last_good_had_newline = raw.endswith(b"\n")
    if last_good_end and not last_good_had_newline:
        with out_path.open("ab") as repair:
            repair.write(b"\n")
    return keys


def _iter_final_entries(traj: dict):
    """Yield (final_kind, depth, raw_text) for every final the judge needs."""
    yielded = False
    # Forced finals at depths in final_eval_steps.
    for depth_str, fin in (traj.get("finals") or {}).items():
        yielded = True
        yield "forced", int(depth_str), fin.get("final_raw")
    # Natural-end final, if present.
    nef = traj.get("natural_end_final")
    if nef:
        yielded = True
        yield "natural_end", int(nef.get("num_steps_used", 0)), nef.get("final_raw")
    # A scaffold rollout can terminate before producing any final entry (for
    # example, invalid reasoning in its first round).  Emit a forced fallback
    # so the existing empty/no-</think> auto-zero path records the result
    # instead of leaving the live judge waiting forever.
    if not yielded:
        depth = int(traj.get("rounds_completed") or
                    traj.get("n_layers_completed") or 0)
        yield "forced", depth, traj.get("final_answer")


async def _amain() -> int:
    args = parse_args()
    if _is_gemini(args.model):
        if not os.environ.get("GEMINI_API_KEY"):
            raise SystemExit("GEMINI_API_KEY not set in the environment (needed for a gemini judge).")
        from google import genai
        client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    else:
        if not os.environ.get("OPENAI_API_KEY"):
            raise SystemExit("OPENAI_API_KEY not set in the environment.")
        from openai import AsyncOpenAI
        client = AsyncOpenAI()

    if args.problems:
        paths = [p.strip() for p in args.problems.split(",") if p.strip()]
        print(f"[judge] loading rubrics from {len(paths)} local file(s)", flush=True)
        lookup = load_local_lookup(paths)
        spec = {"problem_field": args.problem_field,
                "rubric_field": args.rubric_field,
                "answer_field": args.answer_field}
    elif args.bench:
        print(f"[judge] loading bench rubric lookup: {args.bench}", flush=True)
        lookup = load_bench_lookup(args.bench)
        spec = BENCH_RUBRIC_SPECS[args.bench]
    else:
        raise SystemExit("pass --bench or --problems")
    print(f"[judge] loaded {len(lookup)} problem rubrics", flush=True)

    print(f"[judge] reading trajectories from {args.traj_jsonl}", flush=True)
    trajs: list[dict] = []
    with open(args.traj_jsonl) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            trajs.append(json.loads(line))
    if args.limit and args.limit > 0:
        trajs = trajs[: args.limit]
    print(f"[judge] {len(trajs)} trajectories to process", flush=True)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    seen_keys = _existing_keys(out_path) if args.resume else set()
    if seen_keys:
        print(f"[judge] resume: {len(seen_keys)} keys already judged", flush=True)

    # Pre-build all judge jobs.
    jobs: list[dict] = []
    for traj in trajs:
        pid = traj.get("problem_id")
        pid_key = str(pid)
        si = traj.get("sample_idx")
        bench_row = lookup.get(pid_key)
        if bench_row is None:
            # Skip — no rubric. Emit a warning row.
            for kind, depth, _ in _iter_final_entries(traj):
                k = (pid_key, si, kind, depth)
                if k in seen_keys:
                    continue
                jobs.append({"problem_id": pid, "sample_idx": si,
                             "final_kind": kind, "depth": depth,
                             "auto_score": 0, "auto_reason": "no_rubric_row",
                             "raw_judge": "", "error": "no rubric row for problem_id"})
            continue
        rubric, reference = _extract_rubric_and_ref(bench_row, spec)
        problem_text = bench_row.get(spec["problem_field"]) or traj.get("problem") or ""

        for kind, depth, raw_text in _iter_final_entries(traj):
            k = (pid_key, si, kind, depth)
            if k in seen_keys:
                continue
            post = post_think_text(raw_text)
            if post is None:
                # Auto-zero: no </think> closed (or empty raw).
                jobs.append({"problem_id": pid, "sample_idx": si,
                             "final_kind": kind, "depth": depth,
                             "auto_score": 0, "auto_reason": "no_think_close",
                             "raw_judge": "", "error": None})
                continue
            prompt = JUDGE_PROMPT_TEMPLATE.format(
                problem=problem_text,
                reference=(reference if reference else "None"),
                rubric=rubric,
                candidate=post,
            )
            jobs.append({"problem_id": pid, "sample_idx": si,
                         "final_kind": kind, "depth": depth,
                         "prompt": prompt, "candidate_len": len(post),
                         "rubric_max": parse_rubric_max(rubric)})

    n_auto = sum(1 for j in jobs if "prompt" not in j)
    n_call = sum(1 for j in jobs if "prompt" in j)
    print(f"[judge] {n_auto} auto-zero, {n_call} judge calls", flush=True)

    sem = asyncio.Semaphore(args.concurrency)
    t0 = time.perf_counter()
    n_done = 0

    async def _process(job, fout):
        nonlocal n_done
        if "prompt" in job:
            async with sem:
                reply, err = await call_judge(client, args.model, job["prompt"],
                                              args.reasoning_effort)
            sc, mx = parse_score(reply) if not err else (None, None)
            out = {
                "problem_id": job["problem_id"],
                "sample_idx": job["sample_idx"],
                "final_kind": job["final_kind"],
                "depth": job["depth"],
                "score": sc, "max_score": mx,
                "rubric_max": job.get("rubric_max"),
                "auto_score": None, "auto_reason": None,
                "explanation": parse_explanation(reply) if not err else None,
                "raw_judge": reply,
                "error": err,
                "candidate_len": job["candidate_len"],
            }
        else:
            out = {
                "problem_id": job["problem_id"],
                "sample_idx": job["sample_idx"],
                "final_kind": job["final_kind"],
                "depth": job["depth"],
                "score": job["auto_score"],
                "max_score": None,
                "auto_score": job["auto_score"],
                "auto_reason": job["auto_reason"],
                "explanation": None,
                "raw_judge": job["raw_judge"],
                "error": job["error"],
            }
        # Append + flush
        fout.write(json.dumps(out, ensure_ascii=False) + "\n")
        fout.flush()
        n_done += 1
        if n_done % 25 == 0 or n_done == len(jobs):
            elapsed = time.perf_counter() - t0
            rate = n_done / max(elapsed, 1e-9)
            eta_s = (len(jobs) - n_done) / max(rate, 1e-9)
            print(f"  [{n_done}/{len(jobs)}] rate={rate:.1f}/s eta={eta_s/60:.1f}min",
                  flush=True)

    with out_path.open("a") as fout:
        await asyncio.gather(*(_process(j, fout) for j in jobs))

    # Summary
    print(f"\n[judge] wrote {n_done} judgements to {out_path}", flush=True)
    return 0


def main() -> None:
    sys.exit(asyncio.run(_amain()))


if __name__ == "__main__":
    main()
