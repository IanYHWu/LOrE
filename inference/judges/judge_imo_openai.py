#!/usr/bin/env python3
"""IMO ProofBench grading with the OFFICIAL judge prompt, run on an OpenAI model
(e.g. ``gpt-5.6-terra`` at high reasoning effort).

This is the OpenAI twin of :mod:`inference.judges.judge_imo_gemini`. It reuses that
module's prompt construction and score parsing verbatim, so the ONLY difference
between the two is the model that grades:

  * prompt   = ``inference/judges/prompts/imo_proofbench_prompt.txt``
    (slots ``<<problem_statement>>``/``<<solution>>``/``<<guidelines>>``/``<<student_answer>>``)
  * score    = first ``<points>N out of 7</points>`` (only 0/1/6/7 are awarded)
  * candidate = the post-``</think>`` final answer (missing ``</think>`` -> auto-score 0)
  * output row schema = identical, so the existing aggregators read it unchanged

Do NOT compare scores from this judge against Gemini-judged baselines: judges are
differently calibrated, so scores from one judge are only comparable against
scores from the same judge.

Resumable: rows are appended and ``(problem_id, sample_idx, depth)`` keys already
successfully parsed in ``--out`` are skipped. ``--watch`` follows a trajectory file
that is still being written by a live eval and grades each trajectory as it lands,
exiting once ``--expect`` rows are judged.

Key: pass via ``OPENAI_API_KEY`` (never hard-code).

Usage::

    OPENAI_API_KEY=sk-... python -m inference.judges.judge_imo_openai \\
        --traj outputs/lore_imo.jsonl --out outputs/lore_imo.judged.openai.jsonl \\
        --problems data/imo_proofbench.jsonl \\
        --model gpt-5.6-terra --reasoning-effort high --concurrency 8
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path

# Reuse the Gemini judge's prompt/parse helpers so the two judges cannot drift.
from inference.judges.judge_imo_gemini import (  # noqa: E402
    build_prompt,
    candidate_raw,
    iter_finals,
    parse_explanation,
    parse_points,
    post_think,
)


async def judge_one(client, model, effort, prompt, sem, max_retries=5):
    """Single judge call. Returns ``(raw_reply, error_or_None)``."""
    last = None
    async with sem:
        for attempt in range(max_retries):
            try:
                r = await client.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": prompt}],
                    reasoning_effort=effort,
                )
                return (r.choices[0].message.content or ""), None
            except Exception as e:                       # rate limit / 5xx / timeout
                last = e
                if attempt == max_retries - 1:
                    break
                await asyncio.sleep(min(60, 5 * (2 ** attempt)))
    return "", f"{type(last).__name__}: {str(last)[:160]}"


def existing_keys(out_path: Path) -> set[tuple]:
    if not out_path.exists():
        return set()
    keys = set()
    with out_path.open() as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except Exception:
                continue
            if not r.get("parse_ok"):
                continue
            keys.add((str(r.get("problem_id")), r.get("sample_idx"), r.get("depth")))
    return keys


def read_trajs(path: str) -> list[dict]:
    """Tolerant read: a live eval may be mid-write on the final line."""
    rows = []
    try:
        with open(path) as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue                              # partial trailing line
    except FileNotFoundError:
        pass
    return rows


def build_jobs(rows, src, seen, a):
    jobs = []
    for t in rows:
        pid = str(t["problem_id"])
        si = int(t.get("sample_idx", 0))
        s = src.get(pid)
        if s is None:
            continue
        if a.all_depths:
            cands = list(iter_finals(t))
        else:
            depth = max((int(k) for k in (t.get("finals") or {})), default=0)
            cands = [(depth, candidate_raw(t))]
        for depth, raw in cands:
            if (pid, si, depth) in seen:
                continue
            seen.add((pid, si, depth))
            post = post_think(raw)
            if post is None:
                jobs.append((pid, si, depth, None))
                continue
            cand = post[: a.max_cand]
            jobs.append((pid, si, depth,
                         build_prompt(s.get("Problem"), s.get("Solution"),
                                      s.get("Grading_guidelines"), cand)))
    return jobs


async def run_batch(client, a, sem, jobs, fout, state):
    async def one(job):
        pid, si, depth, prompt = job
        if prompt is None:
            sc = 0
            fout.write(json.dumps({
                "problem_id": pid, "sample_idx": si, "depth": depth,
                "score": 0, "max_score": 7, "score_normalized": 0.0,
                "parse_ok": True, "auto_reason": "no_think_close", "error": None,
                "explanation": None, "raw_judge": "",
                "judge_model": a.model, "reasoning_effort": a.reasoning_effort,
            }, ensure_ascii=False) + "\n")
            fout.flush()
            state["done"] += 1
            state["scores"].append(sc)
            return
        text, err = await judge_one(client, a.model, a.reasoning_effort, prompt, sem)
        sc = parse_points(text)
        fout.write(json.dumps({
            "problem_id": pid, "sample_idx": si, "depth": depth,
            "score": sc, "max_score": 7,
            "score_normalized": (sc / 7) if sc is not None else None,
            "parse_ok": sc is not None, "error": err,
            "explanation": parse_explanation(text),
            "raw_judge": text,
            "judge_model": a.model, "reasoning_effort": a.reasoning_effort,
        }, ensure_ascii=False) + "\n")
        fout.flush()
        state["done"] += 1
        if sc is not None:
            state["scores"].append(sc)
        if state["done"] % 10 == 0:
            n = len(state["scores"]) or 1
            print(f"[{a.model}] judged={state['done']} "
                  f"mean={sum(state['scores'])/n:.2f}/7 "
                  f"solved(>=6)={sum(1 for x in state['scores'] if x >= 6)}/{n} "
                  f"t={time.perf_counter()-state['t0']:.0f}s", flush=True)

    await asyncio.gather(*(one(j) for j in jobs))


async def amain(a):
    if not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY not set in the environment.")
    from openai import AsyncOpenAI

    if a.problems:
        src = {}
        with open(a.problems, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    r = json.loads(line)
                    pid = str(r.get("problem_id") or r.get("Problem_ID") or r.get("Problem ID") or r.get("id"))
                    src[pid] = {
                        "Problem": r.get("Problem") or r.get("problem"),
                        "Solution": r.get("Solution") or r.get("reference_answer"),
                        "Grading_guidelines": r.get("Grading_guidelines") or r.get("rubric"),
                    }
    else:
        from datasets import load_dataset
        src = {}
        for r in load_dataset(a.hf_repo, split="train"):
            pid = str(r.get("Problem_ID") or r.get("Problem ID") or r.get("problem_id") or r.get("id"))
            src[pid] = {
                "Problem": r.get("Problem") or r.get("problem"),
                "Solution": r.get("Solution") or r.get("reference_answer"),
                "Grading_guidelines": r.get("Grading_guidelines") or r.get("Grading guidelines") or r.get("rubric"),
            }
    client = AsyncOpenAI()
    sem = asyncio.Semaphore(a.concurrency)

    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    seen = existing_keys(out_path)
    state = {"done": 0, "scores": [], "t0": time.perf_counter()}
    if seen:
        print(f"[{a.model}] resume: {len(seen)} already judged", flush=True)

    with out_path.open("a") as fout:
        while True:
            rows = read_trajs(a.traj)
            if a.limit:
                rows = rows[: a.limit]
            jobs = build_jobs(rows, src, seen, a)
            if jobs:
                print(f"[{a.model}] dispatching {len(jobs)} candidates "
                      f"(effort={a.reasoning_effort})", flush=True)
                await run_batch(client, a, sem, jobs, fout, state)
            n_out = len(existing_keys(out_path))
            if not a.watch:
                break
            if a.expect and n_out >= a.expect:
                print(f"[{a.model}] reached --expect {a.expect}", flush=True)
                break
            await asyncio.sleep(a.poll)

    n = len(state["scores"]) or 1
    print(f"\n[{a.model}] wrote {state['done']} judgements to {out_path} "
          f"| mean={sum(state['scores'])/n:.2f}/7 "
          f"| unparsed={state['done']-len(state['scores'])}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--traj", required=True, help="trajectory JSONL (may still be growing)")
    ap.add_argument("--out", required=True, help="judgements JSONL (appended, resumable)")
    ap.add_argument("--problems", default=None, help="Optional local IMO-ProofBench JSONL (overrides --hf-repo).")
    ap.add_argument("--hf-repo", default=os.environ.get("IMO_PROOFBENCH_HF_REPO", "IMO_PROOFBENCH_HF_REPO_PLACEHOLDER"))
    ap.add_argument("--model", default="gpt-5.6-terra")
    ap.add_argument("--reasoning-effort", default="high",
                    choices=("minimal", "low", "medium", "high", "xhigh"),
                    help="'xhigh' is accepted only by some models; the API "
                         "rejects it elsewhere rather than silently downgrading.")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--max-cand", type=int, default=80000)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--watch", action="store_true", default=False,
                    help="follow a growing trajectory file until --expect rows are judged")
    ap.add_argument("--expect", type=int, default=0)
    ap.add_argument("--poll", type=float, default=30.0)
    ap.add_argument("--all-depths", action="store_true", default=False,
                    help="grade EVERY final in each trajectory (see judge_imo_gemini)")
    asyncio.run(amain(ap.parse_args()))


if __name__ == "__main__":
    main()
