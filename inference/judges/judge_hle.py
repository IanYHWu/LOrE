#!/usr/bin/env python3
"""AA-style HLE equality judge with this repository's hard </think> gate.

There is no deterministic answer extraction and no ``\\boxed{}`` parsing in
the HLE protocol. The equality-checker LLM receives the question, the complete
model-visible response after the final ``</think>``, and the gold answer. It
extracts the final answer and assesses equivalence in one structured call.

If the raw generation has no ``</think>``, it is immediately scored incorrect
without calling the judge. Confidence extraction and calibration metrics are
deliberately omitted.
"""
from __future__ import annotations

import argparse
import asyncio
import glob
import json
import os
from pathlib import Path
from typing import Literal


PROMPT = (Path(__file__).parent / "prompts" / "hle_judge_prompt.txt").read_text()


def post_think(raw: object) -> tuple[bool, str]:
    text = "" if raw is None else str(raw)
    if "</think>" not in text:
        return False, ""
    return True, text.rsplit("</think>", 1)[1].strip()


def deepest_raw(record: dict) -> str:
    finals = record.get("finals")
    if isinstance(finals, dict) and finals:
        key = max(finals, key=lambda value: int(value))
        final = finals[key]
        if isinstance(final, dict):
            return str(final.get("final_raw", ""))
    return str(record.get("response") or record.get("final_raw") or "")


def load_candidates(pattern: str, gold: dict[str, dict]) -> list[tuple[str, int, str]]:
    jobs = []
    keys = set()
    matched_files = sorted(glob.glob(pattern))
    if not matched_files:
        print(f"[judge:hle-aa] WARNING: --traj matched 0 files: {pattern}", flush=True)
    for filename in matched_files:
        with open(filename) as fh:
            for lineno, line in enumerate(fh, 1):
                if not line.strip():
                    continue
                record = json.loads(line)
                problem_id = str(record.get("problem_id"))
                if problem_id not in gold:
                    continue
                sample_idx = int(record.get("sample_idx", 0))
                key = (problem_id, sample_idx)
                if key in keys:
                    raise ValueError(f"duplicate candidate {key} at {filename}:{lineno}")
                keys.add(key)
                jobs.append((problem_id, sample_idx, deepest_raw(record)))
    return jobs


async def main() -> None:
    from openai import AsyncOpenAI
    from pydantic import BaseModel
    from inference.judges.judge_binary import openai_key

    class HLEJudgment(BaseModel):
        extracted_final_answer: str
        reasoning: str
        correct: Literal["yes", "no"]
        strict: Literal[True]

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--traj", required=True, help="Rollout JSONL glob")
    ap.add_argument("--problems", required=True,
                    help="JSONL with problem_id, problem, and gold_answer")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="gpt-5.6-luna")
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--concurrency", type=int, default=16)
    args = ap.parse_args()

    gold = {}
    with open(args.problems) as fh:
        for line in fh:
            if line.strip():
                row = json.loads(line)
                gold[str(row["problem_id"])] = row

    jobs = load_candidates(args.traj, gold)
    done = set()
    out_path = Path(args.out)
    if out_path.is_file():
        with out_path.open() as fh:
            for line in fh:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(row.get("correct"), bool):
                    done.add((str(row["problem_id"]), int(row.get("sample_idx", 0))))
    todo = [job for job in jobs if (job[0], job[1]) not in done]
    print(f"[judge:hle-aa] candidates={len(jobs)} pending={len(todo)} "
          f"model={args.model} effort={args.effort}", flush=True)
    if not todo:
        return

    out_path.parent.mkdir(parents=True, exist_ok=True)
    client = AsyncOpenAI(api_key=openai_key(), max_retries=4, timeout=300.0)
    semaphore = asyncio.Semaphore(args.concurrency)
    write_lock = asyncio.Lock()
    completed = 0
    errors = 0

    async def write(row: dict) -> None:
        nonlocal completed
        async with write_lock:
            with out_path.open("a") as fh:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                fh.flush()
                os.fsync(fh.fileno())
            completed += 1
            if completed % 25 == 0:
                print(f"[judge:hle-aa] completed={completed}/{len(todo)} "
                      f"errors={errors}", flush=True)

    async def one(problem_id: str, sample_idx: int, raw: str) -> None:
        nonlocal errors
        has_close, response = post_think(raw)
        if not has_close:
            await write({
                "problem_id": problem_id,
                "sample_idx": sample_idx,
                "correct": False,
                "extracted_final_answer": "None",
                "reasoning": "Generation has no </think> closing tag.",
                "judge_called": False,
                "judge_model": args.model,
                "reasoning_effort": args.effort,
            })
            return

        problem = gold[problem_id]
        prompt = PROMPT.format(
            question=str(problem.get("problem", "")),
            response=response,
            correct_answer=str(problem.get("gold_answer", "")),
        )
        try:
            async with semaphore:
                result = await client.beta.chat.completions.parse(
                    model=args.model,
                    messages=[{"role": "user", "content": prompt}],
                    reasoning_effort=args.effort,
                    max_completion_tokens=4096,
                    response_format=HLEJudgment,
                )
            parsed = result.choices[0].message.parsed
            if parsed is None:
                raise RuntimeError("judge returned no parsed response")
        except Exception as exc:
            errors += 1
            print(f"[judge:hle-aa] error {problem_id}/s{sample_idx}: "
                  f"{str(exc)[:200]}", flush=True)
            # Do not turn infrastructure/parser failures into model failures.
            # No output row means a rerun will retry this candidate.
            return

        await write({
            "problem_id": problem_id,
            "sample_idx": sample_idx,
            "correct": parsed.correct == "yes",
            "extracted_final_answer": parsed.extracted_final_answer,
            "reasoning": parsed.reasoning,
            "judge_called": True,
            "judge_model": args.model,
            "reasoning_effort": args.effort,
        })

    await asyncio.gather(*(one(*job) for job in todo))
    print(f"[judge:hle-aa] wrote={completed} errors={errors} -> {out_path}",
          flush=True)
    if errors:
        raise SystemExit(2)


if __name__ == "__main__":
    asyncio.run(main())
