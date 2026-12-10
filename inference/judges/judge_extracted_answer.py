#!/usr/bin/env python
"""Strict two-stage answer evaluation for thinking-model rollouts.

Contract, in order:
1. No ``</think>`` -> automatically incorrect; no API request.
2. Work only with text after the final ``</think>``.
3. If a well-formed ``\\boxed{...}`` is present, grade the contents of the
   last textual occurrence. Nested and escaped braces are parsed correctly.
4. Otherwise ask an answer-recovery judge to select the model's last explicit
   answer (or null), without showing it the problem or reference.
5. Grade only the extracted candidate against only the reference solution.

Both LLM stages default to gpt-5.6-luna at medium reasoning effort. Output is
JSONL, resumable, and retains raw judge replies for auditing.
"""

from __future__ import annotations

import argparse
import asyncio
import glob
import json
import os
import re
from pathlib import Path
from typing import Any

PROMPT_DIR = Path(__file__).parent / "prompts"
RECOVERY_PROMPT = (PROMPT_DIR / "answer_recovery_prompt.txt").read_text()
CORRECTNESS_PROMPT = (PROMPT_DIR / "extracted_answer_judge_prompt.txt").read_text()


def openai_key() -> str:
    key = os.environ.get("OPENAI_API_KEY")
    if key:
        return key
    raise SystemExit("Set OPENAI_API_KEY in the environment.")


def post_think(raw: Any) -> str | None:
    """Return text after the final closed think block, or None if unclosed."""
    text = "" if raw is None else str(raw)
    if "</think>" not in text:
        return None
    return text.rsplit("</think>", 1)[1].strip()


def _is_structural_brace(text: str, index: int) -> bool:
    """A TeX brace is structural when preceded by an even slash run."""
    slashes = 0
    pos = index - 1
    while pos >= 0 and text[pos] == "\\":
        slashes += 1
        pos -= 1
    return slashes % 2 == 0


def _box_command_starts(text: str) -> list[tuple[int, int]]:
    """Return (command_start, command_end) for genuine ``\\boxed`` commands.

    An odd-length slash run ends in a TeX command slash. This accepts
    ``\\\\\\boxed`` (line break followed by boxed) but rejects ``\\\\boxed``.
    """
    starts: list[tuple[int, int]] = []
    for match in re.finditer(r"\\+boxed(?![A-Za-z])", text):
        slash_count = len(match.group(0)) - len("boxed")
        if slash_count % 2:
            command_start = match.end() - len("\\boxed")
            starts.append((command_start, match.end()))
    return starts


def extract_last_boxed(text: str) -> tuple[str, str | None]:
    """Extract the last textual ``\\boxed{...}`` occurrence.

    Returns ``("ok", contents)``, ``("absent", None)``, or
    ``("malformed", None)``. If the last command is malformed, an earlier box
    is deliberately not used: the last occurrence is the model's last attempt.
    """
    commands = _box_command_starts(text)
    if not commands:
        return "absent", None

    _, pos = commands[-1]
    while pos < len(text) and text[pos].isspace():
        pos += 1
    if pos >= len(text) or text[pos] != "{":
        return "malformed", None

    content_start = pos + 1
    depth = 1
    pos += 1
    while pos < len(text):
        char = text[pos]
        if char in "{}" and _is_structural_brace(text, pos):
            depth += 1 if char == "{" else -1
            if depth == 0:
                return "ok", text[content_start:pos].strip()
        pos += 1
    return "malformed", None


def _fill(template: str, **values: str) -> str:
    result = template
    for name, value in values.items():
        result = result.replace("{" + name + "}", value)
    return result


def build_recovery_prompt(response: str) -> str:
    return _fill(RECOVERY_PROMPT, response=response)


def build_correctness_prompt(gold: str, candidate: str) -> str:
    return _fill(CORRECTNESS_PROMPT, gold=gold, candidate=candidate)


def _json_object(text: str) -> dict[str, Any] | None:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.I)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        value = json.loads(cleaned)
        return value if isinstance(value, dict) else None
    except Exception:
        pass
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", cleaned):
        try:
            value, _ = decoder.raw_decode(cleaned[match.start():])
            if isinstance(value, dict):
                return value
        except Exception:
            continue
    return None


def parse_recovered_answer(text: str) -> tuple[str | None, str | None]:
    # Parse this field from the raw reply even when the overall JSON is valid.
    # JSON treats ``\f``, ``\b``, etc. as escapes, so json.loads would silently
    # corrupt common TeX answers such as ``\frac`` and ``\beta`` if the model
    # failed to double the slash.
    null_match = re.search(r'"answer"\s*:\s*null\b', text, re.I)
    if null_match:
        return None, None
    string_match = re.search(
        r'"answer"\s*:\s*"(.*)"\s*\}\s*(?:```)?\s*$', text, re.S
    )
    if not string_match:
        return None, "unparseable recovery response"
    answer = string_match.group(1)
    answer = answer.replace(r'\"', '"').replace(r'\\', '\\')
    answer = answer.strip()
    if not answer or answer.lower() == "none":
        return None, None
    return answer, None


def parse_correctness(text: str) -> tuple[bool | None, str]:
    obj = _json_object(text)
    if obj is not None and "correct" in obj:
        correct = obj["correct"]
        if not isinstance(correct, bool):
            return None, "correct field is not boolean"
        return correct, str(obj.get("reason", "")).strip()

    # Reasoning models frequently put TeX such as ``\(`` into a JSON string
    # without doubling the slash. The JSON is technically invalid, but the
    # requested boolean remains explicit and unambiguous. Recover only a bare
    # JSON boolean (never a quoted string or loose keyword), and retain the raw
    # reply separately in the output for auditability.
    verdict = re.search(r'"correct"\s*:\s*(true|false)\b', text, re.I)
    if verdict:
        reason_match = re.search(
            r'"reason"\s*:\s*"(.*)"\s*\}\s*(?:```)?\s*$', text, re.S
        )
        reason = reason_match.group(1).strip() if reason_match else ""
        reason = reason.replace(r'\"', '"').replace(r'\\', '\\')
        return verdict.group(1).lower() == "true", reason
    return None, "unparseable correctness response"


def _raw_response(record: dict[str, Any]) -> str:
    if record.get("response") is not None:
        return str(record["response"])
    if record.get("final_raw") is not None:
        return str(record["final_raw"])
    finals = record.get("finals")
    if isinstance(finals, dict) and finals:
        depth = max(finals, key=lambda value: int(value))
        final = finals[depth]
        if isinstance(final, dict):
            return str(final.get("final_raw") or "")
    return ""


def iter_responses(record: dict[str, Any], *, all_depths: bool = False):
    """Yield ``(depth, raw)`` candidates from one rollout record.

    The historical/default path yields only the deepest final.  Budget-curve
    files contain one FA at every requested depth, so ``all_depths`` preserves
    each depth as a distinct judgment key.
    """
    finals = record.get("finals")
    if all_depths:
        # No finals at all (e.g. an RC trajectory whose first step never closed
        # </think>): nothing to judge; the budget curve scores it as missing.
        finals = finals if isinstance(finals, dict) else {}
        for depth in sorted(finals, key=lambda value: int(value)):
            final = finals[depth]
            raw = (final.get("final_raw") or final.get("final_answer")
                   if isinstance(final, dict) else "")
            yield int(depth), str(raw or "")
        return
    depth = None
    if isinstance(finals, dict) and finals:
        depth = int(max(finals, key=lambda value: int(value)))
    yield depth, _raw_response(record)


def _load_gold(path: str | None) -> dict[str, str]:
    if not path:
        return {}
    result: dict[str, str] = {}
    for line in Path(path).open():
        if line.strip():
            record = json.loads(line)
            result[str(record["problem_id"])] = str(record["gold_answer"])
    return result


async def run(args: argparse.Namespace) -> None:
    from openai import AsyncOpenAI

    external_gold = _load_gold(args.problems)
    matched_files = sorted(glob.glob(args.traj))
    if not matched_files:
        print(f"[extracted-answer-judge] WARNING: --traj matched 0 files: {args.traj}", flush=True)
    jobs: list[dict[str, Any]] = []
    for filename in matched_files:
        for line in Path(filename).open():
            if not line.strip():
                continue
            record = json.loads(line)
            pid = str(record["problem_id"])
            gold = external_gold.get(pid, record.get("gold_answer"))
            if gold is None:
                raise SystemExit(f"no gold answer for {pid}")
            for depth, raw in iter_responses(record, all_depths=args.all_depths):
                jobs.append({
                    "problem_id": pid,
                    "sample_idx": int(record.get("sample_idx", 0)),
                    "depth": depth,
                    "benchmark": record.get("benchmark"),
                    "gold_answer": str(gold),
                    "raw": raw,
                })

    def key(record: dict[str, Any]):
        base = (str(record["problem_id"]), int(record["sample_idx"]))
        return base + (int(record["depth"]),) if args.all_depths else base

    completed: set[tuple] = set()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.is_file():
        existing: dict[tuple, dict[str, Any]] = {}
        repaired = 0
        original_rows = 0
        for line in out_path.open():
            try:
                record = json.loads(line)
                original_rows += 1
                record_key = key(record)
                if record.get("status") == "error" and record.get("correctness_judge_raw"):
                    correct, reason = parse_correctness(record["correctness_judge_raw"])
                    if correct is not None:
                        record.update(status="done", correct=correct, reason=reason)
                        repaired += 1
                existing[record_key] = record
            except Exception:
                continue
        # Compact duplicate retries and mechanically repair already-audited
        # replies before deciding which API calls remain.
        if repaired or len(existing) != original_rows:
            temporary = out_path.with_suffix(out_path.suffix + ".tmp")
            with temporary.open("w") as handle:
                for record in existing.values():
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            os.replace(temporary, out_path)
            print(
                f"[resume] repaired={repaired} compacted={original_rows-len(existing)}",
                flush=True,
            )
        completed = {
            record_key
            for record_key, record in existing.items()
            if record.get("status") != "error"
        }
    todo = [j for j in jobs if key(j) not in completed]
    print(
        f"[extracted-answer-judge] candidates={len(jobs)} todo={len(todo)} "
        f"model={args.model} effort={args.effort} concurrency={args.concurrency}",
        flush=True,
    )

    client = AsyncOpenAI(api_key=openai_key(), max_retries=5)
    semaphore = asyncio.Semaphore(args.concurrency)
    lock = asyncio.Lock()
    output = out_path.open("a")
    progress = 0
    errors = 0

    async def llm(prompt: str) -> str:
        reply = await client.chat.completions.create(
            model=args.model,
            messages=[{"role": "user", "content": prompt}],
            reasoning_effort=args.effort,
        )
        return reply.choices[0].message.content or ""

    async def judge(job: dict[str, Any]) -> dict[str, Any]:
        result: dict[str, Any] = {
            "problem_id": job["problem_id"],
            "sample_idx": job["sample_idx"],
            "benchmark": job["benchmark"],
            "judge_model": args.model,
            "reasoning_effort": args.effort,
        }
        if args.all_depths:
            result["depth"] = job["depth"]
        response = post_think(job["raw"])
        if response is None:
            result.update({
                "status": "done",
                "extraction_method": "auto_wrong_no_think",
                "candidate_answer": None,
                "correct": False,
                "reason": "response has no closing </think>",
            })
            return result

        box_status, candidate = extract_last_boxed(response)
        result["box_status"] = box_status
        if box_status == "ok":
            result["extraction_method"] = "last_boxed"
        else:
            result["extraction_method"] = "llm_recovery"
            recovery_input = response
            if args.recovery_max_chars and len(response) > args.recovery_max_chars:
                recovery_input = (
                    "[Earlier post-think text omitted due to length. "
                    "This is the end of the model response.]\n" +
                    response[-args.recovery_max_chars:]
                )
                result["recovery_input_clipped"] = True
                result["recovery_original_chars"] = len(response)
            recovery_raw = await llm(build_recovery_prompt(recovery_input))
            result["recovery_judge_raw"] = recovery_raw
            candidate, recovery_error = parse_recovered_answer(recovery_raw)
            if recovery_error:
                result.update({
                    "status": "error",
                    "candidate_answer": None,
                    "correct": None,
                    "reason": recovery_error,
                })
                return result
            if candidate is None:
                result.update({
                    "status": "done",
                    "candidate_answer": None,
                    "correct": False,
                    "reason": "answer-recovery judge returned None",
                })
                return result

        result["candidate_answer"] = candidate
        correctness_raw = await llm(
            build_correctness_prompt(job["gold_answer"], candidate or "")
        )
        result["correctness_judge_raw"] = correctness_raw
        correct, reason = parse_correctness(correctness_raw)
        result.update({
            "status": "done" if correct is not None else "error",
            "correct": correct,
            "reason": reason,
        })
        return result

    async def wrapped(job: dict[str, Any]) -> None:
        nonlocal progress, errors
        async with semaphore:
            try:
                result = await judge(job)
            except Exception as exc:
                result = {
                    "problem_id": job["problem_id"],
                    "sample_idx": job["sample_idx"],
                    "benchmark": job["benchmark"],
                    "judge_model": args.model,
                    "reasoning_effort": args.effort,
                    "status": "error",
                    "correct": None,
                    "reason": f"API error: {type(exc).__name__}: {str(exc)[:300]}",
                }
                if args.all_depths:
                    result["depth"] = job["depth"]
        async with lock:
            output.write(json.dumps(result, ensure_ascii=False) + "\n")
            output.flush()
            progress += 1
            errors += int(result.get("status") == "error")
            if progress % 25 == 0 or progress == len(todo):
                print(f"[judge] {progress}/{len(todo)} errors={errors}", flush=True)

    await asyncio.gather(*(wrapped(job) for job in todo))
    output.close()
    print(f"[extracted-answer-judge] done out={args.out} errors={errors}", flush=True)
    if errors:
        raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--traj", required=True, help="rollout JSONL glob")
    parser.add_argument("--problems", default=None, help="optional problem/gold JSONL")
    parser.add_argument("--out", required=True)
    parser.add_argument("--model", default="gpt-5.6-luna")
    parser.add_argument("--effort", default="medium")
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--recovery-max-chars", type=int, default=0,
                        help="For long unboxed post-think responses, give recovery "
                             "the last N characters; 0 keeps the full response.")
    parser.add_argument(
        "--all-depths", action="store_true", default=False,
        help="Judge every entry in finals and include depth in the resumable "
             "output key. Intended for force_fa_depths budget-curve files.",
    )
    args = parser.parse_args()
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
