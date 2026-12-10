#!/usr/bin/env python3
"""IMO ProofBench grading with the official judge prompt, run on Gemini 3.1 Pro
(high thinking). Prompt template = ``inference/judges/prompts/imo_proofbench_prompt.txt``
(slots ``<<problem_statement>>``/``<<solution>>``/``<<guidelines>>``/``<<student_answer>>``),
scored 0-7 (only 0/1/6/7 awarded), parsed from the FIRST ``<points>N out of 7</points>``.

Works on both LOrE trajectory schemas (``finals`` and ``natural_end_final``):
if the candidate's ``final_raw`` has no ``</think>`` closing tag, it is
auto-scored 0 without calling the judge API.

Pass the API key via the ``GEMINI_API_KEY`` environment variable.
"""
import argparse, asyncio, json, os, re, sys, time
from pathlib import Path
from inference.lore.parsers import split_fa_attribution

PROMPT = (Path(__file__).parent / "prompts" / "imo_proofbench_prompt.txt").read_text()
POINTS_RE = re.compile(r"<points>\s*(\d+)\s*out of\s*7\s*</points>", re.IGNORECASE)


def post_think(raw):
    """Return text after the final ``</think>`` marker, or None if unclosed."""
    if not raw or "</think>" not in raw:
        return None
    body = raw.rsplit("</think>", 1)[1]
    return split_fa_attribution(body)[1]


def candidate_raw(t):
    nef = t.get("natural_end_final")
    if nef and (nef.get("final_raw") or nef.get("final_answer")):
        return nef.get("final_raw") or nef.get("final_answer")
    fin = t.get("finals") or {}
    if fin:
        k = max(fin, key=lambda x: int(x))
        return fin[k].get("final_raw") or fin[k].get("final_answer")
    return None


def iter_finals(t):
    """Yield ``(depth, raw)`` for EVERY final in a trajectory — each forced-FA
    depth in ``finals`` (sorted) plus the ``natural_end_final`` if present.

    Used by ``--all-depths`` to grade an intermediate-depth forced-FA file
    produced by ``inference.lore.force_fa_depths`` (e.g. max steps 8 -> FA at 2/4/6),
    where each trajectory carries several finals rather than a single terminal one.
    """
    fin = t.get("finals") or {}
    for k in sorted(fin, key=lambda x: int(x)):
        yield int(k), (fin[k].get("final_raw") or fin[k].get("final_answer"))
    nef = t.get("natural_end_final")
    if nef:
        yield int(nef.get("num_steps_used", 0)), (nef.get("final_raw") or nef.get("final_answer"))


def build_prompt(problem, solution, guidelines, student):
    return (PROMPT
            .replace("<<problem_statement>>", problem or "")
            .replace("<<solution>>", solution or "")
            .replace("<<guidelines>>", guidelines or "")
            .replace("<<student_answer>>", student or "(no answer produced)"))


async def judge_one(client, model, level, prompt, sem):
    from google.genai import types
    cfg = types.GenerateContentConfig(
        thinking_config=types.ThinkingConfig(thinking_level=level))
    async with sem:
        for attempt in range(5):
            try:
                r = await client.aio.models.generate_content(
                    model=model, contents=prompt, config=cfg)
                return r.text or "", None
            except Exception as e:
                msg = f"{type(e).__name__}: {str(e)[:160]}"
                if attempt == 4:
                    return "", msg
                # backoff on rate/5xx
                await asyncio.sleep(min(60, 5 * (2 ** attempt)))


def parse_points(text):
    m = POINTS_RE.search(text or "")
    return int(m.group(1)) if m else None


def parse_explanation(text):
    """The judge's visible reasoning: the reply with the <points>N out of 7</points>
    tag stripped out. The official ProofBench prompt already elicits a written
    justification before the tag, so this is just captured verbatim (the prompt
    itself is NOT modified). Returns None if nothing remains."""
    if not text:
        return None
    expl = POINTS_RE.sub("", text).strip()
    return expl or None


async def amain(a):
    from google import genai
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
    rows = [json.loads(l) for l in open(a.traj) if l.strip()]
    if a.limit:
        rows = rows[:a.limit]
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    sem = asyncio.Semaphore(a.concurrency)

    jobs = []
    for t in rows:
        pid = str(t["problem_id"]); si = int(t.get("sample_idx", 0))
        s = src.get(pid)
        if s is None:
            continue
        if a.all_depths:
            cands = list(iter_finals(t))   # one row per finals depth (intermediate FA)
        else:
            depth = max((int(k) for k in (t.get("finals") or {})), default=0)
            cands = [(depth, candidate_raw(t))]
        for depth, raw in cands:
            post = post_think(raw)
            if post is None:
                jobs.append((pid, si, depth, None))
                continue
            cand = post[:a.max_cand]
            prompt = build_prompt(s.get("Problem"), s.get("Solution"),
                                  s.get("Grading_guidelines"), cand)
            jobs.append((pid, si, depth, prompt))
    kept = []
    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if a.resume and out_path.exists():
        # Keep parsed rows (last copy wins); re-judge errors and anything missing.
        latest = {}
        for line in out_path.open():
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            latest[(str(r["problem_id"]), int(r["sample_idx"]), r.get("depth"))] = r
        kept = [r for r in latest.values() if r.get("parse_ok")]
        done_keys = {(str(r["problem_id"]), int(r["sample_idx"]), r.get("depth")) for r in kept}
        jobs = [j for j in jobs if (j[0], j[1], j[2]) not in done_keys]
    n_auto = sum(1 for j in jobs if j[3] is None)
    print(f"[gemini-judge] {len(jobs)} candidates ({n_auto} auto-zero, kept {len(kept)}) | "
          f"model={a.model} thinking={a.thinking_level} all_depths={a.all_depths}", flush=True)

    t0 = time.perf_counter()
    # Resume appends (readers keep the last row per key); otherwise start fresh.
    with out_path.open("a" if a.resume else "w") as f:
        def write(job, res):
            (pid, si, depth, prompt), (text, err) = job, res
            if prompt is None:
                f.write(json.dumps({
                    "problem_id": pid, "sample_idx": si, "depth": depth,
                    "score": 0, "max_score": 7, "score_normalized": 0.0,
                    "parse_ok": True, "auto_reason": "no_think_close",
                    "error": None, "explanation": None, "raw_judge": "",
                }, ensure_ascii=False) + "\n")
                f.flush()
                return
            sc = parse_points(text)
            f.write(json.dumps({
                "problem_id": pid, "sample_idx": si, "depth": depth,
                "score": sc, "max_score": 7,
                "score_normalized": (sc / 7) if sc is not None else None,
                "parse_ok": sc is not None, "error": err,
                "explanation": parse_explanation(text),
                "raw_judge": text,
            }, ensure_ascii=False) + "\n")
            f.flush()

        results = await _run(client, a, sem, jobs, write)
    nbad = sum(1 for j, (text, err) in zip(jobs, results) if j[3] is not None and parse_points(text) is None)
    print(f"[gemini-judge] wrote {a.out} in {time.perf_counter()-t0:.0f}s | unparsed/err={nbad}", flush=True)


async def _run(client, a, sem, jobs, on_result):
    # progress-reporting gather; on_result(job, result) as each one lands
    total = len(jobs)
    done = 0
    async def wrap(j):
        nonlocal done
        if j[3] is None:
            res = ("", None)
        else:
            res = await judge_one(client, a.model, a.thinking_level, j[3], sem)
        on_result(j, res)
        done += 1
        if done % 20 == 0:
            print(f"[gemini-judge] {done}/{total}", flush=True)
        return res
    return await asyncio.gather(*[wrap(j) for j in jobs])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traj", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--problems", default=None, help="Optional local IMO-ProofBench JSONL (overrides --hf-repo).")
    ap.add_argument("--hf-repo", default=os.environ.get("IMO_PROOFBENCH_HF_REPO", "IMO_PROOFBENCH_HF_REPO_PLACEHOLDER"))
    ap.add_argument("--model", default="gemini-3.1-pro-preview")
    ap.add_argument("--thinking-level", default="high")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--max-cand", type=int, default=80000)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--resume", action="store_true", default=False,
                    help="Keep parsed rows already in --out and judge only the rest. "
                         "New rows are appended as they land, so an interrupted "
                         "run loses only in-flight calls; readers keep the last row per key.")
    ap.add_argument("--all-depths", action="store_true", default=False,
                    help="Grade EVERY final in each trajectory (one output row per "
                         "finals depth) instead of only the deepest. Use to judge an "
                         "intermediate-depth forced-FA file from "
                         "inference.lore.force_fa_depths (e.g. max 8 -> FA at 2,4,6). Rows "
                         "carry 'depth' so a per-depth IMO curve can be aggregated.")
    asyncio.run(amain(ap.parse_args()))


if __name__ == "__main__":
    main()
