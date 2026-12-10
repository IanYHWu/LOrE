#!/usr/bin/env python
"""Binary (correct/incorrect) judge for scaffold or baseline answers.

Reads run_dual trajectories (finals={depth:{final_raw}}) OR baseline single-shot
outputs ({problem_id, sample_idx, response}), takes ONLY the text after the last
</think>, and asks gpt-5.6-luna for a binary verdict against the gold answer.
Lenient: equivalent forms / units / notation count as correct; only the ANSWER
matters, not the reasoning. Resumable. Writes the verdict, explanation, raw
judge reply, model, and reasoning effort for every candidate.
"""
import argparse, asyncio, json, glob, os, re, sys, collections
from pathlib import Path

def openai_key():
    key = os.environ.get("OPENAI_API_KEY")
    if key:
        return key
    raise SystemExit("Set OPENAI_API_KEY in the environment.")

def post_think(raw):
    if raw is None: return ""
    raw = str(raw)
    if "</think>" in raw:
        return raw.rsplit("</think>", 1)[1].strip()
    return ""   # no closed think -> nothing to grade

GENERIC_ANSWER_PROMPT = (Path(__file__).parent / "prompts"
                         / "generic_answer_judge_prompt.txt").read_text()

def build_prompt(kind, rec, response, fs_template):
    if kind in ("answer", "hle"):
        # NOTE: question/response are clipped to 20k chars and rationale to 8k.
        # A very long answer is graded on its opening 20k only.
        return GENERIC_ANSWER_PROMPT.format(question=rec.get("problem","")[:20000],
                                            gold=rec.get("gold_answer",""),
                                            rationale=(rec.get("rationale","") or "")[:8000],
                                            response=response[:20000])
    # FS: user-provided template. In THIS prompt, {answer} is the MODEL's attempt
    # and {reference answer} is the gold; output is a VERDICT line, not JSON.
    t = fs_template
    t = t.replace("{reference answer}", str(rec.get("gold_answer", "")))
    t = t.replace("{problem}", str(rec.get("problem", "")))
    t = t.replace("{answer}", str(response))
    return t

def parse_verdict(txt):
    # The requested reply is a bare JSON object. Try that directly before the
    # historical regex path, which cannot span braces inside a reason string.
    try:
        o = json.loads(txt.strip())
        if (isinstance(o, dict) and "correct" in o
                and isinstance(o["correct"], bool)):
            return o["correct"], str(o.get("reason", ""))[:200]
    except Exception:
        pass
    m = re.search(r'\{[^{}]*"correct"[^{}]*\}', txt, re.S)
    if m:
        try:
            o = json.loads(m.group(0))
            if isinstance(o.get("correct"), bool):
                return o["correct"], str(o.get("reason", ""))[:200]
        except Exception: pass
    # Models occasionally emit otherwise-clear JSON containing an invalid
    # backslash escape in the explanatory text (often LaTeX). The boolean
    # field remains unambiguous even when strict JSON decoding fails.
    m = re.search(r'"correct"\s*:\s*(true|false)', txt, re.I)
    if m:
        return m.group(1).lower() == "true", "parsed-correct-field"
    # Never infer a verdict from the loose word "correct": it also occurs in
    # the JSON field name and previously turned explicit false verdicts true.
    return False, "unparsed:"+txt[:120]

def parse_verdict_fs(txt):
    # This prompt ends with a "VERDICT: CORRECT|INCORRECT" line; take the last one.
    m = re.findall(r'VERDICT\s*:?\s*["“”]?\s*(CORRECT|INCORRECT)', txt, re.I)
    if m:
        return (m[-1].upper() == "CORRECT"), "verdict:" + m[-1].upper()
    tail = txt.strip().lower()[-40:]
    if "incorrect" in tail: return False, "loose:incorrect"
    if "correct" in tail:   return True, "loose:correct"
    return False, "unparsed:" + txt[-140:]

async def main():
    from openai import AsyncOpenAI

    ap = argparse.ArgumentParser()
    ap.add_argument("--traj", required=True, help="glob of run_dual traj OR baseline output jsonl")
    ap.add_argument("--problems", required=True, help="problem jsonl with problem_id + gold_answer (+ question)")
    ap.add_argument("--out", required=True)
    # "answer" is the generic answer-matching mode (HLE, and any other bench
    # graded on "does the final answer match the reference"). "hle" is kept as an
    # alias so the existing launchers keep working.
    ap.add_argument("--kind", choices=("answer","hle","fs"), required=True)
    ap.add_argument("--fs-prompt-file",
                    default=str(Path(__file__).parent / "prompts" / "fs_olympiad_judge_prompt.txt"))
    ap.add_argument("--model", default="gpt-5.6-luna")
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--concurrency", type=int, default=16)
    a = ap.parse_args()

    gold = {}
    for l in open(a.problems):
        l=l.strip()
        if l:
            r=json.loads(l); gold[str(r["problem_id"])]=r
    fs_template = open(a.fs_prompt_file).read() if (a.kind == "fs" and a.fs_prompt_file) else ""

    # collect (problem_id, sample_idx, response) from traj or baseline files
    matched_files = sorted(glob.glob(a.traj))
    if not matched_files:
        print(f"[judge:{a.kind}] WARNING: --traj matched 0 files: {a.traj}", file=sys.stderr, flush=True)
    jobs=[]
    for f in matched_files:
        for l in open(f):
            l=l.strip()
            if not l: continue
            r=json.loads(l); pid=str(r.get("problem_id"))
            if pid not in gold: continue
            if "finals" in r and r["finals"]:
                k=sorted(r["finals"], key=lambda x:int(x))[-1]
                raw=r["finals"][k].get("final_raw","") if isinstance(r["finals"][k],dict) else ""
            else:
                raw=r.get("response") or r.get("final_raw") or ""
            jobs.append((pid, r.get("sample_idx",0), post_think(raw)))

    done=set()
    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        for l in out_path.open():
            try:
                o=json.loads(l)
                if isinstance(o.get("correct"), bool):
                    done.add((str(o["problem_id"]), o.get("sample_idx",0)))
            except Exception: pass
    todo=[j for j in jobs if (j[0],j[1]) not in done]
    print(f"[judge:{a.kind}] {len(jobs)} candidates, {len(todo)} to judge, model={a.model} effort={a.effort}", flush=True)

    client=AsyncOpenAI(api_key=openai_key(), max_retries=4)
    sem=asyncio.Semaphore(a.concurrency)
    outf=out_path.open("a"); lock=asyncio.Lock(); n=[0]
    async def one(pid,si,resp):
        if not resp:
            async with lock:
                outf.write(json.dumps({"problem_id":pid,"sample_idx":si,"correct":False,"reason":"no </think> / empty answer","judge_raw":None,"judge_model":a.model,"reasoning_effort":a.effort})+"\n"); outf.flush()
            return
        prompt=build_prompt(a.kind, gold[pid], resp, fs_template)
        try:
            r=await client.chat.completions.create(model=a.model, messages=[{"role":"user","content":prompt}], reasoning_effort=a.effort)
            txt=r.choices[0].message.content or ""
        except Exception as e:
            err = f"judge-error: {type(e).__name__}: {str(e)[:120]}"
            async with lock:
                outf.write(json.dumps({"problem_id":pid,"sample_idx":si,"correct":None,"reason":err,"error":err,"judge_raw":None,"judge_model":a.model,"reasoning_effort":a.effort})+"\n"); outf.flush()
                n[0]+=1
                if n[0]%25==0: print(f"[judge] {n[0]}/{len(todo)}", flush=True)
            return
        ok,reason = parse_verdict_fs(txt) if a.kind=="fs" else parse_verdict(txt)
        async with lock:
            outf.write(json.dumps({"problem_id":pid,"sample_idx":si,"correct":ok,"reason":reason,"judge_raw":txt,"judge_model":a.model,"reasoning_effort":a.effort})+"\n"); outf.flush()
            n[0]+=1
            if n[0]%25==0: print(f"[judge] {n[0]}/{len(todo)}", flush=True)
    async def wrap(j):
        async with sem: await one(*j)
    await asyncio.gather(*[wrap(j) for j in todo])
    outf.close(); print(f"[judge:{a.kind}] done, wrote {a.out}", flush=True)

if __name__=="__main__":
    asyncio.run(main())
