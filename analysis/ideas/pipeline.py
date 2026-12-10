#!/usr/bin/env python3
"""Idea-level annotation of LOrE orchestrator directions (four LLM-judge stages).

Every executor direction in a LOrE run pursues or checks an *idea*: a goal, the specific claim it
relies on (its *commitment*, or "none" for an open question) and an approach. The stages are:

1. **Describe** (one call per round): for each direction, write down its idea, whether it
   states its own commitment (OWN), adopts one from an earlier report (ADOPTED) or has none
   (NONE), and whether it PURSUEs the idea or CHECKs earlier work. Quotes are code-checked.
2. **Group** (one call per run): the run's idea descriptions, shuffled and without round numbers,
   reports or the reference answer, are merged into ideas. An idea's card is the description of
   its first PURSUE direction (never rewritten).
3. **Quality** (one call per idea): with the reference answer, and blind to who proposed the
   idea, when, or how it turned out: GOOD / BAD / UNCLEAR / NOT_USEFUL.
4. **Status** (one call per run and round t): given the ideas followed in round t and the next
   three rounds (no reference answer, no quality labels), whether each idea is still pursued and
   still relied on at the end, whether it was rejected, and which idea, if any, took over its job.

Outputs are resumable JSONL files ``s1.jsonl`` ... ``s4.jsonl`` in ``--out-dir``; a rerun only
does the calls that are missing or failed. Run the stages in order (``--stage all`` does this).
``analysis.ideas.analyze`` turns them into the leaving analysis and figure data.
"""

from __future__ import annotations

import argparse
import asyncio
import collections
import hashlib
import json
import os
import random
import re
from pathlib import Path
from typing import Any, Callable

from .trajectories import (
    Run,
    cited_cards,
    cited_reports,
    is_verbatim,
    load_runs,
    rounds_text,
)

PROMPTS = Path(__file__).parent / "prompts"
WINDOW = 3  # rounds after t that stage 4 reads
NONE = "none (open question)"
NEEDS = {"1": "directions", "2": "ideas", "3": "quality", "4": "ideas"}

Job = tuple[dict[str, Any], str, Callable[[dict[str, Any]], None]]


def fill(name: str, **values: str) -> str:
    parts = re.split(r"<<(\w+)>>", (PROMPTS / name).read_text())
    return "".join(p if i % 2 == 0 else values[p] for i, p in enumerate(parts))


def card(idea: dict[str, Any]) -> str:
    return f"Goal: {idea['goal']}\nCommitment: {idea['bet']}\nApproach: {idea['approach']}"


def read_done(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    rows = (json.loads(line) for line in path.read_text().splitlines() if line.strip())
    return {r["k"]: r for r in rows if r.get("status") == "done"}


def build_ideas(out_dir: Path) -> dict[str, dict[str, dict[str, Any]]]:
    """``{run: {idea_id: idea}}`` for every run with stages 1 and 2 done.

    An idea has its card fields (``goal``, ``bet`` = commitment, ``approach``, ``source``) from its
    first PURSUE direction (or its first direction if it was only checked), ``first`` (that
    direction's round), ``pursued``, ``seen`` (first round with any member) and ``members``: a list
    of ``(round, direction_number, mode, source)``. Ids I1, I2, ... follow first appearance.
    """
    s1, s2 = read_done(out_dir / "s1.jsonl"), read_done(out_dir / "s2.jsonl")
    by_run: dict[str, dict[tuple[int, int], dict[str, Any]]] = collections.defaultdict(dict)
    for r in s1.values():
        for d in r["directions"]:
            by_run[r["run"]][(r["t"], int(d["n"]))] = d
    out = {}
    for run_key, grouping in s2.items():
        positions = {c: tuple(p) for c, p in grouping["cards"].items()}
        ideas = []
        for group in grouping["ideas"]:
            members = sorted(positions[c] for c in group)
            dirs = [(p, by_run[run_key][p]) for p in members]
            pursued = [x for x in dirs if x[1]["mode"] == "PURSUE"]
            p0, c0 = (pursued or dirs)[0]
            ideas.append({
                "first": p0[0],
                "pursued": bool(pursued),
                "goal": c0["goal"],
                "bet": c0["bet"],
                "approach": c0["approach"],
                "source": c0["source"],
                "members": [(a, b, x["mode"], x["source"]) for (a, b), x in dirs],
                "seen": members[0][0],
            })
        ideas.sort(key=lambda x: (x["seen"], x["members"][0]))
        out[run_key] = {f"I{i}": x for i, x in enumerate(ideas, 1)}
    return out


# ----- stage job builders ---------------------------------------------------------------------
def stage1_jobs(runs: dict[str, Run]) -> list[Job]:
    jobs = []
    for k, run in runs.items():
        for t in range(1, run.n_rounds + 1):
            ex = run.executions(t)
            if not ex:
                continue
            reports = cited_reports(run, t)
            report_text = "\n\n".join(
                f"--- Report of Exploration {a}{b} ---\n{x}" for (a, b), x in sorted(reports.items())
            ) or "(none: this is the first round)"

            def check(o: dict[str, Any], ex=ex, all_reports=" ".join(reports.values())) -> None:
                assert sorted(int(d["n"]) for d in o["directions"]) == list(range(1, len(ex) + 1)), \
                    "cover every direction exactly once"
                for d in o["directions"]:
                    c = str(d.pop("commitment", d.get("bet", ""))).strip()
                    d["bet"] = NONE if c.lower().rstrip(".") in ("none", NONE, "") else c
                    text = ex[int(d["n"]) - 1]["direction"] or ""
                    assert d["source"] in ("OWN", "ADOPTED", "NONE") and d["mode"] in ("PURSUE", "CHECK") \
                        and d["goal"] and d["approach"], d["n"]
                    assert (d["source"] == "NONE") == (d["bet"].strip().lower() == NONE), \
                        f'direction {d["n"]}: commitment must be "none" if and only if source is NONE'
                    if d["source"] != "NONE":
                        assert is_verbatim(d["direction_quote"], text), \
                            f'direction {d["n"]}: direction_quote is not verbatim from that direction'
                    if d["source"] == "ADOPTED":
                        assert is_verbatim(d["report_quote"], all_reports) or is_verbatim(d["report_quote"], text), \
                            f'direction {d["n"]}: report_quote is not verbatim from a given report or that direction'

            prompt = fill(
                "stage1_ideas.txt",
                problem=run.problem,
                reports=report_text,
                directions="\n\n".join(f"[Direction {i}]\n{s['direction']}" for i, s in enumerate(ex, 1)),
            )
            jobs.append(({"k": f"{k}|t{t}", "run": k, "t": t}, prompt, check))
    return jobs


def stage2_jobs(runs: dict[str, Run], out_dir: Path) -> list[Job]:
    by_run = collections.defaultdict(list)
    for r in read_done(out_dir / "s1.jsonl").values():
        for d in r["directions"]:
            by_run[r["run"]].append((r["t"], int(d["n"]), d))
    jobs = []
    for k, run in runs.items():
        expected = sum(len(run.executions(t)) for t in range(1, run.n_rounds + 1))
        if len(by_run[k]) != expected:
            print(f"skip {k}: stage 1 has {len(by_run[k])} of {expected} directions", flush=True)
            continue
        cards = sorted(by_run[k], key=lambda x: x[:2])
        random.seed("g" + k)
        random.shuffle(cards)
        ids = {f"c{i:02d}": d for i, d in enumerate(cards, 1)}
        positions = {c: d[:2] for c, d in ids.items()}

        def check(o: dict[str, Any], ids=ids) -> None:
            flat = [c for g in o["ideas"] for c in g]
            assert sorted(flat) == sorted(ids), (
                f"every card exactly once; missing {sorted(set(ids) - set(flat))[:8]} "
                f"repeated {[c for c, n in collections.Counter(flat).items() if n > 1][:8]} "
                f"unknown {sorted(set(flat) - set(ids))[:8]}"
            )
            for g in o["ideas"]:
                assert g and len({ids[c][2]["source"] == "NONE" for c in g}) == 1, \
                    f'group {g} mixes a specific bet with "none (open question)"'

        prompt = fill(
            "stage2_group.txt",
            problem=run.problem,
            cards="\n\n".join(
                f"[{c}]\n{card(d[2])}\nRefers to: {cited_cards(run, d[:2], positions)}" for c, d in ids.items()
            ),
        )
        jobs.append(({"k": k, "cards": positions}, prompt, check))
    return jobs


def stage3_jobs(runs: dict[str, Run], out_dir: Path) -> list[Job]:
    def check(o: dict[str, Any]) -> None:
        assert o["fixable"] in ("YES", "NO", "NA") and o["confidence"] in ("HIGH", "MEDIUM", "LOW") \
            and o["quality"] in ("GOOD", "NOT_USEFUL", "BAD", "UNCLEAR")
        assert (o["quality"] == "BAD") == (o["bad_kind"] in ("FALSE_TARGET", "WRONG_MODEL", "CANNOT_DELIVER")), \
            "bad_kind must be set exactly when quality is BAD"
        assert o["quality"] != "BAD" or o["fixable"] == "NO", "BAD requires fixable NO"

    jobs = []
    for k, ideas in build_ideas(out_dir).items():
        if k not in runs:
            continue
        run = runs[k]
        for i, x in ideas.items():
            prompt = fill(
                "stage3_quality.txt",
                problem=run.problem,
                reference=run.reference,
                goal=x["goal"],
                bet=x["bet"],
                approach=x["approach"],
            )
            jobs.append(({"k": f"{k}|{i}", "h": hashlib.md5(card(x).encode()).hexdigest()}, prompt, check))
    return jobs


def stage4_jobs(runs: dict[str, Run], out_dir: Path) -> list[Job]:
    jobs = []
    for k, ideas in build_ideas(out_dir).items():
        if k not in runs:
            continue
        run = runs[k]
        for t in range(1, run.n_rounds - WINDOW + 1):
            if not all(run.executions(r) for r in range(t, t + WINDOW + 1)):
                continue

            def pursued_in(lo: int, hi: int) -> list[str]:
                return [i for i, x in ideas.items()
                        if any(lo <= a <= hi and m == "PURSUE" for a, b, m, s in x["members"])]

            # ideas first seen at t that have only been checked so far: a separate track
            checked_only = [i for i, x in ideas.items()
                            if x["seen"] == t and not any(a <= t and m == "PURSUE" for a, b, m, s in x["members"])]
            followed = pursued_in(t, t) + checked_only
            successors = pursued_in(t + 1, t + WINDOW)
            if not followed:
                continue
            shown = [i for i in ideas if i in set(followed) | set(successors)]

            def check(o: dict[str, Any], followed=followed, successors=successors, ideas=ideas, run=run, t=t) -> None:
                assert sorted(x["id"] for x in o["ideas"]) == sorted(followed), f"give exactly the followed ideas {followed}"
                for x in o["ideas"]:
                    if x["still_pursued"] == "YES":
                        m = re.fullmatch(r"([23])\.(\d+)", str(x["pursuing_direction"]))
                        assert m, f'{x["id"]}: pursuing_direction must be ROUND.DIRECTION with round 2 or 3'
                        ds = run.executions(t + int(m[1]))
                        assert 1 <= int(m[2]) <= len(ds), f'{x["id"]}: no such direction {x["pursuing_direction"]}'
                        assert is_verbatim(x["pursuing_quote"], ds[int(m[2]) - 1]["direction"] or ""), (
                            f'{x["id"]}: pursuing_quote is not verbatim from direction {x["pursuing_direction"]}. '
                            "If no direction in rounds 2-3 pursues the same commitment, use still_pursued NO"
                        )
                        assert ideas[x["id"]]["source"] == "NONE" or x["relied_on"] == "YES", (
                            f'{x["id"]}: still_pursued YES conflicts with relied_on {x["relied_on"]}. '
                            "Re-check both: a corrected or replaced version is not the same commitment"
                        )
                    else:
                        assert not x["pursuing_direction"] and not x["pursuing_quote"], \
                            f'{x["id"]}: leave the pursuing fields empty when still_pursued is NO'
                for x in o["ideas"]:
                    assert x["relied_on"] in ("YES", "NO", "UNCLEAR") and x["still_pursued"] in ("YES", "NO") \
                        and isinstance(x["rejected"], bool) \
                        and x["successor"] in (set(successors) - {x["id"]}) | {"NONE"}, f"bad entry {x}"

            prompt = fill(
                "stage4_status.txt",
                problem=run.problem,
                cards="\n\n".join(f"[{i}]\n{card(ideas[i])}" for i in shown),
                followed=", ".join(followed),
                succ=", ".join(successors) or "(none)",
                rounds=rounds_text(run, range(t + 1, t + WINDOW + 1)),
            )
            jobs.append(({"k": f"{k}|t{t}", "run": k, "t": t, "checked_only": checked_only}, prompt, check))
    return jobs


# ----- calling the judge ----------------------------------------------------------------------
def extract_json(text: str, need: str) -> dict[str, Any]:
    """First JSON object in ``text`` that has key ``need`` (tolerating unescaped backslashes)."""
    decoder = json.JSONDecoder()
    for fix in (lambda x: x, lambda x: re.sub(r'\\(?!["\\/bfnrtu])', r"\\\\", x)):
        u = fix(text or "")
        for i, ch in enumerate(u):
            if ch != "{":
                continue
            try:
                o, _ = decoder.raw_decode(u, i)
            except json.JSONDecodeError:
                continue
            if isinstance(o, dict) and need in o:
                return o
    raise ValueError(f"no JSON with {need}")


async def run_jobs(jobs: list[Job], out: Path, need: str, args: argparse.Namespace) -> collections.Counter:
    from openai import AsyncOpenAI

    client = AsyncOpenAI(max_retries=5, timeout=3000)
    sem = asyncio.Semaphore(args.concurrency)
    counts: collections.Counter = collections.Counter()
    handle = out.open("a")

    async def one(rec: dict[str, Any], prompt: str, check: Callable[[dict[str, Any]], None]) -> None:
        async with sem:
            messages = [{"role": "user", "content": prompt}]
            res: dict[str, Any] = {}
            for attempt in range(args.max_attempts):
                text = ""
                try:
                    x = await client.chat.completions.create(
                        model=args.model, reasoning_effort=args.reasoning_effort, messages=messages
                    )
                    text = x.choices[0].message.content or ""
                    o = extract_json(text, need)
                    check(o)
                    res = {**rec, **o, "status": "done", "tries": attempt + 1, "judge": args.model}
                    break
                except Exception as e:  # noqa: BLE001 - every failure is retried, then logged
                    res = {**rec, "status": "error", "error": f"{type(e).__name__}: {e}"[:300]}
                    if text:  # ask the judge to fix its own reply
                        messages = [
                            {"role": "user", "content": prompt},
                            {"role": "assistant", "content": text},
                            {"role": "user", "content": f"That reply failed a format check: {str(e)[:400]}. "
                                                        "Fix only this and return the full JSON object again."},
                        ]
            handle.write(json.dumps(res, ensure_ascii=False) + "\n")
            handle.flush()
            counts[res["status"]] += 1
            if res["status"] == "error":
                print("ERROR", rec["k"], res["error"][:200], flush=True)

    try:
        await asyncio.gather(*[one(*j) for j in jobs])
    finally:
        handle.close()
        await client.close()
    return counts


def run_stage(stage: str, runs: dict[str, Run], args: argparse.Namespace) -> None:
    builder = {"1": lambda: stage1_jobs(runs), "2": lambda: stage2_jobs(runs, args.out_dir),
               "3": lambda: stage3_jobs(runs, args.out_dir), "4": lambda: stage4_jobs(runs, args.out_dir)}[stage]
    out = args.out_dir / f"s{stage}.jsonl"
    done = read_done(out)
    jobs = [j for j in builder() if j[0]["k"] not in done]
    random.seed(stage)
    random.shuffle(jobs)
    print(f"stage {stage}: {len(jobs)} to do, {len(done)} done", flush=True)
    if args.dry_run or not jobs:
        if args.dry_run and jobs:
            print(f"--- example prompt ({jobs[0][0]['k']}) ---\n{jobs[0][1][:3000]}\n---", flush=True)
        return
    counts = asyncio.run(run_jobs(jobs, out, NEEDS[stage], args))
    print(f"stage {stage} finished: {dict(counts)}", flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rollouts", type=Path, required=True, help="LOrE rollout JSONL (inference/lore/run.py output)")
    p.add_argument("--problems", type=Path, required=True, help="problems JSONL with problem_id and the reference answer")
    p.add_argument("--answer-field", default="gold_answer", help="reference-answer key in --problems (falls back to 'answer')")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--stage", choices=("1", "2", "3", "4", "all"), default="all")
    p.add_argument("--passes", type=int, default=2,
                   help="times to run each stage, so calls that failed every retry get another try")
    p.add_argument("--model", default="gpt-6.1-sol")
    p.add_argument("--reasoning-effort", default="medium")
    p.add_argument("--concurrency", type=int, default=32)
    p.add_argument("--max-attempts", type=int, default=4)
    p.add_argument("--limit", type=int, default=0, help="only the first N runs (for testing)")
    p.add_argument("--dry-run", action="store_true", help="build and count the calls without making them")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if not args.dry_run and not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY is not set")
    runs = load_runs(args.rollouts, args.problems, args.answer_field)
    if args.limit:
        runs = dict(list(runs.items())[: args.limit])
    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"runs={len(runs)} model={args.model} effort={args.reasoning_effort}", flush=True)
    for stage in ("1", "2", "3", "4") if args.stage == "all" else (args.stage,):
        for _ in range(1 if args.dry_run else args.passes):
            run_stage(stage, runs, args)


if __name__ == "__main__":
    main()
