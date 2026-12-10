#!/usr/bin/env python3
"""Force the final-answer step at a set of intermediate exploration DEPTHS, by
reconstructing the frontier-at-depth from an existing trajectory's saved
frontier_text (truncate to layers 1..d). Reuses the *same* explorations that were
already evaluated, so the depth curve is consistent with the depth-0 / full
endpoints. Generates only FA steps (no re-exploration).

Availability ("not terminated yet at step d"): a FA at depth d is only emitted
when d <= the trajectory's n_layers_completed (deeper depths are skipped per
trajectory). ``--min-depth`` is a coarse trajectory filter (drop trajectories
shallower than this); it defaults to min(--depths) so every trajectory that
reached at least the shallowest requested depth is included.

Dual-model eval: FA runs on the orchestrator/FA policy only (no executor E needed), so
point ``--model`` at the merged RL policy (the same model as run_dual's --mr-model).
Composes with the extend flow: run ``inference.lore.run_dual --resume-from`` first to
deepen to N layers, then force FA at intermediate depths on the extended rollout.

With ``--carry-forward-terminal``, a trajectory which naturally stopped before a
requested budget contributes its terminal answer unchanged at every larger
budget.  This turns the output into a fixed-cohort "up to depth d" curve: easy
problems which stop early remain in the denominator instead of disappearing
from deeper points.  Records which hit the old layer cap must first be extended
to the largest requested depth; they are never carried forward from a cap.

Output: one line per trajectory with finals={str(d): {final_raw,...}} — the schema
``inference.judges.judge_tcsbench`` consumes (yields ("forced", d, final_raw) per key),
and which ``inference.judges.judge_imo_gemini --all-depths`` grades per depth for IMO.
"""
import argparse, asyncio, hashlib, json, re, sys, time
from pathlib import Path
from inference.engine import AsyncVLLM, VLLMEngineConfig
from inference.lore.prompts import (render_user_fa as _lore_fa,
                                    FA_TRIGGER as _LORE_TRIG, NO_PREV as _LORE_NOPREV)
from vllm import SamplingParams

LAYER_HEAD = re.compile(r"(?m)^Layer (\d+):")
FA_SUFFIX = ""


def frontier_at_depth(ft, d, no_prev, base=0):
    """Frontier text keeping the first d layers (d=0 -> empty placeholder).

    ``base`` is the numbering of the first layer header (``Layer 0:`` in LOrE).
    Keeping ``d`` layers therefore cuts at the header numbered ``base + d``.
    """
    if d <= 0 or not ft:
        return no_prev
    for m in LAYER_HEAD.finditer(ft):
        if int(m.group(1)) == base + d:
            return ft[:m.start()].rstrip()
    return ft.rstrip()   # d >= max layer present -> whole frontier


async def amain(a):
    global FA_SUFFIX
    FA_SUFFIX = open(a.fa_suffix_file).read().strip() if a.fa_suffix_file else ""
    if FA_SUFFIX:
        print(f"[force-fa] FA trigger suffix: {FA_SUFFIX!r}", flush=True)
    if a.prompt_set == "base":
        from inference.lore.prompts_base import (render_user_fa as _fa,
                                                 FA_TRIGGER as _TRIG, NO_PREV as _NOPREV)
        _base = 0
    else:
        _fa, _TRIG, _NOPREV, _base = _lore_fa, _LORE_TRIG, _LORE_NOPREV, 0
    print(f"[prompts] FA rendered with {_fa.__module__} (layer base {_base})", flush=True)
    # "nat" = each trajectory's own n_layers_completed, i.e. re-answer from the
    # full frontier it actually built. Used to re-draw a final answer under a
    # different token budget without regenerating any exploration.
    depths = [None if x.strip().lower() == "nat" else int(x)
              for x in a.depths.split(",")]
    numeric = [d for d in depths if d is not None]
    # Default: include any trajectory that reached at least the shallowest
    # requested depth (per-depth availability still gates deeper FAs below).
    # With only "nat" requested there is no floor -- every trajectory qualifies.
    if a.min_depth is not None:
        min_depth = a.min_depth
    else:
        min_depth = min(numeric) if numeric else 0
    rows = [json.loads(l) for l in open(a.traj) if l.strip()]
    # Resume: results already flushed to the partial file are not regenerated.
    partial = Path(a.out + ".partial")
    results = {}
    if partial.exists():
        for l in partial.open():
            try:
                r = json.loads(l)
            except json.JSONDecodeError:
                continue   # a torn last line from a killed run
            results.setdefault((r["problem_id"], r["sample_idx"]), {})[str(r["depth"])] = {
                "final_raw": r["final_raw"]}
    jobs = []   # (pid, sample_idx, depth, problem, frontier_text_at_d)
    carry = {}  # (pid, sample_idx) -> (natural depth, raw final, target depths)
    for t in rows:
        nat = t.get("n_layers_completed", 0)
        if nat < min_depth:
            continue
        ft = t.get("frontier_text") or ""
        prob = t.get("problem") or ""
        seen = set()
        carry_targets = []
        for d in depths:
            dd = nat if d is None else d
            # Deduplicate: "nat" can coincide with a numeric depth, and both
            # would write the same finals key, silently paying twice for one.
            if dd in seen:
                continue
            # Deeper than the trajectory went: never forced. With
            # --carry-forward-terminal a natural stop keeps its answer there.
            if dd > nat:
                seen.add(dd)
                if (a.carry_forward_terminal
                        and t.get("termination_reason") != "max_layers"):
                    carry_targets.append(dd)
                continue
            # Budget-curve mode: at budget d a trajectory that stopped at depth
            # <= d keeps its own natural answer, so only d < nat needs forcing.
            if a.only_bound and d is not None and dd >= nat:
                continue
            if str(dd) in results.get((t.get("problem_id"), t.get("sample_idx", 0)), {}):
                seen.add(dd)
                continue
            seen.add(dd)
            jobs.append((t.get("problem_id"), t.get("sample_idx", 0), dd, prob,
                         frontier_at_depth(ft, dd, _NOPREV, _base)))
        if carry_targets:
            finals = t.get("finals") or {}
            raw = None
            if finals:
                deepest = max(finals, key=lambda value: int(value))
                final = finals[deepest]
                raw = (final.get("final_raw") or final.get("final_answer")
                       if isinstance(final, dict) else None)
            carry[(t.get("problem_id"), t.get("sample_idx", 0))] = (
                nat, raw, carry_targets
            )
    shown = ["nat" if d is None else d for d in depths]
    print(f"[force-fa] {len(rows)} trajs -> {len(jobs)} FA jobs "
          f"(min_depth={min_depth}, depths={shown}, only_bound={a.only_bound}, "
          f"resumed={sum(len(v) for v in results.values())})", flush=True)

    extra_kwargs = {}
    if a.language_model_only:
        extra_kwargs["language_model_only"] = True
    if a.limit_mm_per_prompt:
        extra_kwargs["limit_mm_per_prompt"] = json.loads(a.limit_mm_per_prompt)
    if a.speculative_k > 0:
        # Draft with the checkpoint's own Qwen3.5 MTP head; verification keeps
        # samples distributed exactly as the target model's.
        extra_kwargs["speculative_config"] = {"method": "qwen3_5_mtp",
                                              "num_speculative_tokens": a.speculative_k}
    if a.max_num_batched_tokens > 0:
        extra_kwargs["max_num_batched_tokens"] = a.max_num_batched_tokens
    if a.max_num_seqs > 0:
        extra_kwargs["max_num_seqs"] = a.max_num_seqs
    eng = AsyncVLLM(VLLMEngineConfig(
        model=a.model, tensor_parallel_size=a.tp, max_model_len=a.max_model_len,
        gpu_memory_utilization=a.gpu_memory_utilization, enable_prefix_caching=True,
        # vLLM-auto mamba settings (engine.py defaults align/1024 break the
        # hybrid KV-cache page-size unification); matches inference.lore.run.
        mamba_cache_mode=None, mamba_block_size=None,
        extra_engine_kwargs=extra_kwargs))
    print("[force-fa] engine ready", flush=True)
    sp = SamplingParams(temperature=a.temperature, top_p=a.top_p,
                        max_tokens=a.max_tokens, skip_special_tokens=False, seed=0)
    sem = asyncio.Semaphore(a.concurrency)

    async def one(pid, si, d, prob, ft):
        user = _fa(prob, ft, _TRIG + (" " + FA_SUFFIX if FA_SUFFIX else ""))
        prompt = eng.format_chat([{"role": "user", "content": user}])
        params = sp
        if a.per_request_seed:
            # Depth 0 gives every sample of a problem the same prompt (empty
            # frontier); a shared seed would then return the same answer N times.
            h = hashlib.sha256(f"{pid}|{si}|{d}".encode()).hexdigest()
            params = SamplingParams(temperature=a.temperature, top_p=a.top_p,
                                    max_tokens=a.max_tokens, skip_special_tokens=False,
                                    seed=int(h[:8], 16))
        async with sem:
            raw = await eng.generate(prompt, params)
        return (pid, si, d, raw)

    t0 = time.perf_counter()
    done = 0
    coros = [one(*j) for j in jobs]
    pf = partial.open("a")
    for fut in asyncio.as_completed(coros):
        pid, si, d, raw = await fut
        results.setdefault((pid, si), {})[str(d)] = {"final_raw": raw}
        pf.write(json.dumps({"problem_id": pid, "sample_idx": si, "depth": d,
                             "final_raw": raw}, ensure_ascii=False) + "\n")
        pf.flush()
        done += 1
        if done % 25 == 0:
            print(f"[force-fa] {done}/{len(jobs)}  ({time.perf_counter()-t0:.0f}s)", flush=True)

    pf.close()
    # A natural stop is part of the policy.  At a larger exploration budget the
    # trajectory would still have stopped at ``nat``, so retain its answer in
    # every later budget cell.  Prefer the freshly sampled FA at ``nat`` when
    # that depth was explicitly requested; otherwise reuse the original
    # terminal FA saved in the source trajectory.
    for key, (nat, original_raw, targets) in carry.items():
        source = results.get(key, {}).get(str(nat))
        raw = source.get("final_raw") if source else original_raw
        for target in targets:
            results.setdefault(key, {})[str(target)] = {
                "final_raw": raw,
                "carried_from_depth": nat,
            }

    tmp = a.out + ".tmp"
    with open(tmp, "w") as f:
        for (pid, si), finals in results.items():
            f.write(json.dumps({"problem_id": pid, "sample_idx": si, "finals": finals},
                               ensure_ascii=False) + "\n")
    Path(tmp).replace(a.out)
    print(f"[force-fa] wrote {len(results)} trajs -> {a.out} in {time.perf_counter()-t0:.0f}s", flush=True)
    await eng.shutdown()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traj", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--prompt-set", choices=("lore", "base"), default="lore",
                    help="Prompt layer for final-answer rendering ('lore' for midtrained/RL "
                         "models, 'base' for untrained base models).")
    ap.add_argument("--depths", default="2,4,6",
                    help="Comma-separated depths, or the token 'nat' meaning "
                         "each trajectory's own completed depth (re-answer from "
                         "its full frontier). Depths beyond a trajectory's own "
                         "are skipped for that trajectory.")
    ap.add_argument("--min-depth", type=int, default=None,
                    help="Coarse filter: skip trajectories shallower than this many "
                         "layers (per-depth availability still gates deeper FAs). "
                         "Default: min(--depths).")
    ap.add_argument(
        "--carry-forward-terminal",
        action="store_true",
        default=False,
        help="For fixed-cohort budget curves, copy a naturally terminated "
             "trajectory's terminal FA into requested depths greater than its "
             "completed depth. max_layers records are never carried; extend "
             "them to the largest requested depth first.",
    )
    ap.add_argument("--model", required=True)
    ap.add_argument("--tp", type=int, default=8)
    ap.add_argument("--max-model-len", type=int, default=98304)
    ap.add_argument("--max-tokens", type=int, default=90000)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--per-request-seed", action="store_true", default=False,
                    help="Seed each request from (problem_id, sample_idx, depth) instead "
                         "of a shared seed 0. Needed when samples share a prompt, e.g. depth 0.")
    ap.add_argument("--concurrency", type=int, default=64)
    ap.add_argument("--language-model-only", action="store_true", default=False,
                    help="Serve only the text tower. The SFT export saves no "
                         "visual.* weights, so without this vLLM aborts on "
                         "missing weights before the first prefill.")
    ap.add_argument("--only-bound", action="store_true", default=False,
                    help="Force only depths strictly below the trajectory's own "
                         "n_layers_completed (the budget-curve convention: shallower "
                         "trajectories keep their natural answer).")
    ap.add_argument("--speculative-k", type=int, default=0,
                    help="MTP speculative tokens per step (0 disables).")
    ap.add_argument("--max-num-batched-tokens", type=int, default=0)
    ap.add_argument("--max-num-seqs", type=int, default=0)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.92)
    ap.add_argument("--fa-suffix-file", default=None,
                    help="Off-protocol ablations only: a file whose text is appended (one space) to the FA trigger.")
    ap.add_argument("--limit-mm-per-prompt", default=None,
                    help="JSON dict capping multimodal inputs, e.g. "
                         "'{\"image\":0,\"video\":0}'. REQUIRED to serve the condgen "
                         "(Qwen3_5ForConditionalGeneration) v3 checkpoints text-only.")
    asyncio.run(amain(ap.parse_args()))


if __name__ == "__main__":
    main()
