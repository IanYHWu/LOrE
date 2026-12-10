# Analysis Code (Sections 3 and 6)

This folder contains the analysis scripts for Section 3 (and Appendices C, D, and E) and the idea-level analysis of Section 6 of the paper:

1. **[`directions/`](directions/)** — **Direction-level exploration analysis (Sections 3.1–3.2, Figures 2(a), 3, 6, Appendix D):**
   Segments CoT trajectories and harness execution traces into equal-token segments (eight octiles by default, `--num-segments`; 768-token continuity overlap) and annotates high-level reasoning directions in two passes per segment: pass 1 lists the segment's directions without roles, then pass 2 labels each listed direction `new_approach`, `continuation` or `verification` (asking, in order: is it checking earlier work, does it bring in an idea not in any earlier direction, otherwise continuation). Splitting the passes stops the intended role from changing how finely the work is split. The share of directions that are new approaches is then tracked over depth. Prompts: [`directions/octile_prompts.py`](directions/octile_prompts.py). For LOrE runs the directions are explicit (each round the orchestrator hands every executor one direction brief), so `lore_direction_roles.py` skips pass 1 and labels each brief directly with pass 2, round by round, using the same role definitions and decision rule; `summarize_lore_direction_roles.py` gives role shares by round and by relative position, split by outcome.
2. **[`entropy/`](entropy/)** — **Token-level entropy & context-omission contraction analysis (Section 3.1, Figures 2(b)–(c), Figure 17, Appendix C):**
   - `score_cot.py`, `fixed_window_analysis.py`, `summarize_cot.py`, `plot_cot.py`: teacher-forces saved reasoning traces through the generating checkpoint to compute exact full-vocabulary predictive entropy and realized-token surprisal in 1,024-token windows (Figure 2(b)).
   - `prediction_gain.py`, `block_scoring.py`, `block_data.py`, `summarize_prediction_gain.py`, `analyze_prediction_gain.py`, `analyze_target_depth.py`, `plot_prediction_gain_k.py`: partitions CoTs into 4,096-token blocks and measures the entropy and NLL penalty ($\Delta H^{\text{recent}}_t(g)$, $\Delta H^{\text{early}}_t(g)$) of omitting either the $g$ immediately preceding blocks or the $g$ earliest blocks (Figure 2(c) & Figure 17).
3. **[`behavior/`](behavior/)** — **Orchestration behavior audit (Section 3.3, Table 1, Figure 8, Appendix E):**
   Audits orchestrator CoTs and proposed directions in the LOrE harness to measure substantive problem-solving (`Solve`), back-generation of already-completed work (`Back-Gen`), and direction redundancy across prior rounds and same-round siblings (`Red`).
4. **[`ideas/`](ideas/)** — **Idea-level analysis of orchestrator directions (Section 6; do runs leave bad ideas, and what replaces them):**
   Four LLM-judge stages over LOrE harness rollouts ([`ideas/prompts/`](ideas/prompts/)): (1) describe the idea behind every executor direction (goal, *commitment* = the specific claim it relies on, approach; OWN/ADOPTED/NONE; PURSUE/CHECK), with code-checked verbatim quotes; (2) group each run's descriptions, shuffled and without rounds or results, into ideas; (3) rate each idea against the reference answer, blind to its origin and outcome (GOOD / BAD / UNCLEAR / NOT_USEFUL); (4) for each idea pursued in round t, read the next three rounds (no reference, no quality) and say whether it is still pursued, still relied on, rejected, and which idea took over its job. An idea is *left* when it is neither pursued nor relied on after three rounds. `analyze.py` gives leaving rates by idea quality and round and the three-panel figure data on a fixed cohort of runs with ≥10 rounds (problem-bootstrap CIs); `plot.py` draws the figure.

All analyses run in the lightweight root environment (`pip install -r requirements.txt`); only `score_cot.py` and `prediction_gain.py` require a GPU to run teacher-forced forward passes through the checkpoint.

## Quick Commands

### Direction-Level Octile Analysis

```bash
# Annotate standard CoT traces across 8 token octiles (two calls per segment)
OPENAI_API_KEY=... python -m analysis.directions.octile_extract \
    --cot-parquet /path/to/full_cot.parquet \
    --prefix-parquet /path/to/prefixes.parquet \
    --num-traces 32 \
    --output-dir outputs/analysis/cot_octiles \
    --model gpt-6.1-sol --reasoning-effort medium --overlap-tokens 768 --num-segments 8

python -m analysis.directions.summarize_octile_moves \
    --input-dir outputs/analysis/cot_octiles

# Annotate LOrE harness execution traces across 8 octiles
OPENAI_API_KEY=... python -m analysis.directions.scaffold_octile_extract \
    --data-dir /path/to/lore_trajectories_dir \
    --base-selection-manifest outputs/analysis/cot_octiles/selection_manifest.json \
    --num-traces 32 \
    --output-dir outputs/analysis/lore_octiles \
    --model gpt-6.1-sol --reasoning-effort medium --overlap-tokens 768 --num-segments 8

python -m analysis.directions.compare_scaffold_octiles \
    --base-dir outputs/analysis/cot_octiles \
    --scaffold-dir outputs/analysis/lore_octiles

# Label the orchestrator's own directions in LOrE runs (pass 2 only, one call per round).
# One run per problem (--sample-idx, default 0); --scores adds correct/incorrect splits.
OPENAI_API_KEY=... python -m analysis.directions.lore_direction_roles \
    --rollouts /path/to/lore_rollouts.jsonl \
    --scores /path/to/judgments.jsonl \
    --output-dir outputs/analysis/lore_direction_roles \
    --model gpt-6.1-sol --reasoning-effort medium

python -m analysis.directions.summarize_lore_direction_roles \
    --input-dir outputs/analysis/lore_direction_roles
```

### Idea-Level Analysis (Section 6: leaving bad ideas)

```bash
# Four judge stages over a LOrE rollout JSONL (inference/lore/run.py output); resumable.
# --problems must carry each problem_id's reference answer (field gold_answer, or set --answer-field).
OPENAI_API_KEY=... python -m analysis.ideas.pipeline \
    --rollouts /path/to/lore_rollouts.jsonl \
    --problems /path/to/problems.jsonl \
    --out-dir outputs/analysis/ideas \
    --model gpt-6.1-sol --reasoning-effort medium

# Leaving rates and figure data (cohort: runs with >= 10 rounds) -> analysis.json, report.md
python -m analysis.ideas.analyze --annotations outputs/analysis/ideas
python -m analysis.ideas.plot \
    --analysis outputs/analysis/ideas/analysis.json \
    --out outputs/analysis/ideas/ideas_figure
```

### Entropy & Block-Omission Contraction Analysis

```bash
# Within-CoT next-token predictive entropy (Figure 2b)
python -m analysis.entropy.score_cot \
    --model Qwen/Qwen3.5-9B \
    --parquet /path/to/full_cot.parquet \
    --ids-file /path/to/ids.txt \
    --out-dir outputs/analysis/cot_entropy

# Aggregate 1,024-token fixed-window entropy/NLL curves
# (--manifest expects a JSON list of {"id", "problem_id", "sample_idx", "length_bucket", "correct"} rows)
python -m analysis.entropy.fixed_window_analysis --help

# 4,096-token block omission entropy / NLL penalty (Figure 2c, Figure 17)
python -m analysis.entropy.prediction_gain --help
python -m analysis.entropy.summarize_prediction_gain --help
python -m analysis.entropy.plot_prediction_gain_k --help
```

### Orchestration Behavior Audit (`Solve`, `Back-Gen`, `Red`)

```bash
OPENAI_API_KEY=... python -m analysis.behavior.analyze_pathologies \
    --dataset /path/to/lore_trajectories_dir \
    --out-dir outputs/analysis/pathologies \
    --sample-size 64 --model gpt-5.6-sol --reasoning-effort medium \
    --passes mr_solving,mr_repetition

python -m analysis.behavior.summarize_pathologies \
    --dir outputs/analysis/pathologies
```
