# Synthetic Midtraining Data Pipeline

This package implements the three-stage synthetic exploration data pipeline described in Section 4.1 and Appendix B of the paper. It produces supervised midtraining (SFT) demonstrations for all three LOrE roles — **orchestration**, **execution**, and **final-answer generation** — while discarding raw direction-proposer chains of thought and synthesizing clean, forward-looking orchestration reasoning.

It only requires the lightweight vLLM / API environment (`pip install -r requirements.txt`) and does not depend on the training stack.

## Pipeline Overview

For each input problem (with a grading rubric and optional reference solution), the pipeline executes an online multi-turn exploration loop followed by offline CoT synthesis and canonical SFT assembly:

1. **Problem & Rubric Validation (`phases/f0.py`, teacher-only):** Validates each problem and rubric and converts valid rubrics into explicit solution obligations. Ordinary direction proposal and execution never see these obligations.
2. **Stage 1 — Propose & Screen Directions (`phases/f1.py`, `phases/f2.py`, `phases/guided.py`):**
   - `F1` assesses the visible exploration context and proposes up to 5 candidate directions (`explore`, `develop`, or `verify`). Proposer CoTs are discarded.
   - `F2` critiques, passes/fails, and ranks all candidates for non-redundancy and expected utility, selecting up to 3 directions for execution.
   - When needed after ordinary exploration rounds, guided continuation (`guided.py`) injects one missing obligation as a natural standalone direction while keeping sibling candidates unprivileged.
3. **Stage 2 — Execute Directions & Assess Completion (`phases/f3.py`, `phases/f4.py`, `phases/f5.py`, `phases/final_answer.py`):**
   - `F3` executes each selected direction independently and concurrently.
   - `F4` reviews execution faithfulness, flaws, contribution, and post-execution redundancy, summarizing retained findings into the exploration context and retrying executor-caused failures once.
   - `F5` (teacher-only) audits rubric coverage and decides whether exploration can terminate.
   - `final_answer.py` generates a standalone final answer from the accumulated context and scores it against the rubric.
4. **Stage 3 — Synthesize Orchestration Reasoning & Assemble SFT Dataset (`synthesis.py`, `assemble.py`, `build_sft.py`):**
   - For accepted trajectories, synthesizes forward-looking orchestration CoTs (one stocktake + sequential deliberation over both selected and rejected candidates) and termination CoTs without exposing original proposer CoTs or future-round outcomes.
   - `build_sft.py` filters trajectories by normalized rubric score (default `>= 0.75`), joins retained execution summaries, enforces sequence length limits (`65,536` tokens), and writes chat-format SFT JSONL alongside a `.manifest.json`.

The canonical user-turn renderers in [`rendering.py`](rendering.py) and trigger prompts in [`prompts/`](prompts/) are imported directly by [`inference/lore/prompts.py`](../inference/lore/prompts.py) and [`training/meta_reason_rl/`](../training/meta_reason_rl/), ensuring byte-for-byte parity between midtraining, RL, and inference.

## Model Routing

Each logical phase is mapped in `config.json` via `phase_routes` to a named route (`openai` Responses API or `deepseek` OpenAI-compatible vLLM chat-completions endpoint). See [`example_config.json`](example_config.json) for the default routing and [`pilot_config.json`](pilot_config.json) for small-scale testing.

## Usage

### 1. Input Format

Prepare a JSONL file where each line has:

```json
{"problem_id": "p1", "problem": "...", "rubric": "...", "reference_answer": "..."}
```

### 2. Run Trajectory Collection

Start your local vLLM server for the open-weight execution/synthesis route, export `OPENAI_API_KEY` for API routes, and run:

```bash
python -m synthetic.run \
    --config synthetic/example_config.json \
    --input /path/to/problems.jsonl
```

All phase records are written to append-only content-hashed logs (`PHASE/records.jsonl`), so interrupted runs can be safely resumed with `--resume`. Inspect token/cost/yield telemetry with:

```bash
python -m synthetic.report_metrics outputs/synthetic/example_run
```

### 3. Assemble the SFT Corpus

```bash
python -m synthetic.build_sft \
    outputs/synthetic/example_run \
    --output outputs/synthetic/lore_sft.jsonl \
    --min-score 0.75 \
    --allow-incomplete \
    --tokenizer Qwen/Qwen3.5-9B
```

## Offline Unit Tests

```bash
python -m unittest discover -s synthetic/tests -v
```
