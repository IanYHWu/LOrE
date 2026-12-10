# LOrE Inference and Evaluation

This folder contains inference code for **LOrE** (`inference/lore/`) along with evaluation judges and prompts (`inference/judges/`) for the five benchmarks evaluated in the paper:

- **TCSBench**
- **ArxivMath** (ArxivMath-0626)
- **IMO-ProofBench**
- **FrontierScience Olympiad**
- **HLE-Diamond** (text-only reasoning partition, $n = 347$)

Running anything in `inference/` only requires the lightweight vLLM / API environment (`pip install -r requirements.txt`).

---

## 1. Preparing Evaluation Benchmarks

Use `inference.cot.prepare_benchmarks` to export standardized JSONL inputs for each of the five benchmarks:

```bash
python -m inference.cot.prepare_benchmarks --benchmark tcsbench --hf-repo HerrHruby/TCSBench-2026 --out data/tcsbench.jsonl
python -m inference.cot.prepare_benchmarks --benchmark arxivmath --out data/arxivmath.jsonl
python -m inference.cot.prepare_benchmarks --benchmark imo_proofbench --hf-repo <IMO_PROOFBENCH_HF_REPO> --out data/imo_proofbench.jsonl
python -m inference.cot.prepare_benchmarks --benchmark frontierscience_olympiad --strip-fs-suffix --out data/fs_olympiad.jsonl
python -m inference.cot.prepare_benchmarks --benchmark hle_diamond --hf-repo <HLE_HF_REPO> --out data/hle_diamond.jsonl
```

> **Note for FrontierScience Olympiad:** pass `--strip-fs-suffix` when running LOrE so the baked-in `"FINAL ANSWER"` suffix does not override the executor's `<summary>` format (omit it for direct single-shot CoT).

---

## 2. Running LOrE Inference (`inference/lore/`)

### Dual-Model LOrE (Orchestrator + Frozen Executor)

This is the main evaluation setup for `LOrE-RL-9B` / `LOrE-RL-27B` paired with the frozen `LOrE-MidT` executor:

```bash
python -m inference.lore.run_dual \
    --mr-model /path/to/LOrE-RL-9B --mr-gpus 0,1,2,3 --mr-tp 4 --mr-speculative-k 1 \
    --e-model  /path/to/LOrE-MidT-9B --e-gpus 4,5,6,7 --e-tp 4 --e-speculative-k 1 \
    --prompt-set lore --e-prompt-set same --language-model-only \
    --max-layers 12 --max-directions-per-layer 5 --n-samples-per-problem 3 \
    --mr-max-model-len 200000 --e-max-model-len 200000 \
    --mr-max-tokens 32768 --e-max-tokens 92160 --final-max-tokens 65536 \
    --problems data/tcsbench.jsonl --out outputs/lore_tcsbench.jsonl --resume
```

- **Served / hybrid executor:** instead of (or in addition to) `--e-model`, serve the executor externally with [`training/scripts/serve_executor.sh`](../training/scripts/serve_executor.sh) and pass `--e-endpoint http://<host>:8000 --e-endpoint-model <served-name>`. When both `--e-model` and `--e-endpoint` are supplied, `RouterEBackend` load-balances across them automatically (`--e-router-policy least_outstanding`).
- **Untrained base models in the LOrE harness (Section 3.3, Table 1):** pass `--prompt-set base --e-prompt-set same`.
- **Single-model LOrE (same checkpoint for orchestrator and executor):**
  ```bash
  python -m inference.lore.run \
      --model /path/to/LOrE-MidT-9B --tp 4 --prompt-set lore --language-model-only \
      --speculative-config '{"method":"qwen3_5_mtp","num_speculative_tokens":1}' \
      --max-layers 12 --max-directions-per-layer 5 --n-samples-per-problem 3 \
      --problems data/tcsbench.jsonl --out outputs/lore_midt_tcsbench.jsonl --resume
  ```
- **Extending depth or computing depth curves (Figure 7):**
  - Continue trajectories that hit `--max-layers` to a deeper cap with `run_dual --resume-from outputs/lore_tcsbench.jsonl --new-max-layers 16`.
  - Force final-answer generation at intermediate exploration depths (`0,2,4,6,8,10,12`) without re-running exploration:
    ```bash
    python -m inference.lore.force_fa_depths \
        --traj outputs/lore_tcsbench.jsonl \
        --out outputs/lore_tcsbench_depths.jsonl \
        --model /path/to/LOrE-RL-9B --tp 4 --language-model-only \
        --prompt-set lore --depths 0,2,4,6,8,10,12 --carry-forward-terminal
    ```

---

## 3. Inference Optimizations

LOrE trajectories fan out up to $K = 5$ long executor generations per turn across many turns. Several systems optimizations in this codebase keep inference throughput high without altering the output distribution:

1. **Qwen3.5 Multi-Token Prediction (MTP) speculative decoding:**
   - Pass `--mr-speculative-k <k>` / `--e-speculative-k <k>` in `run_dual.py` (or `--speculative-config '{"method":"qwen3_5_mtp","num_speculative_tokens":k}'` in `run.py`) to draft tokens with the checkpoint's bundled Qwen3.5 MTP head while verifying against the target model (exact lossless sampling).
   - If a midtrained SFT checkpoint dropped its `mtp.*` tensors, serve it through [`training/scripts/serve_executor.sh`](../training/scripts/serve_executor.sh) with `E_MTP_SOURCE=base` and `MTP_MODEL_PATH=/path/to/Qwen3.5-9B`. The helper patch in [`training/scripts/vllm_compat/sitecustomize.py`](../training/scripts/vllm_compat/sitecustomize.py) grafts the base model's MTP drafter cleanly onto the fine-tuned target weights.
2. **Automatic prefix caching across parallel fan-out and turns:**
   - vLLM prefix caching (`enable_prefix_caching=True`) is enabled by default. Within every exploration turn, all $K$ parallel executor prompts share the exact same `[problem + frontier]` prefix, and each subsequent turn extends that frontier—so prefill KV states are computed once and reused across sibling directions and turns.
3. **Full async concurrency and continuous batching:**
   - [`inference/lore/orchestrator.py`](lore/orchestrator.py) dispatches all `(problem, sample)` trajectories concurrently (`--max-concurrency`) and fans out all $K$ directions within each layer via `asyncio.gather`, feeding a single continuously-batched vLLM scheduler rather than running layer-by-layer synchronous barriers across problems.
4. **Disjoint GPU placement and adaptive local+remote executor routing:**
   - In `run_dual.py`, `--mr-gpus` and `--e-gpus` pin the orchestrator and executor engines to disjoint GPUs via `CUDA_VISIBLE_DEVICES` at subprocess spawn with no contention. For larger runs, combining a local `--e-model` with one or more external `--e-endpoint` vLLM servers uses `RouterEBackend` (`least_outstanding` in [`inference/lore/e_backends.py`](lore/e_backends.py)), which dispatches to whichever backend has the fewest in-flight requests and automatically adapts to heterogeneous throughput.
5. **Dense data-parallel load balancing for served executors:**
   - Serving a 9B executor with `TP=1, DP=8` (`serve_executor.sh`) runs 8 independent single-GPU replicas behind one endpoint. Stock vLLM 0.20.1 only publishes DP load-balancing counts for MoE models (`DPEngineCoreProc`), causing dense replicas to pile onto rank 0. [`training/scripts/vllm_compat/dense_dp_lb.py`](../training/scripts/vllm_compat/dense_dp_lb.py) patches dense `EngineCoreProc` instances to publish `(running, waiting)` counts after every step so requests spread evenly across all replicas.
6. **Qwen3.5 hybrid KV-cache alignment and text-only loading:**
   - Qwen3.5 combines linear-attention (Mamba) and full-attention layers. Leaving `mamba_cache_mode` and `mamba_block_size` unset (`None`) lets vLLM unify the hybrid KV-cache page sizes automatically, and `--language-model-only` (or `--limit-mm-per-prompt '{"image":0,"video":0}'`) skips loading the unused vision tower on text-only SFT checkpoints.
7. **Zero-re-exploration depth curves (`force_fa_depths.py`):**
   - Computing test-time scaling curves over depths $d \in \{0, 2, 4, \dots, T\}$ truncates the saved `frontier_text` of existing trajectories and runs only the final-answer step (carrying forward trajectories that naturally terminated earlier via `--carry-forward-terminal`), avoiding redundant exploration passes.

---

## 4. Evaluation (`inference/judges/`)

All harnesses emit the same rollout JSONL schema (`finals[depth]`), so the same harness-agnostic judges grade every run identically. See [`inference/judges/README.md`](judges/README.md) for the benchmark judge table, prompts, and CLI commands.

---

## 5. Additional Baselines

For reproducing the paper's comparisons, this folder also includes inference scripts for:

- **Single-shot CoT** (`inference/cot/run_cot.py`) — standard direct generation with vLLM data/tensor parallelism.
- **Reasoning Cache (RC)** (`inference/rc/run.py`; see [`inference/rc/README.md`](rc/README.md)) — sequential iterative summarization baseline.
- **Recursive Self-Aggregation (RSA)** (`inference/rsa/run.py`) — population-based iterative aggregation baseline.
