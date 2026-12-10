# LOrE Training

This folder contains all training code for **LOrE**, built on top of our frozen [`IanYHWu/miles`](https://github.com/IanYHWu/miles) submodule (pinned at commit `80a407b98a` in [`training/miles`](miles)):

- **Midtraining (SFT)** ([`sft/`](sft/)): Supervised fine-tuning of Qwen3.5-9B / Qwen3.6-27B on synthetic orchestration, execution, and final-answer trajectories.
- **LOrE Multi-Turn RL** ([`meta_reason_rl/`](meta_reason_rl/)): Fully asynchronous multi-turn CISPO RL optimizing the orchestrator (and final-answer generation) against a frozen vLLM executor fleet, with a **context buffer** for partial exploration reuse and an **exploration bonus** regularizer.
- **Standard Single-Turn RL** ([`standard_rl/`](standard_rl/)): Single-turn CISPO baseline RL over the same training datasets and judges.
- **Executor Serving** ([`scripts/serve_executor.sh`](scripts/serve_executor.sh)): Multi-replica vLLM serving script for the frozen executor with Qwen3.5 MTP speculative decoding support.

> If you only need to run synthetic data generation, inference, evaluation, or analysis, you do **not** need the training stack — install the root `requirements.txt` instead.

## Environment Setup

1. Ensure the Miles submodule is initialized:

```bash
git submodule update --init --recursive
```

2. Install Miles and its Megatron / SGLang training dependencies following [`training/miles/README.md`](miles/README.md) (or use the corresponding Miles Docker/Apptainer image).
3. Put both the repository root and `training/miles` on `PYTHONPATH`:

```bash
export PYTHONPATH="$PWD:$PWD/training/miles:${PYTHONPATH:-}"
```

4. For serving the frozen executor fleet in a separate vLLM environment (with Qwen3.5 MTP support), use the root `requirements.txt` (`vllm==0.20.1`, `transformers==5.5.4`).

---

## Training Architecture (LOrE Multi-Turn RL)

In LOrE RL, a single rollout can execute up to $T = 8$ exploration turns with up to $K = 5$ parallel executor calls per turn (each up to 65k tokens), while only the orchestrator (`MR`) and final-answer (`FA`) turns are updated by the RL policy. Running all of this synchronously inside one monolithic GPU pool wastes trainer GPUs waiting on long executor rollouts. Instead, LOrE RL decouples training into four communicating components:

```text
┌──────────────────────────────────────────────────────────────────────────┐
│                         Miles / Ray RL Cluster                           │
│                                                                          │
│  ┌─────────────────────────┐    async weight sync    ┌────────────────┐  │
│  │  Megatron-Core Actor    │ ──────────────────────► │ SGLang Policy  │  │
│  │  (CISPO updates on MR   │  (every N steps,        │ Rollout Pool   │  │
│  │   & FA turns only)      │   bounded staleness)    │ (MR & FA gen)  │  │
│  └────────────▲────────────┘                         └───────▲────────┘  │
│               │ trainable MR/FA samples                      │           │
│               │ + rollout logprobs + advantages              │ MR / FA   │
│  ┌────────────┴──────────────────────────────────────────────┴────────┐  │
│  │  Rollout Coordinator (backends/miles/rollout.py + lore_rollout.py) │  │
│  │  • GRPO/CISPO group fan-out (N=8 branches/problem)                 │  │
│  │  • Context buffer (depth 0/1/2 prefix sampling & writeback)        │  │
│  │  • MultiEndpointEClient (rank-pinned least-connections router)     │  │
│  └──────────────┬────────────────────────────────────┬────────────────┘  │
└─────────────────┼────────────────────────────────────┼───────────────────┘
                  │ SSE HTTP + X-data-parallel-rank    │ Async API calls
                  │ (optional loopback e_fleet_proxy)  │
                  ▼                                    ▼
┌────────────────────────────────────────┐   ┌─────────────────────────────┐
│   Decoupled Frozen Executor Fleet      │   │  LLM Judges (judges.py +    │
│   (vLLM + MTP + dense DP load balance) │   │  direction_judge.py)        │
│   Node 0: TP=1, DP=8 replicas          │   │  • Rubric / binary outcome  │
│   Node 1: TP=1, DP=8 replicas ...      │   │  • Per-turn progress bonus  │
└────────────────────────────────────────┘   └─────────────────────────────┘
```

### 1. Asynchronous Policy Trainer and Rollout Pool (Miles)
- **Fully async actor–rollout separation:** [`training/meta_reason_rl/launch.py`](meta_reason_rl/launch.py) launches Miles in `--fully-async` mode (`--actor-num-nodes` / `--actor-num-gpus-per-node` for Megatron-Core training; `--rollout-num-gpus` for SGLang policy rollouts). Rollout workers continuously generate multi-turn groups and push completed MR/FA turns into Miles' async buffer while Megatron updates weights and syncs them back every `--update-weights-interval` steps (`--max-weight-staleness 2`).
- **Exact on-policy logprobs (`--use-rollout-logprobs`):** [`backends/miles/runtime.py`](meta_reason_rl/backends/miles/runtime.py) collects exact token IDs and generation logprobs from SGLang for every MR and FA turn so CISPO importance weights stay aligned with the generating policy.
- **Only MR and FA turns enter the loss:** [`backends/miles/samples.py`](meta_reason_rl/backends/miles/samples.py) exports only the orchestrator turns and the final-answer turn (or a subset under `FROZEN_ROLES`) as trainable Miles `Sample`s. Executor calls are treated as environment transitions: their `<summary>` outputs are parsed into the frontier for subsequent turns, never differentiated through.

### 2. How the Frozen Executor Fleet Is Set Up and Talks to the Orchestrator
- **Independent vLLM serving (`scripts/serve_executor.sh`):** The frozen executor runs outside the Miles cluster in a lightweight vLLM environment (`vllm==0.20.1`). For 9B, each 8-GPU node runs 8 data-parallel replicas (`TP=1, DP=8`) behind a single OpenAI-compatible HTTP endpoint with prefix caching (`--enable-prefix-caching`), text-only loading (`--language-model-only`), optional Qwen3.5 MTP speculative decoding (including base-model MTP head grafting via [`scripts/vllm_compat/sitecustomize.py`](scripts/vllm_compat/sitecustomize.py)), and [`scripts/vllm_compat/dense_dp_lb.py`](scripts/vllm_compat/dense_dp_lb.py) so dense models report per-replica load stats. Because the executor is decoupled, you can scale executor capacity horizontally by adding nodes without touching the trainer topology.
- **Rank-pinned least-connections routing (`e_model/fleet.py`):** Inside the rollout coordinator, `MetaReasoningFlatManagerV3` calls `await self._ext_e.generate(prompt)` for every proposed `<direction>`. When multiple executor nodes are configured (`E_MODEL_ENDPOINT_URL_0`, `E_MODEL_ENDPOINT_URL_1`, ...), `MultiEndpointEClient` expands each node by `E_DP_SIZE` into one logical slot per DP engine, attaching an `X-data-parallel-rank` HTTP header to pin requests directly to individual GPU replicas, and dispatches each call to the healthy replica with the **fewest in-flight requests**. This avoids startup thundering herds and automatically adapts to heterogeneous node speeds with no manual weight tuning.
- **Long-generation transport & optional SSE streaming (`e_model/client.py`):** Executor calls can generate up to 65k tokens. Direct cluster/LAN endpoints default to non-streaming responses (`stream=false`) paired with the fleet stall watchdog (`stall_probe_after_s=600`) to keep rollout event-loop overhead minimal; set `stream=true` (Server-Sent Events) with an inter-chunk idle timeout (`sock_read_s=240`) per endpoint when routing through a proxy or tunnel with a shorter buffered-response deadline.
- **Fault isolation, failover, and canary recovery (`e_model/fleet.py`):**
  - Transport failures (timeouts, connection drops, 5xx) automatically fail over to healthy sibling replicas within the same `generate()` call and trip a per-replica circuit breaker after 3 consecutive failures (recovering via background liveness probes).
  - Application-level format misses (executor output failing `<summary>` extraction) are tracked on a **separate** counter with capped failover (`validator_failover_max=3`) and canary-prompt recovery, so an adversarial prompt that cannot be summarized never quarantines the entire fleet.
  - If every replica is temporarily unreachable, `block_when_all_down` pauses rollouts until a recovery probe succeeds rather than dropping batches or crashing training.
- **Hot-swappable reverse proxy (`e_fleet_proxy/`):** For long multi-node runs where executor nodes may preempt or scale up/down, each configured endpoint slot can point to a local streaming reverse proxy ([`e_fleet_proxy/proxy.py`](meta_reason_rl/e_fleet_proxy/proxy.py)) that re-reads its upstream URL file on every request (passing SSE chunks and `X-data-parallel-rank` through unchanged). Running [`e_fleet_proxy/repoint.sh`](meta_reason_rl/e_fleet_proxy/repoint.sh) lets you add, swap, or drain (`BLACKHOLE` -> fast `503`) executor nodes live with zero trainer restarts.

### 3. Context Buffer and Judge Coordination
- **Context buffer (`buffer/trajectory_buffer.py`):** Because early exploration layers are expensive and repeated across epochs, completed trajectories write their parsed intermediate frontiers (up to depth 3) back into an in-memory per-problem buffer. When a new GRPO/CISPO group starts, all $N = 8$ sibling branches share the same sampled starting prefix (depth $\in \{0, 1, 2\}$) so group-relative advantages compare trajectories from an identical state while amortizing early executor calls.
- **Judges (`judges.py`, `direction_judge.py`):** Terminal answers route on each problem's `score_type` (`rubric` for proofs, `binary` for short-answer problems). During the first 100 optimizer steps (`progress_bonus_until_step`), `DirectionJudge` additionally scores up to `max_bonus_directions` proposed directions per turn for progress and non-redundancy, adding `+0.05` per qualifying direction (capped at `0.25/turn`) before switching cleanly to pure outcome reward.

---

## 1. Midtraining (SFT)

### Step A: Add LOrE Special Tokens

Add `<direction>`, `</direction>`, `<summary>`, and `</summary>` to the base tokenizer without resizing model embeddings:

```bash
python -m training.sft.prepare_tokenizer \
    --base /path/to/Qwen3.5-9B \
    --output /path/to/Qwen3.5-9B-LOrE-init
```

### Step B: Run SFT via Miles

Paper defaults (Appendix M, Table 12): 6 epochs, AdamW, peak LR `2e-5` -> final LR `2e-6` (cosine decay, 3% warmup), weight decay `0.01`, global batch size `128`, max sequence length `65,536`.

```bash
MODEL_DIR=/path/to/models \
MODEL_NAME=Qwen3.5-9B-LOrE-init \
DATA_DIR=/path/to/sft_parquet_dir \
VALIDATION_DATA=/path/to/sft_val.parquet \
CHECKPOINT_DIR=./checkpoints/lore-midt-9b \
bash training/scripts/train_sft.sh
```

For 27B, set `FAMILY=qwen3.6-27B` and adjust `ACTOR_NUM_NODES` / `TRAIN_TP` / `TRAIN_CP` / `TRAIN_PP`.

---

## 2. LOrE Multi-Turn RL

### Step A: Start the Frozen Executor Server(s)

During LOrE RL, the orchestrator policy updates asynchronously while a frozen copy of the midtrained checkpoint serves executor calls over HTTP:

```bash
E_TARGET_MODEL=/path/to/LOrE-MidT-9B \
E_SERVED_MODEL=LOrE-MidT-9B \
E_MTP_SOURCE=base \
MTP_MODEL_PATH=/path/to/Qwen3.5-9B \
E_SPEC_K=1 \
E_DATA_PARALLEL_SIZE=8 \
bash training/scripts/serve_executor.sh
```

Set `E_MTP_SOURCE=none` to disable speculative decoding, or `E_MTP_SOURCE=self` if your checkpoint carries its own `mtp.*` weights. For multi-node executor fleets, launch one server per node and pass `E_MODEL_ENDPOINT_URL_0`, `E_MODEL_ENDPOINT_URL_1`, ... (plus `E_DP_SIZE=8`) to the RL launcher; the adaptive router in `training/meta_reason_rl/e_model/fleet.py` load-balances across all endpoints automatically.

### Step B: Launch LOrE Multi-Turn RL

Paper defaults (Section 5.1 & Appendix N): CISPO (`clip_ratio_low=10`, `clip_ratio_high=4`), constant LR `1e-6`, `N=8` rollouts per problem, up to `T=8` turns and `K=5` directions per turn, exploration bonus `+0.05` per progressing non-redundant direction (capped at `0.25/turn`) for the first 100 optimizer steps, and context buffer reusing prefixes up to depth 2.

```bash
export RAY_ADDRESS=auto
export LLM_JUDGE_API_KEY="sk-..."
export HF_MODEL_PATH=/path/to/LOrE-MidT-9B
export E_MODEL_NAME=LOrE-MidT-9B
export E_MODEL_ENDPOINT_URL=http://<executor-host>:8000/v1/chat/completions
export MR_TRAIN_SPEC=/path/to/lore_rl_train.parquet
export MR_VAL_SPEC=/path/to/lore_rl_val.parquet   # optional
export MR_BUFFER_WARMSTART=/path/to/buffer_warmstart.jsonl   # optional; omit to start cold

# Inspect the composed Miles command or run preflight checks first:
bash training/scripts/train_lore_rl.sh --print-command
bash training/scripts/train_lore_rl.sh --mr-preflight

# Launch training:
bash training/scripts/train_lore_rl.sh
```

### Disabling the Context Buffer or Exploration Bonus

Both LOrE RL design choices can be toggled cleanly via CLI flags, environment variables, or [`training/meta_reason_rl/config/lore_rl.yaml`](meta_reason_rl/config/lore_rl.yaml):

- **Disable context buffer (roll out every trajectory from scratch):**
  ```bash
  bash training/scripts/train_lore_rl.sh --disable-buffer
  # or: MR_BUFFER_ENABLE=false bash training/scripts/train_lore_rl.sh
  ```
- **Disable exploration bonus (outcome reward only):**
  ```bash
  bash training/scripts/train_lore_rl.sh --disable-exploration-bonus
  # or: DIRECTION_JUDGE_ENABLED=false DIRECTION_PROGRESS_BONUS=0.0 bash training/scripts/train_lore_rl.sh
  ```
- **Keep exploration bonus active throughout all of training (no cutoff at step 100):**
  ```bash
  DIRECTION_PROGRESS_BONUS_UNTIL_STEP=null bash training/scripts/train_lore_rl.sh
  ```
- **Role ablations (Figure 9 — freeze orchestration or freeze final-answer generation):**
  ```bash
  FROZEN_ROLES='[fa]' bash training/scripts/train_lore_rl.sh   # train orchestrator only
  FROZEN_ROLES='[mr]' DIRECTION_JUDGE_ENABLED=false DIRECTION_PROGRESS_BONUS=0.0 \
      bash training/scripts/train_lore_rl.sh                   # train final-answer only
  ```

### Building a Warm-Start Context Buffer (Optional)

To pre-populate the context buffer from midtrained LOrE inference rollouts:

```bash
python -m training.meta_reason_rl.buffer.build_trajectory_buffer \
    --traces /path/to/midtrain_rollouts.jsonl \
    --out /path/to/buffer_warmstart.jsonl \
    --prompt-set lore
```

---

## 3. Standard Single-Turn RL Baseline

Trains single-turn CISPO (`N=16`, 92k output token cap, 300 steps; Section 5.3) on the same training data and judges:

```bash
export LLM_JUDGE_API_KEY="sk-..."
MODEL_DIR=/path/to/models \
MODEL_NAME=Qwen3.5-9B \
DATA_DIR=/path/to/rl_parquet_dir \
bash training/scripts/train_standard_rl.sh
```
