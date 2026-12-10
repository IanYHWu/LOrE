#!/usr/bin/env bash
# Multi-turn LOrE orchestration RL via Miles (CISPO, async policy/trainer + frozen vLLM executor).
#
# Prerequisites:
#   1. A running Ray cluster (export RAY_ADDRESS=<head>:6379 or auto).
#   2. One or more frozen executor vLLM servers launched via training/scripts/serve_executor.sh.
#      - Single endpoint: export E_MODEL_ENDPOINT_URL=http://<host>:8000/v1/chat/completions
#      - Multi-node fleet: export E_MODEL_ENDPOINT_URL_0=... E_MODEL_ENDPOINT_URL_1=... E_DP_SIZE=8
#   3. Judge credentials in LLM_JUDGE_API_KEY (e.g. OpenAI API key for GPT-5.6-Luna).
#
# Disabling LOrE RL components (Section 5.4 ablations):
#   - Disable context buffer:
#       MR_BUFFER_ENABLE=false bash training/scripts/train_lore_rl.sh
#       (or pass --disable-buffer)
#   - Disable exploration bonus (outcome reward only):
#       DIRECTION_JUDGE_ENABLED=false DIRECTION_PROGRESS_BONUS=0.0 bash training/scripts/train_lore_rl.sh
#       (or pass --disable-exploration-bonus)
#   - Keep exploration bonus always on (instead of turning off at step 100):
#       DIRECTION_PROGRESS_BONUS_UNTIL_STEP=null bash training/scripts/train_lore_rl.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/training/miles${PYTHONPATH:+:${PYTHONPATH}}"

export HF_MODEL_PATH="${HF_MODEL_PATH:?set HF_MODEL_PATH to local LOrE-MidT checkpoint}"
export E_MODEL_NAME="${E_MODEL_NAME:-${HF_MODEL_PATH}}"
export MR_TRAIN_SPEC="${MR_TRAIN_SPEC:?set MR_TRAIN_SPEC to RL training parquet/jsonl}"
export EXPERIMENT_NAME="${EXPERIMENT_NAME:-lore_rl_9b}"
export MILES_MODEL_TYPE="${MILES_MODEL_TYPE:-qwen3.5-9B}"

# Topology defaults (Appendix N: 2 trainer nodes TP=4, 2 rollout nodes TP=1, frozen E separate)
export TRAIN_NNODES="${TRAIN_NNODES:-2}"
export TRAIN_GPUS="${TRAIN_GPUS:-8}"
export TRAIN_TP="${TRAIN_TP:-4}"
export ROLLOUT_NNODES="${ROLLOUT_NNODES:-2}"
export ROLLOUT_GPUS="${ROLLOUT_GPUS:-8}"
export ROLLOUT_TP="${ROLLOUT_TP:-1}"

# LOrE RL hyperparameters (Appendix N)
export PPO_MINI_BATCH_SIZE="${PPO_MINI_BATCH_SIZE:-32}"
export ROLLOUT_N="${ROLLOUT_N:-8}"
export ACTOR_LR="${ACTOR_LR:-1e-6}"
export CLIP_RATIO_LOW="${CLIP_RATIO_LOW:-10.0}"
export CLIP_RATIO_HIGH="${CLIP_RATIO_HIGH:-4.0}"
export TOTAL_ROLLOUT_STEPS="${TOTAL_ROLLOUT_STEPS:-200}"
export MAX_LAYERS="${MAX_LAYERS:-8}"
export MAX_DIRECTIONS_PER_LAYER="${MAX_DIRECTIONS_PER_LAYER:-5}"

# Context buffer & exploration bonus defaults live in training/meta_reason_rl/config/lore_rl.yaml:
#   - buffer.enable: true, buffer.max_sampled_step: 2
#   - direction_judge.enabled: true, progress_bonus_per_direction: 0.05, progress_bonus_until_step: 100
# Override via env vars (e.g. MR_BUFFER_ENABLE=false, DIRECTION_JUDGE_ENABLED=false,
# DIRECTION_PROGRESS_BONUS=0.0, DIRECTION_PROGRESS_BONUS_UNTIL_STEP=null), --mr-config YAML,
# or CLI flags (--disable-buffer, --disable-exploration-bonus).

python3 -m training.meta_reason_rl.launch "$@"
