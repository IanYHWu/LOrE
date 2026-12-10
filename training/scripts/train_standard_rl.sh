#!/usr/bin/env bash
# Standard single-turn CISPO RL baseline via Miles (Section 5.3).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/training/miles${PYTHONPATH:+:${PYTHONPATH}}"

MODEL_DIR="${MODEL_DIR:?set MODEL_DIR to parent directory of your checkpoint}"
MODEL_NAME="${MODEL_NAME:-Qwen3.5-9B}"
MODEL_FAMILY="${MODEL_FAMILY:-qwen3.5-9B}"
DATA_DIR="${DATA_DIR:?set DATA_DIR to directory containing train.parquet (and optional val.parquet)}"
JUDGE_CONFIG="${JUDGE_CONFIG:-${REPO_ROOT}/training/standard_rl/example_judge_config.json}"

python3 -m training.standard_rl.train_rl \
    --model-dir "${MODEL_DIR}" \
    --model-name "${MODEL_NAME}" \
    --family "${MODEL_FAMILY}" \
    --data-dir "${DATA_DIR}" \
    --judge-config "${JUDGE_CONFIG}" \
    --rollout-batch-size 32 \
    --samples-per-prompt 16 \
    --response-length 92160 \
    --num-rollout 300 \
    --lr 1e-6 \
    --clip-low 10.0 \
    --clip-high 4.0 \
    "$@"
