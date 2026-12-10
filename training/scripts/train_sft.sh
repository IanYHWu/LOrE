#!/usr/bin/env bash
# Midtraining (SFT) for LOrE via Miles.
# Run from the repository root with an active Ray cluster (MILES_SCRIPT_EXTERNAL_RAY=1)
# and training/miles + repo root on PYTHONPATH.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/training/miles${PYTHONPATH:+:${PYTHONPATH}}"

FAMILY="${FAMILY:-qwen3.5-9B}"                  # qwen3.5-9B | qwen3.6-27B | qwen3.5-122B-A10B
MODEL_DIR="${MODEL_DIR:?set MODEL_DIR to parent directory of your checkpoint}"
MODEL_NAME="${MODEL_NAME:?set MODEL_NAME to checkpoint folder inside MODEL_DIR}"
DATA_DIR="${DATA_DIR:?set DATA_DIR to directory containing train-*.parquet or train.parquet}"
VALIDATION_DATA="${VALIDATION_DATA:?set VALIDATION_DATA to validation parquet path}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-${REPO_ROOT}/checkpoints/lore-sft-${FAMILY}}"

ACTOR_NUM_NODES="${ACTOR_NUM_NODES:-2}"
NUM_GPUS_PER_NODE="${NUM_GPUS_PER_NODE:-8}"
TRAIN_TP="${TRAIN_TP:-4}"
TRAIN_CP="${TRAIN_CP:-1}"
TRAIN_PP="${TRAIN_PP:-1}"
TRAIN_EP="${TRAIN_EP:-1}"

python3 -m training.sft.train_sft \
    --family "${FAMILY}" \
    --model-dir "${MODEL_DIR}" \
    --model-name "${MODEL_NAME}" \
    --data-dir "${DATA_DIR}" \
    --validation-data "${VALIDATION_DATA}" \
    --checkpoint-dir "${CHECKPOINT_DIR}" \
    --actor-num-nodes "${ACTOR_NUM_NODES}" \
    --num-gpus-per-node "${NUM_GPUS_PER_NODE}" \
    --train-tp "${TRAIN_TP}" \
    --train-cp "${TRAIN_CP}" \
    --train-pp "${TRAIN_PP}" \
    --train-ep "${TRAIN_EP}" \
    --num-epoch 6 \
    --global-batch-size 128 \
    --lr 2e-5 \
    --min-lr 2e-6 \
    --warmup-iters 120 \
    "$@"
