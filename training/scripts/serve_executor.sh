#!/usr/bin/env bash
# Foreground vLLM frozen-executor server for LOrE RL and dual-model inference.
#
# Launches N independent data-parallel replicas behind one OpenAI-compatible API server,
# with optional Qwen3.5 Multi-Token Prediction (MTP) speculative decoding.
#
# Usage:
#   E_TARGET_MODEL=/path/to/LOrE-MidT-9B \
#   E_SERVED_MODEL=LOrE-MidT-9B \
#   E_MTP_SOURCE=base \
#   MTP_MODEL_PATH=/path/to/Qwen3.5-9B \
#   bash training/scripts/serve_executor.sh
#
# Set E_MTP_SOURCE=none to disable speculative decoding, or E_MTP_SOURCE=self when
# the target checkpoint carries its own mtp.* tensors.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

TARGET_MODEL="${E_TARGET_MODEL:?set E_TARGET_MODEL to the frozen executor checkpoint path}"
SERVED_MODEL="${E_SERVED_MODEL:-${TARGET_MODEL}}"
E_PORT="${E_PORT:-8000}"
E_MTP_SOURCE="${E_MTP_SOURCE:-none}"        # none | base | self
E_SPEC_K="${E_SPEC_K:-1}"
E_MAX_MODEL_LEN="${E_MAX_MODEL_LEN:-200000}"
E_MAX_NUM_SEQS="${E_MAX_NUM_SEQS:-128}"
E_GPU_MEM_UTIL="${E_GPU_MEM_UTIL:-0.92}"
E_TENSOR_PARALLEL_SIZE="${E_TENSOR_PARALLEL_SIZE:-1}"
E_DATA_PARALLEL_SIZE="${E_DATA_PARALLEL_SIZE:-8}"
E_API_SERVER_COUNT="${E_API_SERVER_COUNT:-4}"
E_KV_CACHE_DTYPE="${E_KV_CACHE_DTYPE:-}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export VLLM_RPC_TIMEOUT="${VLLM_RPC_TIMEOUT:-600000}"
export VLLM_NO_USAGE_STATS=1
export VLLM_USE_V1=1
export VLLM_USE_DEEP_GEMM="${VLLM_USE_DEEP_GEMM:-0}"

spec_args=()
case "${E_MTP_SOURCE}" in
    none)
        ;;
    base)
        MTP_MODEL_PATH="${MTP_MODEL_PATH:?set MTP_MODEL_PATH to the staged base Qwen3.5 directory}"
        [[ -d "${MTP_MODEL_PATH}" ]] || {
            printf 'MTP model directory does not exist: %s\n' "${MTP_MODEL_PATH}" >&2
            exit 66
        }
        speculative_config="$(python3 -S -c 'import json,sys; print(json.dumps({"method":"qwen3_5_mtp","num_speculative_tokens":int(sys.argv[1]),"model":sys.argv[2]}))' "${E_SPEC_K}" "${MTP_MODEL_PATH}")"
        spec_args=(--speculative-config "${speculative_config}")
        ;;
    self)
        speculative_config="$(python3 -S -c 'import json,sys; print(json.dumps({"method":"qwen3_5_mtp","num_speculative_tokens":int(sys.argv[1])}))' "${E_SPEC_K}")"
        spec_args=(--speculative-config "${speculative_config}")
        ;;
    *)
        printf 'E_MTP_SOURCE must be none, base, or self, not %s\n' "${E_MTP_SOURCE}" >&2
        exit 64
        ;;
esac

export PYTHONPATH="${SCRIPT_DIR}/vllm_compat${PYTHONPATH:+:${PYTHONPATH}}"

kv_args=()
[[ -z "${E_KV_CACHE_DTYPE}" ]] || kv_args=(--kv-cache-dtype "${E_KV_CACHE_DTYPE}")

printf 'Executor server: target=%s served=%s tp=%s dp=%s mtp=%s(k=%s)\n' \
    "${TARGET_MODEL}" "${SERVED_MODEL}" "${E_TENSOR_PARALLEL_SIZE}" "${E_DATA_PARALLEL_SIZE}" \
    "${E_MTP_SOURCE}" "${E_SPEC_K}"

exec vllm serve "${TARGET_MODEL}" \
    --host 0.0.0.0 \
    --port "${E_PORT}" \
    --tensor-parallel-size "${E_TENSOR_PARALLEL_SIZE}" \
    --data-parallel-size "${E_DATA_PARALLEL_SIZE}" \
    --api-server-count "${E_API_SERVER_COUNT}" \
    --max-model-len "${E_MAX_MODEL_LEN}" \
    --max-num-seqs "${E_MAX_NUM_SEQS}" \
    --gpu-memory-utilization "${E_GPU_MEM_UTIL}" \
    --enable-prefix-caching \
    --language-model-only \
    --trust-remote-code \
    --served-model-name "${SERVED_MODEL}" \
    "${kv_args[@]}" \
    "${spec_args[@]}"
