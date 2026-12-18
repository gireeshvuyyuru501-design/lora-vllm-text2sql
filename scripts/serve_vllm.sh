#!/usr/bin/env bash
# Serve the base model with the LoRA adapter on top. Needs a GPU and vLLM (pip install vllm in its own environment).
# Requests that name "sql-lora" use the adapter; requests that name the base model id use the base weights.
set -euo pipefail
BASE_MODEL="${BASE_MODEL:-Qwen/Qwen2.5-0.5B-Instruct}"
ADAPTER_DIR="${ADAPTER_DIR:-outputs/sql-lora}"
PORT="${PORT:-8000}"
DTYPE="${DTYPE:-auto}"   # use DTYPE=half on GPUs without bfloat16 (for example a Colab T4)
: "${VLLM_API_KEY:?Set VLLM_API_KEY to any random string so the server is not open}"
[ -d "${ADAPTER_DIR}" ] || { echo "Adapter directory ${ADAPTER_DIR} not found. Train first." >&2; exit 1; }

exec vllm serve "${BASE_MODEL}" \
  --host 127.0.0.1 --port "${PORT}" \
  --api-key "${VLLM_API_KEY}" \
  --dtype "${DTYPE}" \
  --max-model-len 2048 \
  --enable-lora --max-lora-rank 16 \
  --lora-modules "sql-lora=${ADAPTER_DIR}"
