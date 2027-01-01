#!/usr/bin/env bash
# ==============================================================================
# Sherlock-Omni X v2.5 1-Command Portable Deployment Script
# ==============================================================================
# Prerequisites:
#   - NVIDIA GPU with >= 80 GB VRAM (RTX PRO 6000 / H100 / H200 / B200 / B300)
#     (For 48 GB GPUs, lower --gpu-memory-utilization or run vLLM on a 2nd GPU.)
#   - Python 3.12, ffmpeg, git
#   - HF_TOKEN and HF_REPO_ID exported in environment with read access to your weights repo
#
# Usage:
#   export HF_TOKEN="hf_..."
#   export HF_REPO_ID="your-org/sherlock-omni-weights"
#   export WORK_DIR="/workspace/sherlock_god"   # optional, defaults to /workspace/sherlock_god
#   bash scripts/deploy/deploy_anywhere.sh
# ==============================================================================
set -euo pipefail

if [ -z "${HF_TOKEN:-}" ] || [ -z "${HF_REPO_ID:-}" ]; then
  echo "ERROR: Please export HF_TOKEN and HF_REPO_ID (your HuggingFace weights repository) first!"
  exit 1
fi

WORK_DIR="${WORK_DIR:-/workspace/sherlock_god}"
HF_HOME="${HF_HOME:-/workspace/.hf_home}"
ENGINE_VENV="${ENGINE_VENV:-/venv/main}"
VLLM_VENV="${VLLM_VENV:-${WORK_DIR}/.vllm_venv}"
PORT="${PORT:-8081}"
VLLM_PORT="${VLLM_PORT:-8000}"

export HF_HOME
export HF_TOKEN
export HF_REPO_ID
mkdir -p "$WORK_DIR" "$HF_HOME"

echo "=== [1/4] Downloading complete Sherlock-Omni X v2.5 bundle from HuggingFace ==="
python3 - <<PYEOF
import os
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id=os.environ["HF_REPO_ID"],
    repo_type="model",
    local_dir=os.environ["WORK_DIR"],
    token=os.environ["HF_TOKEN"],
)
print("Snapshot downloaded cleanly to", os.environ["WORK_DIR"])
PYEOF

echo "=== [2/4] Verifying Python environments ==="
if [ ! -x "${ENGINE_VENV}/bin/python" ]; then
  python3 -m venv "${ENGINE_VENV}"
  "${ENGINE_VENV}/bin/pip" install --upgrade pip
  "${ENGINE_VENV}/bin/pip" install -r "${WORK_DIR}/requirements_engine.txt"
fi
if [ ! -x "${VLLM_VENV}/bin/vllm" ]; then
  python3 -m venv "${VLLM_VENV}"
  "${VLLM_VENV}/bin/pip" install --upgrade pip
  "${VLLM_VENV}/bin/pip" install -r "${WORK_DIR}/requirements_vllm.txt"
fi

echo "=== [3/4] Starting vLLM Engine 2 (nvidia/Qwen4-35B-A3B-NVFP4) on port ${VLLM_PORT} ==="
if ! curl -sf "http://127.0.0.1:${VLLM_PORT}/v1/models" >/dev/null 2>&1; then
  nohup env HF_HOME="${HF_HOME}" HF_TOKEN="${HF_TOKEN}" \
    "${VLLM_VENV}/bin/python" "${VLLM_VENV}/bin/vllm" serve nvidia/Qwen4-35B-A3B-NVFP4 \
    --host 127.0.0.1 --port "${VLLM_PORT}" \
    --gpu-memory-utilization 0.50 \
    --max-model-len 16384 \
    --max-num-seqs 16 \
    --enable-prefix-caching \
    --limit-mm-per-prompt '{"image": 10, "video": 2}' \
    --mm-encoder-attn-backend TORCH_SDPA \
    --trust-remote-code \
    > /tmp/vllm_qwen4.log 2>&1 < /dev/null &

  echo "Waiting for vLLM to become ready..."
  for i in $(seq 1 120); do
    if curl -sf "http://127.0.0.1:${VLLM_PORT}/v1/models" >/dev/null 2>&1; then
      echo "vLLM READY after $((i*3))s!"
      break
    fi
    sleep 3
  done
else
  echo "vLLM already running on port ${VLLM_PORT}."
fi

echo "=== [4/4] Starting Sherlock-Omni X v2.5 Forensic Server on port ${PORT} ==="
OLD_PIDS=$(pgrep -f 'sherlock\.engine\.server' || true)
if [ -n "$OLD_PIDS" ]; then
  kill $OLD_PIDS || true
  sleep 2
fi

cd "${WORK_DIR}"
nohup env PYTHONPATH="${WORK_DIR}/src" HF_HOME="${HF_HOME}" HF_TOKEN="${HF_TOKEN}" \
  "${ENGINE_VENV}/bin/python" -u -m sherlock.engine.server --host 0.0.0.0 --port "${PORT}" \
  > /tmp/sherlock_server.log 2>&1 < /dev/null &

for i in $(seq 1 60); do
  if curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
    echo "=== SHERLOCK-OMNI X v2.5 LIVE AT http://0.0.0.0:${PORT} ==="
    curl -s "http://127.0.0.1:${PORT}/health"; echo ""
    exit 0
  fi
  sleep 2
done

echo "ERROR: Sherlock server did not start within 120s. Check /tmp/sherlock_server.log"
tail -n 50 /tmp/sherlock_server.log
exit 1
