#!/usr/bin/env bash
# ==============================================================================
# Sherlock-Omni — 1-Command Portable Deployment Script (Video, Audio & Image)
# ==============================================================================
# Prerequisites:
#   - NVIDIA GPU with >= 16 GB VRAM (RTX 3090/4090 / L4 / A10G / A100 / H100 / PRO 6000)
#   - Python 3.11+, ffmpeg, git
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
PORT="${PORT:-8081}"

export HF_HOME
export HF_TOKEN
export HF_REPO_ID
export SHERLOCK_ROOT="${WORK_DIR}"
mkdir -p "$WORK_DIR" "$HF_HOME"

echo "=== [1/3] Downloading Sherlock-Omni checkpoints from HuggingFace ==="
python3 - <<PYEOF
import os
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id=os.environ["HF_REPO_ID"],
    repo_type="model",
    local_dir=os.environ["WORK_DIR"],
    token=os.environ["HF_TOKEN"],
    allow_patterns=[
        "checkpoints/visual_specialist_v2/*",
        "checkpoints/audio_specialist_xlsr/*",
        "checkpoints/sherlock_omni_v2_realworld/*",
        "checkpoints/lr_asd/*",
        "checkpoints/face_landmarker.task",
        "checkpoints/wavlm_sv_cohort_mean.pt",
    ],
)
print("Checkpoints downloaded cleanly to", os.environ["WORK_DIR"])
PYEOF

echo "=== [2/3] Verifying Python environment ==="
if [ ! -x "${ENGINE_VENV}/bin/python" ]; then
  python3 -m venv "${ENGINE_VENV}"
  "${ENGINE_VENV}/bin/pip" install --upgrade pip
  "${ENGINE_VENV}/bin/pip" install -e "$(cd "$(dirname "$0")/../.." && pwd)"
fi

echo "=== [3/3] Starting Sherlock-Omni API & Workbench on port ${PORT} ==="
OLD_PIDS=$(pgrep -f '[s]herlock\.engine\.server' || true)
if [ -n "$OLD_PIDS" ]; then
  kill $OLD_PIDS || true
  sleep 2
fi

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "${REPO_ROOT}"
nohup env PYTHONPATH="${REPO_ROOT}/src" SHERLOCK_ROOT="${WORK_DIR}" HF_HOME="${HF_HOME}" HF_TOKEN="${HF_TOKEN}" \
  "${ENGINE_VENV}/bin/python" -u -m sherlock.engine.server --host 0.0.0.0 --port "${PORT}" \
  > /tmp/sherlock_deepfake_server.log 2>&1 < /dev/null &

for i in $(seq 1 60); do
  if curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
    echo "=== SHERLOCK-OMNI LIVE AT http://0.0.0.0:${PORT} ==="
    curl -s "http://127.0.0.1:${PORT}/health"; echo ""
    exit 0
  fi
  sleep 2
done

echo "ERROR: Sherlock-Deepfake server did not start within 120s. Check /tmp/sherlock_deepfake_server.log"
tail -n 50 /tmp/sherlock_deepfake_server.log
exit 1
