"""Centralized runtime path configuration and automatic public Hugging Face weight fetching.

Resolution order for `SHERLOCK_ROOT`:
  1. `$SHERLOCK_ROOT` environment variable (if set)
  2. `/workspace/sherlock_god` (if pre-populated on GPU servers)
  3. `./weights` (if pre-downloaded inside the repo directory)
  4. `~/.cache/sherlock_omni` (default portable cache on any machine)
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

DEFAULT_HF_REPO_ID = "Vidushee/sherlock-omni-private"

REQUIRED_CHECKPOINT_FILES = (
    "checkpoints/sherlock_omni_v2_realworld/best_sherlock_omni.pt",
    "checkpoints/visual_specialist_v2/best_visual_specialist_v2.pt",
    "checkpoints/audio_specialist_xlsr/best_audio_specialist.pt",
    "checkpoints/lr_asd/finetuning_TalkSet.model",
    "checkpoints/face_landmarker.task",
    "checkpoints/wavlm_sv_cohort_mean.pt",
)


def _resolve_root() -> Path:
    env_root = os.environ.get("SHERLOCK_ROOT")
    if env_root:
        return Path(env_root).expanduser()
    for candidate in (Path("/workspace/sherlock_god"), Path.cwd() / "weights"):
        if (candidate / "checkpoints").is_dir():
            return candidate
    return Path.home() / ".cache" / "sherlock_omni"


SHERLOCK_ROOT = _resolve_root()
CHECKPOINTS_DIR = SHERLOCK_ROOT / "checkpoints"
DATA_DIR = SHERLOCK_ROOT / "data"
OUTPUTS_DIR = SHERLOCK_ROOT / "outputs"
ASSETS_DIR = SHERLOCK_ROOT / "assets"


def ensure_checkpoints(
    root: Optional[Path] = None,
    repo_id: str = DEFAULT_HF_REPO_ID,
    token: Optional[str] = None,
) -> Path:
    """Download required deepfake detection checkpoints from Hugging Face if missing.

    Uses the public repository by default (no token required). Only fetches the 6 deepfake
    checkpoint files required by v1 and v2.
    """
    target_root = Path(root) if root is not None else SHERLOCK_ROOT
    missing = [rel for rel in REQUIRED_CHECKPOINT_FILES if not (target_root / rel).exists()]
    if not missing:
        return target_root / "checkpoints"

    from huggingface_hub import snapshot_download

    target_root.mkdir(parents=True, exist_ok=True)
    hf_token = token if token is not None else os.environ.get("HF_TOKEN") or None
    print(f"[SherlockDeepfake] Downloading {len(missing)} checkpoint file(s) from {repo_id} -> {target_root}", flush=True)
    snapshot_download(
        repo_id=repo_id,
        repo_type="model",
        local_dir=str(target_root),
        token=hf_token,
        allow_patterns=list(REQUIRED_CHECKPOINT_FILES),
    )
    return target_root / "checkpoints"
