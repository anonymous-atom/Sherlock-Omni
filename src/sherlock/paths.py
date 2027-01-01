"""Centralized runtime path configuration for Sherlock-Omni X.

Set `SHERLOCK_ROOT` to override the default workspace root (`/workspace/sherlock_god`).
"""

from __future__ import annotations

import os
from pathlib import Path

SHERLOCK_ROOT = Path(os.environ.get("SHERLOCK_ROOT", "/workspace/sherlock_god"))
CHECKPOINTS_DIR = SHERLOCK_ROOT / "checkpoints"
DATA_DIR = SHERLOCK_ROOT / "data"
OUTPUTS_DIR = SHERLOCK_ROOT / "outputs"
ASSETS_DIR = SHERLOCK_ROOT / "assets"
