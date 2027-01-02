"""Lightweight Whole-Frame Generative AI Co-Specialist (Dual-Paradigm Visual Fusion).

Complements `Sherlock-Visual-X v2` (which specializes in inner-vs-outer face blending seams,
real-time face-swappers, and portrait reenactment) by detecting whole-frame diffusion /
Video-DiT synthesis (Veo 3.1, Kling 3.0, Wan 2.6, Grok Imagine) where no blending seam exists.

Runs as a 22M-param FP16 ONNX ViT-Small (~3.8 ms/frame, ~115 MB VRAM) on center-square
384x384 full-scene frames (preserving scene lighting, hair, and background synthesis cues).
Raw logits are temporally aggregated via an 8-frame window median and multi-window
persistence to maintain low false-positive rates on real webcam and WebRTC calls.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np
import onnxruntime as ort
import torch


class WholeFrameAIGCSpecialist:
    """FP16 ONNX Whole-Frame Generative Co-Specialist operating on normalized 384x384 tensors."""

    DEFAULT_REPO = "Thermostatic/community-forensics-frontier-detector-2026-08"
    DEFAULT_ONNX = "community_forensics_frontier_fp16.onnx"

    def __init__(
        self,
        onnx_path: Optional[str] = None,
        repo_id: str = DEFAULT_REPO,
        device: str = "cuda",
        cal_bias: Optional[float] = None,
    ) -> None:
        self.repo_id = repo_id
        self.cal_bias = 0.0
        if onnx_path is None or not Path(onnx_path).exists():
            from huggingface_hub import hf_hub_download

            onnx_path = hf_hub_download(repo_id, self.DEFAULT_ONNX)
            cfg_path = hf_hub_download(repo_id, "config.json")
            try:
                cfg = json.load(open(cfg_path))
                self.cal_bias = float(cfg.get("calibration", {}).get("intercept", 0.0))
            except Exception:
                self.cal_bias = 0.0
        if cal_bias is not None:
            self.cal_bias = float(cal_bias)

        so = ort.SessionOptions()
        so.log_severity_level = 3
        use_cuda = (device == "cuda") and ("CUDAExecutionProvider" in ort.get_available_providers())
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if use_cuda else ["CPUExecutionProvider"]
        self.session = ort.InferenceSession(str(onnx_path), sess_options=so, providers=providers)
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        self.input_dtype = np.float16 if "float16" in inp.type else np.float32

    def score_normalized_crops(self, crops_nchw: torch.Tensor) -> np.ndarray:
        """Score ImageNet-normalized [N, 3, 384, 384] crops -> calibrated raw logits [N]."""
        arr = crops_nchw.detach().float().cpu().numpy().astype(self.input_dtype, copy=False)
        logits = self.session.run(None, {self.input_name: arr})[0].reshape(-1).astype(np.float32)
        return logits + self.cal_bias
