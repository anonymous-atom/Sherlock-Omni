"""Perceptual Frontends for Sherlock-Omni (SCRFD + 25Hz LR-ASD).

Runs once per video to provide aligned face tracks and active-speaker gating:
  1. SCRFD (InsightFace buffalo_l det_10g): 5-point face bounding boxes + eye/mouth keypoints
     for exact 1.45x 384x384 face cropping and frontal-pose filtering.
  2. LR-ASD (IJCV 2025, 0.84M neural Audio-Visual Active Speaker Detector, TalkSet weights):
     25Hz per-frame active-speaker logits separating on-camera speech from silence or
     off-camera voices before XLS-R audio deepfake & WavLM-SV verification.
"""

from __future__ import annotations

import time
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np
import torch

from sherlock.models.lr_asd import LRASDRunner
from sherlock.paths import CHECKPOINTS_DIR


class NeuralPerceptualFrontends:
    """GPU perceptual frontends: SCRFD + LR-ASD (25Hz)."""

    def __init__(
        self,
        device: str = "cuda",
        lr_asd_weight: str = str(CHECKPOINTS_DIR / "lr_asd" / "finetuning_TalkSet.model"),
    ) -> None:
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")

        # 1. SCRFD 5-point face detector (CUDA ONNX on GPU, automatic CPU fallback)
        self.face_detector = None
        try:
            import onnxruntime as ort
            from insightface.app import FaceAnalysis

            t0 = time.time()
            avail = ort.get_available_providers()
            use_cuda_ort = ("CUDAExecutionProvider" in avail) and (self.device.type == "cuda")
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if use_cuda_ort else ["CPUExecutionProvider"]
            fa = FaceAnalysis(
                name="buffalo_l",
                allowed_modules=["detection"],
                providers=providers,
            )
            fa.prepare(ctx_id=0 if use_cuda_ort else -1, det_size=(320, 320), det_thresh=0.30)
            self.face_detector = fa
            print(
                f"[NeuralFrontends] SCRFD buffalo_l loaded in {time.time() - t0:.2f}s (cuda_ort={use_cuda_ort})",
                flush=True,
            )
        except Exception as exc:
            print(f"[NeuralFrontends] Warning: SCRFD unavailable ({exc})", flush=True)

        # 2. IJCV-2025 LR-ASD (0.84M neural active-speaker detector)
        self.lr_asd: Optional[LRASDRunner] = None
        try:
            t0 = time.time()
            self.lr_asd = LRASDRunner(weight_path=lr_asd_weight, device=str(self.device))
            print(f"[NeuralFrontends] IJCV-2025 LR-ASD loaded in {time.time() - t0:.2f}s", flush=True)
        except Exception as exc:
            print(f"[NeuralFrontends] Warning: LR-ASD unavailable ({exc})", flush=True)

    def track_face_and_keypoints(
        self,
        frames_rgb: np.ndarray,
        fps: float = 25.0,
        detect_hz: float = 5.0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Run SCRFD at ~5Hz (with linear interpolation to full 25Hz) -> boxes [T,4], kps [T,5,2]."""
        T, H, W = frames_rgb.shape[:3]
        boxes = np.zeros((T, 4), dtype=np.float32)
        kps = np.zeros((T, 5, 2), dtype=np.float32)
        if T == 0:
            return boxes, kps

        if self.face_detector is None:
            s = min(H, W) * 0.45
            cx, cy = W * 0.5, H * 0.46
            boxes[:] = [cx - s * 0.5, cy - s * 0.5, cx + s * 0.5, cy + s * 0.5]
            return boxes, kps

        step = max(1, int(round(fps / max(detect_hz, 1.0))))
        sample_idxs = list(range(0, T, step))
        if sample_idxs[-1] != T - 1:
            sample_idxs.append(T - 1)

        det_idxs = []
        det_boxes = []
        det_kps = []
        prev_center: Optional[np.ndarray] = None

        for idx in sample_idxs:
            bgr = cv2.cvtColor(frames_rgb[idx], cv2.COLOR_RGB2BGR)
            faces = self.face_detector.get(bgr)
            if not faces:
                continue
            best = None
            best_score = -1e9
            for f in faces:
                x1, y1, x2, y2 = f.bbox
                area = max(1.0, (x2 - x1) * (y2 - y1))
                sc = float(getattr(f, "det_score", 0.5)) * (area ** 0.5)
                if prev_center is not None:
                    c = np.array([(x1 + x2) * 0.5, (y1 + y2) * 0.5], dtype=np.float32)
                    dist = float(np.linalg.norm(c - prev_center)) / max(W, H)
                    sc *= max(0.35, 1.0 - dist)
                if sc > best_score:
                    best_score = sc
                    best = f
            if best is not None:
                b = np.asarray(best.bbox, dtype=np.float32).copy()
                b[0::2] = np.clip(b[0::2], 0, W - 1)
                b[1::2] = np.clip(b[1::2], 0, H - 1)
                k = np.asarray(best.kps, dtype=np.float32).copy() if getattr(best, "kps", None) is not None else np.zeros((5, 2), dtype=np.float32)
                det_idxs.append(idx)
                det_boxes.append(b)
                det_kps.append(k)
                prev_center = np.array([(b[0] + b[2]) * 0.5, (b[1] + b[3]) * 0.5], dtype=np.float32)

        if not det_idxs:
            s = min(H, W) * 0.45
            cx, cy = W * 0.5, H * 0.46
            boxes[:] = [cx - s * 0.5, cy - s * 0.5, cx + s * 0.5, cy + s * 0.5]
            return boxes, kps

        det_idxs_arr = np.asarray(det_idxs, dtype=np.float32)
        det_boxes_arr = np.stack(det_boxes, axis=0)
        det_kps_arr = np.stack(det_kps, axis=0)
        t_all = np.arange(T, dtype=np.float32)

        for c in range(4):
            boxes[:, c] = np.interp(t_all, det_idxs_arr, det_boxes_arr[:, c])
        for p in range(5):
            for xy in range(2):
                kps[:, p, xy] = np.interp(t_all, det_idxs_arr, det_kps_arr[:, p, xy])

        return boxes, kps

    def analyze_video_tracks(
        self,
        frames_rgb: np.ndarray,
        wav_16k: np.ndarray,
        fps: float = 25.0,
    ) -> Dict[str, Any]:
        """Extract SCRFD 5-pt face tracks and 25Hz LR-ASD active-speaker logits."""
        t0 = time.time()
        face_boxes, kps = self.track_face_and_keypoints(frames_rgb, fps=fps)
        t_face = time.time() - t0

        ts = time.time()
        if self.lr_asd is not None:
            asd_scores = self.lr_asd.score_frames(frames_rgb, face_boxes, wav_16k)
        else:
            asd_scores = np.ones((len(frames_rgb),), dtype=np.float32)
        t_asd = time.time() - ts

        return {
            "face_boxes": face_boxes,
            "kps": kps,
            "asd_scores": asd_scores,
            "timings": {
                "scrfd_sec": round(t_face, 2),
                "lr_asd_sec": round(t_asd, 2),
                "frontends_total_sec": round(time.time() - t0, 2),
            },
        }
