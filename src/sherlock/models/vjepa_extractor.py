"""Meta V-JEPA 2.1 (384px) World-Model Spatiotemporal Feature & Prediction Residual Extractor.

Uses frozen `apiantonio/vjepa2.1-vit-large-384` (Meta's bleeding-edge 2026 V-JEPA 2.1 ViT-L-384
dense world model) on Blackwell GPU in BF16 to extract:
  1. `vjepa_tokens`: [B, 8, 1024] spatially-pooled temporal world-model embeddings (16 frames -> 8 tubelets)
  2. `vjepa_residual`: [B, 4] world-model temporal dynamics & second-order physics violation residual stats.
"""

from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 1, 3, 1, 1)


class VJEPA2WorldModelExtractor:
    """Fast BF16 batched wrapper around Meta's V-JEPA 2.1 ViT-L-384 world model."""

    def __init__(
        self,
        model_name: str = "apiantonio/vjepa2.1-vit-large-384",
        crop_size: int = 384,
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        self.model_name = model_name
        self.crop_size = crop_size
        self.device = torch.device(device)
        self.dtype = dtype
        self.model = AutoModel.from_pretrained(
            model_name, dtype=dtype, trust_remote_code=True
        ).to(self.device)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad = False

    def _preprocess(self, clips_rgb_uint8: np.ndarray) -> torch.Tensor:
        # clips_rgb_uint8: [B, T, H, W, 3] -> [B, T, 3, 384, 384] ImageNet normalized
        B, T, H, W, _ = clips_rgb_uint8.shape
        if H != self.crop_size or W != self.crop_size:
            resized = np.empty((B, T, self.crop_size, self.crop_size, 3), dtype=np.uint8)
            for b in range(B):
                for t in range(T):
                    resized[b, t] = cv2.resize(
                        clips_rgb_uint8[b, t], (self.crop_size, self.crop_size), interpolation=cv2.INTER_AREA
                    )
            clips = resized
        else:
            clips = clips_rgb_uint8

        x = torch.from_numpy(clips).permute(0, 1, 4, 2, 3).float() / 255.0  # [B, T, 3, H, W]
        x = (x - IMAGENET_MEAN) / IMAGENET_STD
        return x.to(device=self.device, dtype=self.dtype)

    @torch.inference_mode()
    def extract_batch(self, clips_rgb_uint8: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Args:
            clips_rgb_uint8: [B, 16, H, W, 3] uint8 RGB clips
        Returns:
            vjepa_tokens:   [B, 8, 1024] float16 temporal world-model tokens
            vjepa_residual: [B, 4] float32 world-model temporal dynamics residual statistics
        """
        B, T = clips_rgb_uint8.shape[0], clips_rgb_uint8.shape[1]
        pixel_values = self._preprocess(clips_rgb_uint8)

        if hasattr(self.model, "get_vision_features"):
            feats = self.model.get_vision_features(pixel_values_videos=pixel_values)
        else:
            out = self.model(pixel_values_videos=pixel_values)
            feats = out.last_hidden_state

        # V-JEPA 2.1-384 produces [B, 4608, 1024] = [B, 8 * 24 * 24, 1024] for T=16
        if feats.ndim == 3:
            N = feats.shape[1]
            t_tube = max(1, T // 2)
            if N % t_tube == 0:
                sp = N // t_tube
                feats_t = feats.view(B, t_tube, sp, -1).mean(dim=2)  # [B, 8, 1024]
            else:
                feats_t = F.adaptive_avg_pool1d(feats.transpose(1, 2), 8).transpose(1, 2)
        else:
            feats_t = feats.unsqueeze(1).expand(B, 8, -1)

        # World-model physical continuity & second-order trajectory violation residuals
        fn = F.normalize(feats_t.float(), dim=-1)
        if fn.shape[1] >= 3:
            d1 = 1.0 - (fn[:, 1:] * fn[:, :-1]).sum(dim=-1)
            pred_z = F.normalize(2.0 * fn[:, 1:-1] - fn[:, :-2], dim=-1)
            d2 = 1.0 - (pred_z * fn[:, 2:]).sum(dim=-1)
            res_stats = torch.stack(
                [d2.mean(dim=-1), d2.max(dim=-1).values, d2.std(dim=-1, unbiased=False), d1.mean(dim=-1)],
                dim=-1,
            )
        else:
            res_stats = torch.zeros(B, 4, device=self.device, dtype=torch.float32)

        return (
            feats_t.to(torch.float16).cpu().numpy(),
            res_stats.to(torch.float32).cpu().numpy(),
        )
