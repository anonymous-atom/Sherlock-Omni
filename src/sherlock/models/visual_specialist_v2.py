"""Sherlock-Visual-X v2 — 2026 Frontier 384x384 Multi-Task Visual Deepfake & Real-Time Face-Swap Specialist.

Architecture designed specifically to defeat modern 1080p real-time video-call face-swappers
(InSwapper-128, FaceFusion, Deep-Live-Cam, UniFace, SimSwap, BlendFace, E4S, FaceDancer),
real-time neural avatars (LivePortrait, MuseTalk, SadTalker, Wav2Lip, HyperReenact), and
2026 frontier Video-DiTs (Sora 2, Veo 3, Seedance 2.6, PixVerse V7, Kling, HunyuanVideo):

  1. Meta DINOv3 ViT-L/16 (lvd1689m, 1.689B images) running natively at 384x384 via 2D RoPE
     (576 spatial tokens = 2.94x higher spatial resolution than 224x224!), adapted with
     ICML 2025 Effort Orthogonal Subspace SVD (rank=32, top 12 blocks) + GenD LayerNorm tuning.
  2. Dual-Zone Inner-vs-Outer Boundary Spectral Branch:
     Computes SRM 3-kernel high-pass residuals + radial 2D-FFT log-magnitude spectra separately on:
       - Full 384x384 1.45x face crop
       - Inner face zone (central 56% — where real-time swappers paste 128px/256px + GFPGAN outputs)
       - Outer context ring (outer 44% — native 1080p hair/ears/jawline/neck camera sensor grain)
       - Explicit Inner-minus-Outer spectral contrast exposing universal blending seams!
  3. Multi-Task Forensic Heads:
       - `is_fake_logit`  : overall visual manipulation probability
       - `face_swap_logit`: specifically face-swap manipulation (InSwapper/UniFace/SimSwap/SBI/etc.)
       - `reenact_logit`  : specifically avatar/lip-sync/reenactment/Video-DiT manipulation
       - `metric`         : 128-d L2-normalized hyperspherical embedding (GenD / SupCon)
"""

from __future__ import annotations

from typing import Dict

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

from sherlock.models.effort_svd import compute_effort_orthogonal_loss, inject_effort_svd


class DualZoneBoundarySpectralBranch(nn.Module):
    """High-resolution SRM + 2D-FFT spectral encoder with explicit Inner-Face vs Outer-Ring Contrast.

    Directly targets the universal physical signature of real-time video-call face-swappers:
    synthesized inner-face resolution/restoration smoothness pasted onto native-resolution real skin/hair.
    """

    def __init__(self, embed_dim: int = 384) -> None:
        super().__init__()
        k1 = torch.tensor([[0, 0, 0], [0, -1, 1], [0, 0, 0]], dtype=torch.float32)
        k2 = torch.tensor([[0, 0, 0], [1, -2, 1], [0, 0, 0]], dtype=torch.float32) / 2.0
        k3 = torch.tensor([[-1, 2, -1], [2, -4, 2], [-1, 2, -1]], dtype=torch.float32) / 4.0
        kernels = torch.stack([k1, k2, k3], dim=0)
        weight = torch.zeros(9, 3, 3, 3)
        for c in range(3):
            for k in range(3):
                weight[c * 3 + k, c] = kernels[k]
        self.register_buffer("srm_weight", weight)

        self.conv = nn.Sequential(
            nn.Conv2d(9, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.GELU(),
            nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.GELU(),
        )
        self.fft_mlp = nn.Sequential(
            nn.Linear(32, 96),
            nn.LayerNorm(96),
            nn.GELU(),
            nn.Linear(96, 64),
        )
        # Full SRM (128) + Inner SRM (128) + Outer SRM (128) + |Inner - Outer| SRM (128) + Dual FFT (64)
        self.out_proj = nn.Sequential(
            nn.Linear(128 * 4 + 64, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
            nn.LayerNorm(embed_dim),
        )

    @staticmethod
    def _fft_profile(x: torch.Tensor) -> torch.Tensor:
        gray = x.float().mean(dim=1)  # [N, H, W]
        mag = torch.log1p(torch.abs(torch.fft.rfft2(gray, norm="ortho")))
        return F.adaptive_avg_pool2d(mag.unsqueeze(1), (4, 4)).flatten(1)  # [N, 16]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [N, 3, H, W] normalized 384x384 face crops."""
        N, _, H, W = x.shape
        hp = F.conv2d(x, self.srm_weight.to(x.dtype), padding=1)
        fmap = self.conv(hp)  # [N, 128, H/8, W/8]
        fh, fw = fmap.shape[-2], fmap.shape[-1]

        # Inner face zone (central ~56%) vs Outer context ring (jawline/hair/neck/background)
        y0, y1 = int(fh * 0.22), max(int(fh * 0.22) + 1, int(fh * 0.78))
        x0, x1 = int(fw * 0.22), max(int(fw * 0.22) + 1, int(fw * 0.78))

        full_srm = fmap.mean(dim=(2, 3))
        inner_srm = fmap[:, :, y0:y1, x0:x1].mean(dim=(2, 3))
        mask_outer = torch.ones((1, 1, fh, fw), device=fmap.device, dtype=fmap.dtype)
        mask_outer[:, :, y0:y1, x0:x1] = 0.0
        outer_srm = (fmap * mask_outer).sum(dim=(2, 3)) / mask_outer.sum().clamp(min=1.0)
        contrast_srm = inner_srm - outer_srm

        # Dual-zone FFT: full crop vs inner swapped face (delta exposes 128px upscaling frequency drop!)
        iy0, iy1 = int(H * 0.22), max(int(H * 0.22) + 8, int(H * 0.78))
        ix0, ix1 = int(W * 0.22), max(int(W * 0.22) + 8, int(W * 0.78))
        fft_full = self._fft_profile(x)
        fft_inner = self._fft_profile(x[:, :, iy0:iy1, ix0:ix1])
        fft_feat = self.fft_mlp(torch.cat([fft_full, fft_inner - fft_full], dim=-1).to(x.dtype))

        return self.out_proj(torch.cat([full_srm, inner_srm, outer_srm, contrast_srm, fft_feat], dim=-1))


class VisualForensicSpecialistV2(nn.Module):
    """384x384 DINOv3-L/16 Effort-SVD + Dual-Zone Boundary Spectral Multi-Task Forensic Model."""

    def __init__(
        self,
        backbone_name: str = "hf-hub:timm/vit_large_patch16_dinov3.lvd1689m",
        embed_dim: int = 384,
        effort_rank: int = 32,
        effort_top_layers: int = 12,
        dropout: float = 0.15,
        pretrained: bool = True,
        gradient_checkpointing: bool = True,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone_name
        self.embed_dim = embed_dim
        self.vision_backbone = timm.create_model(
            backbone_name,
            pretrained=pretrained,
            num_classes=0,
            dynamic_img_size=True,
        )
        if gradient_checkpointing and hasattr(self.vision_backbone, "set_grad_checkpointing"):
            self.vision_backbone.set_grad_checkpointing(True)

        num_layers = len(getattr(self.vision_backbone, "blocks", []))
        target_layers = list(range(max(0, num_layers - effort_top_layers), num_layers)) if num_layers else None
        self.effort_layers = inject_effort_svd(
            self.vision_backbone,
            target_suffixes=("qkv", "proj", "q_proj", "k_proj", "v_proj", "out_proj"),
            residual_rank=effort_rank,
            layer_indices=target_layers,
            tune_layernorm=True,
        )

        vis_dim = int(getattr(self.vision_backbone, "num_features", 1024))
        self.vis_proj = nn.Sequential(
            nn.LayerNorm(vis_dim),
            nn.Linear(vis_dim, embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, embed_dim),
            nn.LayerNorm(embed_dim),
        )
        self.spectral_branch = DualZoneBoundarySpectralBranch(embed_dim=embed_dim)
        self.fuse = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, embed_dim),
            nn.LayerNorm(embed_dim),
        )
        self.metric_proj = nn.Sequential(
            nn.Linear(embed_dim, 256),
            nn.GELU(),
            nn.Linear(256, 128),
        )
        # 3 clean disentangled forensic heads: [is_fake, face_swap, reenact_avatar_dit]
        self.fake_head = nn.Linear(embed_dim, 1)
        self.face_swap_head = nn.Linear(embed_dim, 1)
        self.reenact_head = nn.Linear(embed_dim, 1)

    def orthogonal_loss(self) -> torch.Tensor:
        return compute_effort_orthogonal_loss(self.vision_backbone)

    def forward(self, frames: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Accepts [B, 3, H, W] (single frames) OR [B, T, 3, H, W] (video window clips)."""
        if frames.ndim == 5:
            B, T, C, H, W = frames.shape
            flat = frames.reshape(B * T, C, H, W)
        else:
            B, T = frames.shape[0], 1
            flat = frames

        vis_raw = self.vision_backbone(flat)  # [B*T, 1024]
        vis_emb = self.vis_proj(vis_raw)
        spec_emb = self.spectral_branch(flat)
        fused = self.fuse(torch.cat([vis_emb, spec_emb], dim=-1))  # [B*T, D]

        # Frame-level logits + window pooling (max+mean mix preserves brief face-swap flickers!)
        f_fake = self.fake_head(fused).squeeze(-1).reshape(B, T)
        f_swap = self.face_swap_head(fused).squeeze(-1).reshape(B, T)
        f_reen = self.reenact_head(fused).squeeze(-1).reshape(B, T)

        if T == 1:
            fake_logit = f_fake[:, 0]
            swap_logit = f_swap[:, 0]
            reen_logit = f_reen[:, 0]
            emb_pool = fused
        else:
            # Top-k + mean pooling across frames so transient profile-angle swap artifacts aren't diluted!
            k_top = max(1, min(3, T))
            fake_logit = 0.55 * f_fake.mean(dim=1) + 0.45 * f_fake.topk(k_top, dim=1).values.mean(dim=1)
            swap_logit = 0.55 * f_swap.mean(dim=1) + 0.45 * f_swap.topk(k_top, dim=1).values.mean(dim=1)
            reen_logit = 0.55 * f_reen.mean(dim=1) + 0.45 * f_reen.topk(k_top, dim=1).values.mean(dim=1)
            emb_pool = fused.reshape(B, T, -1).mean(dim=1)

        metric = F.normalize(self.metric_proj(emb_pool), dim=-1)
        return {
            "is_fake_logit": fake_logit,
            "face_swap_logit": swap_logit,
            "reenact_logit": reen_logit,
            "frame_fake_logits": f_fake,
            "frame_swap_logits": f_swap,
            "metric": metric,
            "emb": emb_pool,
        }
