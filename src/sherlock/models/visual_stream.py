"""Dual Visual Forensic Stream:
  Branch A: CLIP ViT-L/14 (or SigLIP2) with Effort Orthogonal Subspace SVD Adaptation (ICML 2025)
  Branch B: Meta V-JEPA 2 World-Model Spatiotemporal Dynamics + Latent Prediction Residual
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

from sherlock.models.effort_svd import compute_effort_orthogonal_loss, inject_effort_svd


class TemporalDifferenceEncoder(nn.Module):
    """Encodes frame-level visual embeddings and their inter-frame forensic residuals."""

    def __init__(self, in_dim: int, embed_dim: int = 384, dropout: float = 0.15) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.LayerNorm(in_dim * 2),
            nn.Linear(in_dim * 2, embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, embed_dim),
            nn.LayerNorm(embed_dim),
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=6,
            dim_feedforward=embed_dim * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.temporal_tf = nn.TransformerEncoder(encoder_layer, num_layers=2, enable_nested_tensor=False)
        self.pool_attn = nn.Linear(embed_dim, 1)

    def forward(self, frame_feats: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            frame_feats: [B, T, D_in]
        Returns:
            global_emb: [B, embed_dim]
            seq_tokens: [B, T, embed_dim]
        """
        # Inter-frame delta exposes temporal face-swap flicker & lip-inpainting boundary jitter
        diffs = torch.zeros_like(frame_feats)
        if frame_feats.shape[1] > 1:
            diffs[:, 1:] = frame_feats[:, 1:] - frame_feats[:, :-1]
            diffs[:, 0] = diffs[:, 1]
        x = self.proj(torch.cat([frame_feats, diffs], dim=-1))
        # Run tiny 2-layer temporal_tf in FP32 to avoid Blackwell (sm_120) cu132 BF16 cublasGemmStridedBatchedEx fault
        with torch.amp.autocast("cuda", enabled=False):
            seq = self.temporal_tf(x.float())
        seq = seq.to(x.dtype)
        alpha = F.softmax(self.pool_attn(seq).squeeze(-1), dim=-1).unsqueeze(-1)
        pooled = (seq * alpha).sum(dim=1)
        return pooled, seq


class VJEPA2WorldModelBranch(nn.Module):
    """Consumes Meta V-JEPA 2 spatiotemporal embeddings + prediction residuals.

    Supports both:
      1. Fast cached V-JEPA 2 features during training (precomputed on frozen V-JEPA 2 ViT-L
         in BF16 so we get world-model physics at zero training overhead), and
      2. Live on-the-fly V-JEPA 2 extraction during streaming inference.
    """

    def __init__(
        self,
        vjepa_dim: int = 1024,
        embed_dim: int = 384,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.vjepa_dim = vjepa_dim
        self.temporal_proj = nn.Sequential(
            nn.LayerNorm(vjepa_dim),
            nn.Linear(vjepa_dim, embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, embed_dim),
            nn.LayerNorm(embed_dim),
        )
        # Lightweight learned latent transition predictor to measure world-model residual
        # (authentic human facial physics -> low transition residual; deepfake/puppetry -> high spike)
        self.transition_pred = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )
        self.residual_fusion = nn.Sequential(
            nn.Linear(embed_dim * 2 + 4, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, embed_dim),
        )

    def forward(
        self,
        vjepa_tokens: torch.Tensor,
        vjepa_ext_residual: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            vjepa_tokens: [B, T_j, 1024] temporally pooled V-JEPA 2 ViT-L tokens (typically T_j=8)
            vjepa_ext_residual: optional [B, 4] precomputed V-JEPA 2 masked predictor residual stats
                                (mean, max, std, temporal_jump)
        """
        seq = self.temporal_proj(vjepa_tokens)  # [B, T_j, D]
        mean_pool = seq.mean(dim=1)
        std_pool = seq.std(dim=1, unbiased=False) if seq.shape[1] > 1 else torch.zeros_like(mean_pool)

        # Internal latent transition prediction residual (self-consistency margin)
        if seq.shape[1] > 1:
            pred_next = self.transition_pred(seq[:, :-1])
            target_next = seq[:, 1:].detach()
            step_res = 1.0 - F.cosine_similarity(pred_next, target_next, dim=-1)  # [B, T_j-1]
            res_mean = step_res.mean(dim=-1, keepdim=True)
            res_max = step_res.max(dim=-1, keepdim=True).values
            res_std = step_res.std(dim=-1, unbiased=False, keepdim=True)
            res_p90 = torch.quantile(step_res.float(), 0.9, dim=-1, keepdim=True).to(seq.dtype)
            internal_stats = torch.cat([res_mean, res_max, res_std, res_p90], dim=-1)
        else:
            internal_stats = torch.zeros(seq.shape[0], 4, device=seq.device, dtype=seq.dtype)

        if vjepa_ext_residual is not None:
            res_stats = 0.5 * internal_stats + 0.5 * vjepa_ext_residual.to(seq.dtype)
        else:
            res_stats = internal_stats

        global_emb = self.residual_fusion(torch.cat([mean_pool, std_pool, res_stats], dim=-1))
        return {
            "global_emb": global_emb,
            "seq_tokens": seq,
            "residual_score": res_stats[:, 0],  # scalar world-model anomaly score
            "residual_stats": res_stats,
        }


class HighFreqSpectralBranch(nn.Module):
    """Lightweight dual-domain SRM high-pass + radial 2D FFT spectral forensic residual encoder.

    Complements Effort-SVD CLIP-L by capturing subtle diffusion upsampling, blending seam,
    and frequency-domain anomalies even on single images or heavy skin-smoothed frames.
    """

    def __init__(self, embed_dim: int = 384) -> None:
        super().__init__()
        # Fixed 3-kernel Steganalysis Rich Model (SRM) high-pass filters (expanded across RGB)
        k1 = torch.tensor([[0, 0, 0], [0, -1, 1], [0, 0, 0]], dtype=torch.float32)
        k2 = torch.tensor([[0, 0, 0], [1, -2, 1], [0, 0, 0]], dtype=torch.float32) / 2.0
        k3 = torch.tensor([[-1, 2, -1], [2, -4, 2], [-1, 2, -1]], dtype=torch.float32) / 4.0
        kernels = torch.stack([k1, k2, k3], dim=0)  # [3, 3, 3]
        # Apply each of the 3 SRM kernels to each of the 3 RGB channels -> 9 high-pass maps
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
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        # 2D FFT log-magnitude radial spectrum encoder (16 frequency bands)
        self.fft_mlp = nn.Sequential(
            nn.Linear(16, 64),
            nn.GELU(),
            nn.Linear(64, 64),
        )
        self.out_proj = nn.Sequential(
            nn.Linear(128 + 64, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
        )

    def _fft_radial_profile(self, x: torch.Tensor) -> torch.Tensor:
        # x: [N, 3, H, W]
        gray = x.float().mean(dim=1)  # [N, H, W]
        mag = torch.log1p(torch.abs(torch.fft.rfft2(gray, norm="ortho")))  # [N, H, W//2+1]
        # Pool into 4x4 frequency grid -> 16 spectral bands
        pooled = F.adaptive_avg_pool2d(mag.unsqueeze(1), (4, 4)).flatten(1)  # [N, 16]
        return pooled.to(x.dtype)

    def forward(self, flat_frames: torch.Tensor, B: int, T_v: int) -> torch.Tensor:
        # flat_frames: [B*T_v, 3, H, W]
        hp = F.conv2d(flat_frames, self.srm_weight.to(flat_frames.dtype), padding=1)
        srm_feat = self.conv(hp).flatten(1)  # [B*T_v, 128]
        fft_feat = self.fft_mlp(self._fft_radial_profile(flat_frames))  # [B*T_v, 64]
        emb = self.out_proj(torch.cat([srm_feat, fft_feat], dim=-1))  # [B*T_v, D]
        return emb.reshape(B, T_v, -1).mean(dim=1)  # [B, D]


class VisualForensicStream(nn.Module):
    """Tri-Domain 2026 Frontier Visual Forensic Backbone:
      1. Meta DINOv3 ViT-L/16 (lvd1689m, 1.689B images) with Effort Orthogonal Subspace SVD (ICML 2025)
      2. High-Freq SRM + 2D FFT Spectral Residual Branch
      3. Meta V-JEPA 2.1 ViT-L-384 World-Model Temporal Dynamics & Prediction Residual
    """

    def __init__(
        self,
        backbone_name: str = "hf-hub:timm/vit_large_patch16_dinov3.lvd1689m",
        embed_dim: int = 384,
        effort_rank: int = 32,
        effort_top_layers: int = 12,
        vjepa_dim: int = 1024,
        dropout: float = 0.15,
        pretrained: bool = True,
        gradient_checkpointing: bool = True,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone_name
        if pretrained:
            self.vision_backbone = timm.create_model(backbone_name, pretrained=True, num_classes=0)
        else:
            self.vision_backbone = timm.create_model("vit_small_patch16_224", pretrained=False, num_classes=0)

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
        self.spatial_temporal = TemporalDifferenceEncoder(vis_dim, embed_dim=embed_dim, dropout=dropout)
        self.spectral_branch = HighFreqSpectralBranch(embed_dim=embed_dim)
        self.vjepa_branch = VJEPA2WorldModelBranch(vjepa_dim=vjepa_dim, embed_dim=embed_dim, dropout=dropout)

        # Learnable fallback token when V-JEPA 2.1 features are omitted (e.g. single-image wild benchmark!)
        self.no_vjepa_token = nn.Parameter(torch.randn(1, 1, vjepa_dim) * 0.02)

        self.spatial_spectral_fuse = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
        )
        self.fusion = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, embed_dim),
        )
        # Auxiliary visual forensic heads: [face_swap, face_reenact_lipsync] + Stage-0 spatial specialist head
        self.aux_visual_head = nn.Linear(embed_dim, 2)
        self.spatial_fake_head = nn.Linear(embed_dim, 1)
        # Physics-grounded Temporal Replay / Loop Autocorrelation encoder (catches OBS virtual-cam loops!)
        self.replay_mlp = nn.Sequential(
            nn.Linear(6, 64),
            nn.GELU(),
            nn.Linear(64, embed_dim),
            nn.LayerNorm(embed_dim),
        )
        self.replay_gate = nn.Parameter(torch.tensor(0.25))

    def _compute_replay_physics(self, face_frames: torch.Tensor, cls_feats: torch.Tensor) -> torch.Tensor:
        """Compute generator-agnostic temporal loop / palindrome / frozen-frame physics [B, 6]."""
        B, T_v = cls_feats.shape[:2]
        device = cls_feats.device
        if T_v < 4:
            return torch.zeros(B, 6, device=device, dtype=torch.float32)

        f_norm = F.normalize(cls_feats.float(), dim=-1)  # [B, T, D]
        sim = torch.bmm(f_norm, f_norm.transpose(1, 2))  # [B, T, T]

        # Mask out self & immediate neighbors (|i - j| <= 1) to isolate non-adjacent frame repeats!
        idx = torch.arange(T_v, device=device)
        non_adj = (idx.unsqueeze(0) - idx.unsqueeze(1)).abs() >= 2
        sim_non_adj = sim.masked_fill(~non_adj.unsqueeze(0), -1.0)
        max_non_adj_sim = sim_non_adj.amax(dim=(1, 2))  # [B]
        top2_non_adj_sim = sim_non_adj.flatten(1).topk(k=min(4, T_v), dim=1).values.mean(dim=1)

        # Palindrome / boomerang symmetry: sim(t, T-1-t)
        pal_sims = torch.stack([sim[:, t, T_v - 1 - t] for t in range(T_v // 2)], dim=1).mean(dim=1)

        # Pixel-space L1 non-adjacent minimum difference (downsampled to 16x16 for Blackwell-safe pure elementwise speed!)
        small = F.adaptive_avg_pool2d(face_frames.float().reshape(B * T_v, 3, face_frames.shape[-2], face_frames.shape[-1]), (16, 16))
        small = small.reshape(B, T_v, -1)  # [B, T, 768]
        pdist = (small.unsqueeze(2) - small.unsqueeze(1)).abs().mean(dim=-1)  # [B, T, T]
        pdist_non_adj = pdist.masked_fill(~non_adj.unsqueeze(0), 10.0)
        min_non_adj_l1 = pdist_non_adj.amin(dim=(1, 2))  # near 0 for OBS loops!
        adj_l1 = torch.stack([pdist[:, t, t + 1] for t in range(T_v - 1)], dim=1)
        adj_mean_l1 = adj_l1.mean(dim=1)
        # Excursion + absolute-pixel + consecutive-sequence verified OBS replay loop detector:
        # A genuine OBS virtual-camera loop (periodic or ping-pong) MUST:
        #   1. Move away between frame i and j (excursion > 0.11 in ImageNet-norm L1),
        #   2. Return to NEAR-IDENTICAL pixels (absolute ret < 0.085, immune to human head-turn & return!),
        #   3. Satisfy EITHER >=3 distinct pixel-identical excursion-verified pairs OR >=2 consecutive
        #      sequence-matched pairs ((i+1, j+1) periodic or (i+1, j-1) ping-pong with L1 < 0.095).
        pair_scores = []
        seq_scores = []
        for i in range(T_v - 2):
            for j in range(i + 2, T_v):
                exc = pdist[:, i, i + 1 : j].amax(dim=1)  # max movement away from frame i before returning at j
                ret = pdist[:, i, j]
                exc_gate = torch.sigmoid((exc - 0.11) * 35.0)
                ret_sharp = (1.0 - ret / (exc + 1e-4)).clamp(0.0, 1.0).pow(2.0)
                abs_gate = torch.sigmoid((0.085 - ret) * 55.0)
                base_sc = exc_gate * ret_sharp * abs_gate
                pair_scores.append(base_sc)
                # Consecutive temporal phase check (periodic: i+1->j+1, ping-pong: i+1->j-1)
                seq_ret = torch.full_like(ret, 10.0)
                if j + 1 < T_v:
                    seq_ret = torch.minimum(seq_ret, pdist[:, i + 1, j + 1])
                if j - 1 > i + 1:
                    seq_ret = torch.minimum(seq_ret, pdist[:, i + 1, j - 1])
                seq_gate = torch.sigmoid((0.095 - seq_ret) * 45.0)
                seq_scores.append(base_sc * seq_gate)
        pair_mat = torch.stack(pair_scores, dim=1)  # [B, N_pairs]
        seq_mat = torch.stack(seq_scores, dim=1)
        k_top = min(3, pair_mat.shape[1])
        k_seq = min(2, seq_mat.shape[1])
        loop_pair = pair_mat.topk(k=k_top, dim=1, largest=True).values[:, -1]
        loop_seq = seq_mat.topk(k=k_seq, dim=1, largest=True).values[:, -1]
        loop_ratio = torch.maximum(loop_pair, loop_seq)

        return torch.stack(
            [max_non_adj_sim, top2_non_adj_sim, pal_sims, min_non_adj_l1.clamp(0.0, 2.0), adj_mean_l1.clamp(0.0, 2.0), loop_ratio],
            dim=-1,
        )

    def orthogonal_loss(self) -> torch.Tensor:
        return compute_effort_orthogonal_loss(self.vision_backbone)

    def forward(
        self,
        face_frames: torch.Tensor,
        vjepa_tokens: Optional[torch.Tensor] = None,
        vjepa_residual: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            face_frames: [B, T_v, 3, 224, 224] ImageNet-normalized face-aligned frames
            vjepa_tokens: optional [B, T_j, 1024] V-JEPA 2.1-384 temporal tokens
            vjepa_residual: optional [B, 4] V-JEPA 2.1 world-model prediction residual stats
        """
        B, T_v, C, H, W = face_frames.shape
        flat = face_frames.reshape(B * T_v, C, H, W)
        cls_feats = self.vision_backbone(flat).reshape(B, T_v, -1)  # [B, T_v, vis_dim]

        spatial_emb_raw, spatial_seq = self.spatial_temporal(cls_feats)
        spectral_emb = self.spectral_branch(flat, B, T_v)
        spatial_emb_pure = self.spatial_spectral_fuse(torch.cat([spatial_emb_raw, spectral_emb], dim=-1))

        # Temporal Replay / Loop Autocorrelation Physics (catches OBS virtual-cam loops!)
        replay_phys = self._compute_replay_physics(face_frames, cls_feats)  # [B, 6] float32
        replay_emb = self.replay_mlp(replay_phys.to(spatial_emb_pure.dtype))
        spatial_emb = spatial_emb_pure + self.replay_gate * replay_emb

        if vjepa_tokens is None:
            vjepa_tokens = self.no_vjepa_token.expand(B, 4, -1)
        vjepa_out = self.vjepa_branch(vjepa_tokens, vjepa_residual)

        global_emb = self.fusion(torch.cat([spatial_emb, vjepa_out["global_emb"]], dim=-1))
        aux_logits = self.aux_visual_head(global_emb)
        # Preserve pure Stage-0 spatial specialist logit on spatial_emb_pure (invariant to T_v=1 single frames!)
        spatial_fake_logit = self.spatial_fake_head(spatial_emb_pure).squeeze(-1)

        return {
            "global_emb": global_emb,
            "spatial_emb": spatial_emb,
            "spatial_emb_pure": spatial_emb_pure,
            "vjepa_emb": vjepa_out["global_emb"],
            "seq_tokens": torch.cat([spatial_seq, vjepa_out["seq_tokens"]], dim=1),
            "vjepa_residual_score": vjepa_out["residual_score"],
            "replay_physics": replay_phys,
            "aux_logits": aux_logits,
            "spatial_fake_logit": spatial_fake_logit,
        }
