"""30Hz Oculomotor, Reading-Saccade, Face-Kinematics & Conversational Prosody Encoder.

Designed specifically to defeat EXPERT live-interview cheaters who:
  - Place transparent AI overlays (Cluely / InterviewCoder) directly below the webcam lens
    (near-zero gaze offset, caught via 2-4 Hz horizontal micro-saccade staircases, line-return
    sweeps, fixation rigidity, and blink suppression).
  - Paraphrase AI answers (caught via micro-glance -> fluent-burst temporal periodicity and
    post-question dead-air latency vs spontaneous cognitive-formulation cadence).
  - Use human proxy lip-syncing (caught via mouth aperture / jaw kinematics vs audio energy).
"""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class GatedTemporalConvSSMBlock(nn.Module):
    """Lightweight linear-time Bi-Directional Gated Depthwise Temporal Mixer + SwiGLU FFN.

    Captures both rapid micro-saccades (30-100ms, kernel=3/5) and multi-second reading sweeps
    or dead-air latency windows (kernel=11/21) with O(T) complexity and zero external C++ deps.
    """

    def __init__(self, dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.in_proj = nn.Linear(dim, dim * 2)
        self.dw_short = nn.Conv1d(dim, dim, kernel_size=5, padding=2, groups=dim)
        self.dw_med = nn.Conv1d(dim, dim, kernel_size=11, padding=5, groups=dim)
        self.dw_long = nn.Conv1d(dim, dim, kernel_size=21, padding=10, groups=dim)
        self.mix = nn.Linear(dim * 3, dim)
        self.drop = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 4, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, D]
        h = self.norm1(x)
        val, gate = self.in_proj(h).chunk(2, dim=-1)
        val_t = val.transpose(1, 2)  # [B, D, T]
        c_s = self.dw_short(val_t)
        c_m = self.dw_med(val_t)
        c_l = self.dw_long(val_t)
        fused = torch.cat([c_s, c_m, c_l], dim=1).transpose(1, 2)
        h = self.mix(fused) * F.silu(gate)
        x = x + self.drop(h)
        x = x + self.ffn(self.norm2(x))
        return x


class KinematicsBehavioralStream(nn.Module):
    """Encodes 25-30Hz oculomotor + face kinematics + acoustic prosody trajectories.

    Expected input feature vector per frame (default F=48):
      [0:4]   left/right iris gaze yaw & pitch (normalized)
      [4:8]   gaze angular velocity (dx/dt, dy/dt) left/right
      [8:12]  gaze angular acceleration & horizontal-to-vertical saccade ratio
      [12:16] left/right Eye Aspect Ratio (EAR), blink flag, blink velocity
      [16:22] 6DoF head pose (pitch, yaw, roll) + head angular velocities
      [22:26] eye-head decoupling vector (gaze minus head orientation)
      [26:34] mouth/lip geometry (vertical aperture, width, aspect ratio, upper/lower lip vel, jaw drop, inner-lip area, asymmetry)
      [34:38] facial micro-expression & symmetry / skin luminance rPPG delta (mean R/G/B normalized diff)
      [38:44] aligned acoustic prosody (RMS energy, log-F0 pitch, F0 delta, voicing/VAD prob, spectral flux, ZCR)
      [44:48] conversational dynamics (time-since-speech-onset, pause duration, horizontal-saccade-staircase score, face_valid flag)
    """

    def __init__(
        self,
        in_features: int = 48,
        embed_dim: int = 384,
        num_layers: int = 4,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.in_norm = nn.LayerNorm(in_features)
        self.stem = nn.Sequential(
            nn.Linear(in_features, embed_dim),
            nn.GELU(),
            nn.LayerNorm(embed_dim),
        )
        # Differentiable Isotropic & Mirror-Invariant Oculomotor Physics Branch (fixes 4x eyelid-height
        # vertical distortion and learns real-scale horizontal reading vs natural gaze end-to-end!)
        self.iso_norm = nn.LayerNorm(14)
        self.iso_proj = nn.Sequential(
            nn.Linear(14, embed_dim // 2),
            nn.GELU(),
            nn.Linear(embed_dim // 2, embed_dim),
        )
        # Zero-init final projection so loading existing checkpoints starts with 0.00% drift!
        nn.init.zeros_(self.iso_proj[-1].weight)
        nn.init.zeros_(self.iso_proj[-1].bias)
        self.blocks = nn.ModuleList([
            GatedTemporalConvSSMBlock(embed_dim, dropout=dropout)
            for _ in range(num_layers)
        ])

        # Dedicated lip-motion projection for Audio-Visual Sync Matrix
        self.lip_proj = nn.Sequential(
            nn.Linear(embed_dim + 8, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )

        # Attentive pooling for global behavioral representation
        self.pool_attn = nn.Linear(embed_dim, 1)
        self.global_proj = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
        )
        # Auxiliary behavioral heads: [ai_copilot_reading, av_proxy_desync]
        self.aux_behavior_head = nn.Linear(embed_dim, 2)

    def _compute_isotropic_oculomotor(self, x_in: torch.Tensor) -> torch.Tensor:
        """Compute 14-dim differentiable isotropic & camera-mirror-invariant oculomotor features [B, T, 14]."""
        B, T, _ = x_in.shape
        gx = 0.5 * (x_in[..., 0] + x_in[..., 2])
        gy_raw = 0.5 * (x_in[..., 1] + x_in[..., 3])
        ear = 0.5 * (x_in[..., 12] + x_in[..., 13]).clamp(0.16, 0.38)
        blink = (x_in[..., 14] > 0.5).to(x_in.dtype)
        yaw = x_in[..., 17]
        pitch = x_in[..., 16]
        vad = x_in[..., 41]

        # True isotropic vertical gaze (same eye-width pixel scale as gx; suppress blink lid-drop spikes!)
        open_ear = ear.median(dim=-1, keepdim=True).values.clamp(0.18, 0.35)
        gy_iso = gy_raw * open_ear
        gy_mean = gy_iso.mean(dim=-1, keepdim=True)
        gy_clean = gy_iso * (1.0 - blink) + gy_mean * blink

        # 3-frame box smoothing suppresses 1px webcam jitter while preserving 100-240ms reading sweeps
        def _smooth(sig: torch.Tensor) -> torch.Tensor:
            if T < 3:
                return sig
            s = F.pad(sig.unsqueeze(1), (1, 1), mode="replicate")
            return (0.25 * s[:, :, :-2] + 0.50 * s[:, :, 1:-1] + 0.25 * s[:, :, 2:]).squeeze(1)

        gx_s = _smooth(gx)
        gy_s = _smooth(gy_clean)
        yaw_s = _smooth(yaw)

        def _delta(sig: torch.Tensor, step: int) -> torch.Tensor:
            if T <= step:
                return torch.zeros_like(sig)
            return F.pad(sig[:, step:] - sig[:, :-step], (step, 0))

        dx1 = _delta(gx_s, 1)
        dx3 = _delta(gx_s, 3)
        dx6 = _delta(gx_s, 6)
        dy1 = _delta(gy_s, 1)
        dy3 = _delta(gy_s, 3)
        dyaw3 = _delta(yaw_s, 3)

        # Window-level isotropic dispersion & eye-head decoupling (100% mirror-invariant!)
        gx_c = gx_s - gx_s.mean(dim=-1, keepdim=True)
        gx_std = gx_c.std(dim=-1, keepdim=True, unbiased=False).expand(-1, T)
        gy_std = (gy_s - gy_s.mean(dim=-1, keepdim=True)).std(dim=-1, keepdim=True, unbiased=False).expand(-1, T)
        yaw_std = (yaw_s - yaw_s.mean(dim=-1, keepdim=True)).std(dim=-1, keepdim=True, unbiased=False).expand(-1, T)
        hvr_iso = (gx_std / (gy_std + 0.005)).clamp(0.0, 10.0) * 0.2
        decouple_ratio = (gx_std / (yaw_std + 0.015)).clamp(0.0, 10.0) * 0.2
        hv_vel = dx3.abs() / (dx3.abs() + dy3.abs() + 0.015)
        eye_vs_head_vel = (dx3.abs() - 0.8 * dyaw3.abs()).clamp(-2.0, 2.0) * 5.0
        # Mirror-invariant sawtooth indicator: opposing sign between slow 12-frame drift and fast 3-frame return!
        dx12 = _delta(gx_s, 12)
        sawtooth_sym = torch.tanh(-(dx12 * dx3) * 180.0)
        blink_rate_win = blink.mean(dim=-1, keepdim=True).expand(-1, T)

        return torch.stack(
            [
                gx_c.abs() * 5.0,
                (gy_s - gy_s.mean(dim=-1, keepdim=True)) * 15.0,
                dx1.abs() * 25.0,
                dx3.abs() * 12.0,
                dx6.abs() * 8.0,
                dy1.abs() * 25.0,
                dy3.abs() * 12.0,
                hv_vel,
                eye_vs_head_vel,
                sawtooth_sym,
                hvr_iso,
                decouple_ratio,
                gy_std * 30.0,
                blink_rate_win * 4.0 + 0.25 * vad,
            ],
            dim=-1,
        )

    def forward(
        self,
        kinematics: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            kinematics: [B, T_k, F] 25Hz sequence (default T_k=100 for 4s window)
            valid_mask: optional [B, T_k] bool mask (True = face detected)
        """
        x_in = torch.nan_to_num(kinematics, nan=0.0, posinf=5.0, neginf=-5.0).clamp(-10.0, 10.0)
        x = self.stem(self.in_norm(x_in)) + self.iso_proj(self.iso_norm(self._compute_isotropic_oculomotor(x_in)))
        for blk in self.blocks:
            x = blk(x)

        # Explicit lip-kinematics enriched tokens for AV sync
        lip_raw = x_in[..., 26:34]
        lip_tokens = self.lip_proj(torch.cat([x, lip_raw], dim=-1))

        # Attentive mean + max pooling
        logits = self.pool_attn(x).squeeze(-1)
        if valid_mask is not None:
            logits = logits.masked_fill(~valid_mask, -1e4)
        alpha = F.softmax(logits, dim=-1).unsqueeze(-1)
        mean_pool = (x * alpha).sum(dim=1)
        max_pool = x.max(dim=1).values
        global_emb = self.global_proj(torch.cat([mean_pool, max_pool], dim=-1))

        return {
            "global_emb": global_emb,
            "seq_tokens": x,            # [B, T_k, D]
            "lip_tokens": lip_tokens,   # [B, T_k, D]
            "aux_logits": self.aux_behavior_head(global_emb),
        }
