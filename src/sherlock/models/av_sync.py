"""Fine-Grained Phoneme-Viseme Audio-Visual Temporal Offset Correlation Module.

Explicitly measures cross-modal synchronization across lags tau in [-max_lag, +max_lag] frames
(at 25 Hz: +/- 10 frames = -400ms to +400ms in 40ms steps).

Catches:
  - Human proxy speaking off-camera while on-camera candidate mouths words (80-250ms lag + viseme mismatch)
  - Real-time voice conversion (Seed-VC / RVC) algorithmic pipeline latency
  - Diffusion / real-time lip-sync avatars (MuseTalk / LatentSync / HeyGen) micro-coherence drops
"""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


class AVSyncCorrelationModule(nn.Module):
    """Computes explicit lag correlation curves + time-resolved lag maps between audio and lip tokens."""

    def __init__(
        self,
        embed_dim: int = 384,
        sync_dim: int = 192,
        max_lag_frames: int = 10,  # +/- 10 frames @ 25Hz = +/- 400ms
        fps: float = 25.0,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.max_lag = max_lag_frames
        self.num_lags = 2 * max_lag_frames + 1
        self.fps = fps

        self.audio_sync_proj = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, sync_dim),
            nn.GELU(),
            nn.Linear(sync_dim, sync_dim),
        )
        self.visual_sync_proj = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, sync_dim),
            nn.GELU(),
            nn.Linear(sync_dim, sync_dim),
        )
        self.logit_scale = nn.Parameter(torch.tensor(2.3))  # exp(2.3) ~ 10.0

        # Encode full time-resolved lag map [B, 2K+1, T] -> sync forensic embedding
        self.map_encoder = nn.Sequential(
            nn.Conv1d(self.num_lags, 128, kernel_size=5, padding=2),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.Conv1d(128, 128, kernel_size=5, padding=2),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.sync_head = nn.Sequential(
            nn.Linear(128 * 2 + self.num_lags + 3, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )
        self.register_buffer(
            "lag_ms_grid",
            torch.arange(-max_lag_frames, max_lag_frames + 1, dtype=torch.float32) * (1000.0 / fps),
        )

    def forward(
        self,
        audio_tokens: torch.Tensor,
        lip_tokens: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            audio_tokens: [B, T_a, D] (typically 50Hz from WavLM)
            lip_tokens:   [B, T_v, D] (typically 25Hz from KinematicsStream)
        """
        B, T_v, D = lip_tokens.shape
        # Resample audio tokens to exact visual frame grid T_v (25 Hz)
        if audio_tokens.shape[1] != T_v:
            a_aligned = F.interpolate(
                audio_tokens.transpose(1, 2), size=T_v, mode="linear", align_corners=False
            ).transpose(1, 2)
        else:
            a_aligned = audio_tokens

        a_emb = F.normalize(self.audio_sync_proj(a_aligned), dim=-1)  # [B, T, S]
        v_emb = F.normalize(self.visual_sync_proj(lip_tokens), dim=-1)  # [B, T, S]

        # Build time-resolved lag correlation map: M[b, lag_idx, t] = <a[t], v[t + lag]>
        lag_maps = []
        lag_means = []
        scale = self.logit_scale.exp().clamp(1.0, 30.0)

        for lag in range(-self.max_lag, self.max_lag + 1):
            if lag == 0:
                sim = (a_emb * v_emb).sum(dim=-1)  # [B, T]
                lag_maps.append(sim)
                lag_means.append(sim.mean(dim=-1))
            elif lag > 0:
                valid = (a_emb[:, :-lag] * v_emb[:, lag:]).sum(dim=-1)  # [B, T-lag]
                padded = F.pad(valid, (0, lag), value=0.0)
                lag_maps.append(padded)
                lag_means.append(valid.mean(dim=-1))
            else:
                k = -lag
                valid = (a_emb[:, k:] * v_emb[:, :-k]).sum(dim=-1)  # [B, T-k]
                padded = F.pad(valid, (k, 0), value=0.0)
                lag_maps.append(padded)
                lag_means.append(valid.mean(dim=-1))

        lag_map = torch.stack(lag_maps, dim=1)       # [B, 2K+1, T]
        lag_curve = torch.stack(lag_means, dim=-1)   # [B, 2K+1]
        lag_logits = lag_curve * scale               # [B, 2K+1]

        # Soft-argmax expected AV offset in milliseconds
        lag_probs = F.softmax(lag_logits, dim=-1)
        est_offset_ms = (lag_probs * self.lag_ms_grid.to(lag_probs.dtype)).sum(dim=-1)  # [B]

        # Key summary forensic statistics: zero-lag coherence, max coherence, zero-vs-best margin
        zero_sim = lag_curve[:, self.max_lag : self.max_lag + 1]
        best_sim = lag_curve.max(dim=-1, keepdim=True).values
        peak_margin = zero_sim - best_sim  # 0 when perfectly synced; negative when drifted!
        summary_stats = torch.cat([zero_sim, best_sim, peak_margin], dim=-1)

        encoded_map = self.map_encoder(lag_map)  # [B, 128, T]
        map_mean = encoded_map.mean(dim=-1)
        map_std = encoded_map.std(dim=-1, unbiased=False)

        sync_emb = self.sync_head(torch.cat([map_mean, map_std, lag_curve, summary_stats], dim=-1))

        return {
            "sync_emb": sync_emb,                 # [B, D]
            "lag_logits": lag_logits,             # [B, 2K+1]
            "lag_curve": lag_curve,               # [B, 2K+1]
            "est_offset_ms": est_offset_ms,       # [B]
            "zero_lag_coherence": zero_sim.squeeze(-1),
            "audio_sync_seq": a_emb,              # [B, T, S] for SSL InfoNCE
            "visual_sync_seq": v_emb,             # [B, T, S] for SSL InfoNCE
        }
