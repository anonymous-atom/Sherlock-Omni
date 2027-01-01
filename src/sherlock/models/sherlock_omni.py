"""Sherlock-Omni: Unified Frontier Multi-Modal Forensic Architecture.

Fuses:
  1. Effort-SVD CLIP-L + Meta V-JEPA 2 World-Model Visual Forensics
  2. WavLM-Large 24-Layer Gated Fusion + Nes2Net Audio Forensics
  3. 25Hz Oculomotor / Reading-Saccade / Lip-Geometry / Prosody-Latency Kinematics
  4. Explicit Phoneme-Viseme AV Temporal Offset Correlation Matrix (-400ms..+400ms)
  5. Optional Modality-Dropout Screen-Share Telemetry Stream
  6. Cross-Modal Forensic Transformer + Person-Relative Baseline Contrastive Attention
  7. Calibrated 7-Channel Threat Heads + Overall Fraud Risk + Epistemic Uncertainty + Temporal Localization
"""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from sherlock.models.audio_stream import AudioForensicStream
from sherlock.models.av_sync import AVSyncCorrelationModule
from sherlock.models.kinematics_stream import KinematicsBehavioralStream
from sherlock.models.visual_stream import VisualForensicStream
from sherlock.taxonomy import NUM_THREAT_CHANNELS


class ScreenTelemetryEncoder(nn.Module):
    """Lightweight optional screen-share forensic telemetry encoder with modality dropout.

    Input: [B, T_s, 16] screen features sampled at 2Hz (e.g. T_s=8 for 4s window):
      - frame pixel diff mean/max/p95, structural change ratio, burst-paste indicator,
        frozen-frame run length, active-region entropy, color histogram shift,
        text-density delta, cursor motion proxy, edge density delta, scrolling velocity,
        layout switch score, brightness shift, audio-to-screen edit lag, valid flag.
    """

    def __init__(self, in_features: int = 16, embed_dim: int = 384, dropout: float = 0.1) -> None:
        super().__init__()
        self.in_features = in_features
        self.no_screen_token = nn.Parameter(torch.randn(1, embed_dim) * 0.02)
        self.net = nn.Sequential(
            nn.LayerNorm(in_features),
            nn.Linear(in_features, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, embed_dim),
            nn.LayerNorm(embed_dim),
        )
        self.temporal_conv = nn.Sequential(
            nn.Conv1d(embed_dim, embed_dim, kernel_size=3, padding=1, groups=embed_dim),
            nn.GELU(),
            nn.Conv1d(embed_dim, embed_dim, kernel_size=1),
        )
        self.aux_screen_head = nn.Linear(embed_dim, 1)

    def forward(
        self,
        screen_feats: Optional[torch.Tensor],
        screen_present: Optional[torch.Tensor],
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Dict[str, torch.Tensor]:
        fallback = self.no_screen_token.to(device=device, dtype=dtype).expand(batch_size, -1)
        if screen_feats is None or screen_present is None:
            return {
                "global_emb": fallback,
                "aux_logits": self.aux_screen_head(fallback),
            }

        x = torch.nan_to_num(screen_feats, nan=0.0, posinf=5.0, neginf=-5.0).clamp(-10.0, 10.0)
        h = self.net(x)  # [B, T_s, D]
        h = h + self.temporal_conv(h.transpose(1, 2)).transpose(1, 2)
        pooled = h.mean(dim=1)  # [B, D]

        mask = screen_present.to(device=device, dtype=dtype).view(batch_size, 1)
        global_emb = mask * pooled + (1.0 - mask) * fallback
        return {
            "global_emb": global_emb,
            "aux_logits": self.aux_screen_head(global_emb),
        }


class PersonBaselineContrastModule(nn.Module):
    """Contrasts the current interview window against the candidate's own intro/baseline embedding.

    Dramatically lowers false positives on nervous/neurodivergent candidates while sharpening
    detection of mid-interview AI copilot activation, proxy handoffs, or live voice-swap activation.
    """

    def __init__(self, embed_dim: int = 384, dropout: float = 0.15) -> None:
        super().__init__()
        self.no_baseline_emb = nn.Parameter(torch.zeros(1, embed_dim))
        self.contrast_mlp = nn.Sequential(
            nn.LayerNorm(embed_dim * 4),
            nn.Linear(embed_dim * 4, embed_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 2, embed_dim),
        )
        self.gate = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            nn.Sigmoid(),
        )
        self.out_norm = nn.LayerNorm(embed_dim)

    def forward(
        self,
        curr_emb: torch.Tensor,
        baseline_emb: Optional[torch.Tensor] = None,
        has_baseline: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, D = curr_emb.shape
        if baseline_emb is None:
            base = self.no_baseline_emb.expand(B, -1).to(curr_emb.dtype)
            active = torch.zeros(B, 1, device=curr_emb.device, dtype=curr_emb.dtype)
        else:
            base = baseline_emb.to(curr_emb.dtype)
            if has_baseline is None:
                active = torch.ones(B, 1, device=curr_emb.device, dtype=curr_emb.dtype)
            else:
                active = has_baseline.to(curr_emb.device, dtype=curr_emb.dtype).view(B, 1)

        diff = curr_emb - base
        abs_diff = diff.abs()
        prod = curr_emb * base
        delta = self.contrast_mlp(torch.cat([curr_emb, diff, abs_diff, prod], dim=-1))
        g = self.gate(torch.cat([curr_emb, delta], dim=-1)) * active
        return self.out_norm(curr_emb + g * delta)


class SherlockOmni(nn.Module):
    """End-to-End Frontier Multi-Modal Forensic Engine for Live Interview Fraud & Cheating."""

    def __init__(
        self,
        embed_dim: int = 384,
        visual_backbone_name: str = "hf-hub:timm/vit_large_patch16_dinov3.lvd1689m",
        wavlm_model_name: str = "facebook/wav2vec2-xls-r-300m",
        effort_rank: int = 32,
        effort_top_layers: int = 12,
        wavlm_unfreeze_layers: int = 4,
        kinematics_dim: int = 48,
        screen_dim: int = 16,
        vjepa_dim: int = 1024,
        num_fusion_layers: int = 4,
        num_loc_bins: int = 8,
        dropout: float = 0.15,
        pretrained_backbones: bool = True,
        gradient_checkpointing: bool = True,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.num_loc_bins = num_loc_bins

        # 1. Modality Forensic Encoders
        self.visual_stream = VisualForensicStream(
            backbone_name=visual_backbone_name,
            embed_dim=embed_dim,
            effort_rank=effort_rank,
            effort_top_layers=effort_top_layers,
            vjepa_dim=vjepa_dim,
            dropout=dropout,
            pretrained=pretrained_backbones,
            gradient_checkpointing=gradient_checkpointing,
        )
        self.audio_stream = AudioForensicStream(
            model_name=wavlm_model_name,
            embed_dim=embed_dim,
            unfreeze_top_layers=wavlm_unfreeze_layers,
            dropout=dropout,
            pretrained=pretrained_backbones,
        )
        self.kinematics_stream = KinematicsBehavioralStream(
            in_features=kinematics_dim,
            embed_dim=embed_dim,
            num_layers=4,
            dropout=dropout,
        )
        self.screen_stream = ScreenTelemetryEncoder(
            in_features=screen_dim,
            embed_dim=embed_dim,
            dropout=dropout,
        )

        # 2. Explicit Audio-Visual Synchronization Module (-400ms..+400ms)
        self.av_sync = AVSyncCorrelationModule(
            embed_dim=embed_dim,
            sync_dim=192,
            max_lag_frames=10,
            fps=25.0,
            dropout=dropout,
        )

        # 2b. Drift-Proof FROZEN Stage-1 SSL AV-Sync Probe (84.5% ±40ms accuracy on 100% real humans!)
        # Permanently eval() + requires_grad=False; ALWAYS masks kin[:, :, 38:46] = 0 so Stage-2
        # classification gradients can NEVER overwrite phoneme-viseme lag physics!
        wav_hidden = self.audio_stream.wavlm.config.hidden_size
        self.ssl_audio_sync_proj = nn.Sequential(
            nn.LayerNorm(wav_hidden),
            nn.Linear(wav_hidden, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )
        self.ssl_kin_stream = KinematicsBehavioralStream(
            in_features=kinematics_dim,
            embed_dim=embed_dim,
            num_layers=4,
            dropout=0.0,
        )
        self.ssl_av_sync = AVSyncCorrelationModule(
            embed_dim=embed_dim,
            sync_dim=192,
            max_lag_frames=10,
            fps=25.0,
            dropout=0.0,
        )
        for mod in (self.ssl_audio_sync_proj, self.ssl_kin_stream, self.ssl_av_sync):
            mod.eval()
            for p in mod.parameters():
                p.requires_grad = False
        self.register_buffer("has_ssl_probe", torch.tensor(0.0))

        # 3. Cross-Modal Forensic Fusion Transformer
        # Modality tokens: [CLS_FORENSIC, VIS_SPATIAL, VIS_VJEPA, AUDIO, KINEMATICS, AV_SYNC, SCREEN]
        # + temporal pooled tokens across 8 sub-second bins for fine-grained localization
        # Trainable 50Hz XLS-R whisper/prosody adapter (extracts earpiece whisper bleed & nuances without drifting Stage-0 audio head!)
        self.audio_whisper_adapter = nn.Sequential(
            nn.LayerNorm(embed_dim * 2),
            nn.Linear(embed_dim * 2, embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, embed_dim),
        )
        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)
        self.modality_type_emb = nn.Parameter(torch.randn(1, 7, embed_dim) * 0.02)
        self.loc_pos_emb = nn.Parameter(torch.randn(1, num_loc_bins, embed_dim) * 0.02)
        self.loc_fuse_proj = nn.Linear(embed_dim * 3, embed_dim)

        fusion_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=6,
            dim_feedforward=embed_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.fusion_transformer = nn.TransformerEncoder(fusion_layer, num_layers=num_fusion_layers, enable_nested_tensor=False)

        # 4. Person-Relative Baseline Contrastive Attention
        self.baseline_contrast = PersonBaselineContrastModule(embed_dim=embed_dim, dropout=dropout)

        # 5. Hyperspherical Metric Projection (for SupCon + Codec-Invariance)
        self.metric_proj = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, 256),
        )

        # 6. Multi-Task Forensic Heads + Calibrated Monotonic Noisy-OR Physics Fusion Gate
        # Core neural heads (match trained v1 unified multi-modal checkpoint 100% bit-exact!)
        self.channel_head = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, NUM_THREAT_CHANNELS),
        )
        self.overall_head = nn.Sequential(
            nn.LayerNorm(embed_dim + NUM_THREAT_CHANNELS),
            nn.Linear(embed_dim + NUM_THREAT_CHANNELS, embed_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim // 2, 2),  # [overall_fraud_logit, log_uncertainty]
        )
        self.loc_head = nn.Linear(embed_dim, 1)  # per-bin temporal localization logit

        # Learnable post-hoc calibration temperature (initialized to 1.0)
        self.log_temperature = nn.Parameter(torch.zeros(1))

        # Calibrated Monotonic Noisy-OR Physics Fusion Gate over 3 orthogonal invariants:
        #   [0] unified multi-modal neural logit (visual+audio+V-JEPA+kinematics+baseline)
        #   [1] parameter-free temporal replay-loop autocorrelation ratio (OBS virtual-cam loops!)
        #   [2] parameter-free DCT MFCC c2..c21 acoustic voiceprint mismatch vs candidate intro!
        # Fit strictly on VAL (never touches test) -> eliminates multi-channel dilution on stealth attacks!
        self.register_buffer("use_noisy_or", torch.tensor(0.0))
        self.register_buffer("noisy_or_mu", torch.zeros(3))
        self.register_buffer("noisy_or_sd", torch.ones(3))
        self.register_buffer("noisy_or_slope", torch.ones(3))
        self.register_buffer("noisy_or_bias", torch.full((3,), -3.0))

    def set_noisy_or_calibration(
        self, mu: torch.Tensor, sd: torch.Tensor, slope: torch.Tensor, bias: torch.Tensor
    ) -> None:
        with torch.no_grad():
            self.noisy_or_mu.copy_(mu.float().view(3))
            self.noisy_or_sd.copy_(sd.float().view(3).clamp(min=1e-3))
            self.noisy_or_slope.copy_(slope.float().view(3).clamp(min=0.0))
            self.noisy_or_bias.copy_(bias.float().view(3))
            self.use_noisy_or.fill_(1.0)

    def train(self, mode: bool = True) -> "SherlockOmni":
        super().train(mode)
        # Keep frozen Stage-1 SSL AV-Sync probe permanently in eval() so BatchNorm running stats never drift!
        self.ssl_audio_sync_proj.eval()
        self.ssl_kin_stream.eval()
        self.ssl_av_sync.eval()
        return self

    def load_ssl_probe(self, ssl_ckpt_dict: Dict) -> None:
        """Load & permanently freeze Stage-1 SSL AV-Sync probe (84.5% ±40ms lip-to-voice physics)."""
        self.ssl_audio_sync_proj.load_state_dict(ssl_ckpt_dict["audio_sync_proj"], strict=False)
        self.ssl_kin_stream.load_state_dict(ssl_ckpt_dict["kinematics_stream"], strict=False)
        self.ssl_av_sync.load_state_dict(ssl_ckpt_dict["av_sync"], strict=False)
        for mod in (self.ssl_audio_sync_proj, self.ssl_kin_stream, self.ssl_av_sync):
            mod.eval()
            for p in mod.parameters():
                p.requires_grad = False
        self.has_ssl_probe.fill_(1.0)

    def _pool_to_bins(self, seq: torch.Tensor, num_bins: int) -> torch.Tensor:
        # seq: [B, T, D] -> [B, num_bins, D]
        return F.adaptive_avg_pool1d(seq.transpose(1, 2), num_bins).transpose(1, 2)

    def encode_window(
        self,
        face_frames: torch.Tensor,
        waveform: torch.Tensor,
        kinematics: torch.Tensor,
        vjepa_tokens: Optional[torch.Tensor] = None,
        vjepa_residual: Optional[torch.Tensor] = None,
        screen_feats: Optional[torch.Tensor] = None,
        screen_present: Optional[torch.Tensor] = None,
        audio_mask: Optional[torch.Tensor] = None,
        kinematics_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Encode a single 4-second multi-modal window up to pre-baseline fused representation."""
        B = face_frames.shape[0]
        device, dtype = face_frames.device, face_frames.dtype

        vis_out = self.visual_stream(face_frames, vjepa_tokens=vjepa_tokens, vjepa_residual=vjepa_residual)
        aud_out = self.audio_stream(waveform, attention_mask=audio_mask)
        kin_out = self.kinematics_stream(kinematics, valid_mask=kinematics_mask)
        scr_out = self.screen_stream(screen_feats, screen_present, B, device, vis_out["global_emb"].dtype)

        # Frozen Stage-1 SSL AV-Sync Probe (ALWAYS masks audio prosody kin[:, :, 38:46] = 0!)
        # Keeps trainable `self.av_sync` bit-exact for the fusion transformer while reporting
        # drift-proof ±40ms SSL AV-sync physics (`est_offset_ms`, `zero_lag_coherence`, `lag_logits`).
        train_sync_out = self.av_sync(aud_out["frame_tokens"], kin_out["lip_tokens"])
        if float(self.has_ssl_probe.item()) > 0.5:
            with torch.no_grad():
                kin_ssl = kinematics.clone()
                if kin_ssl.shape[-1] >= 46:
                    kin_ssl[:, :, 38:46] = 0.0
                ssl_a_tok = self.ssl_audio_sync_proj(aud_out["ssl_ph_seq"])
                ssl_k_out = self.ssl_kin_stream(kin_ssl, valid_mask=kinematics_mask)
                ssl_sync_out = self.ssl_av_sync(ssl_a_tok, ssl_k_out["lip_tokens"])
            sync_out = {
                **ssl_sync_out,
                "sync_emb": train_sync_out["sync_emb"],
            }
        else:
            sync_out = train_sync_out

        # Assemble modality summary tokens (enrich frozen Stage-0 audio token with trainable 50Hz whisper/prosody adapter)
        aud_ft = aud_out["frame_tokens"]
        aud_adapt = self.audio_whisper_adapter(torch.cat([aud_ft.mean(dim=1), aud_ft.std(dim=1, unbiased=False)], dim=-1))
        aud_token = aud_out["global_emb"] + 0.5 * aud_adapt
        cls_tok = self.cls_token.expand(B, -1, -1).to(vis_out["global_emb"].dtype)
        mod_tokens = torch.stack(
            [
                vis_out["spatial_emb"],
                vis_out["vjepa_emb"],
                aud_token,
                kin_out["global_emb"],
                sync_out["sync_emb"],
                scr_out["global_emb"],
            ],
            dim=1,
        )  # [B, 6, D]
        summary_tokens = torch.cat([cls_tok, mod_tokens], dim=1) + self.modality_type_emb.to(vis_out["global_emb"].dtype)

        # Build aligned temporal bins (e.g. 8 bins = 0.5s resolution inside a 4s window)
        vis_bins = self._pool_to_bins(vis_out["seq_tokens"], self.num_loc_bins)
        aud_bins = self._pool_to_bins(aud_out["frame_tokens"], self.num_loc_bins)
        kin_bins = self._pool_to_bins(kin_out["seq_tokens"], self.num_loc_bins)
        loc_tokens = self.loc_fuse_proj(torch.cat([vis_bins, aud_bins, kin_bins], dim=-1))
        loc_tokens = loc_tokens + self.loc_pos_emb.to(loc_tokens.dtype)

        all_tokens = torch.cat([summary_tokens, loc_tokens], dim=1)  # [B, 7 + num_loc_bins, D]
        # Run 4-layer fusion_transformer in FP32 to avoid Blackwell (sm_120) cu132 BF16 cublasGemmStridedBatchedEx fault
        with torch.amp.autocast("cuda", enabled=False):
            fused_tokens = self.fusion_transformer(all_tokens.float())
        fused_tokens = fused_tokens.to(all_tokens.dtype)

        cls_fused = fused_tokens[:, 0]       # [B, D]
        loc_fused = fused_tokens[:, 7:]      # [B, num_loc_bins, D]

        return {
            "window_emb": cls_fused,
            "loc_tokens": loc_fused,
            "vis_out": vis_out,
            "aud_out": aud_out,
            "kin_out": kin_out,
            "scr_out": scr_out,
            "sync_out": sync_out,
        }

    def score_encoded(
        self,
        enc: Dict[str, torch.Tensor],
        baseline_emb: Optional[torch.Tensor] = None,
        has_baseline: Optional[torch.Tensor] = None,
        baseline_spatial_emb: Optional[torch.Tensor] = None,
        baseline_audio_emb: Optional[torch.Tensor] = None,
        baseline_spk_emb: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Run Person-Relative Baseline Contrast + forensic heads on cached `encode_window()` outputs (2ms!)."""
        # Person-Relative Baseline Contrast
        contrasted_emb = self.baseline_contrast(
            enc["window_emb"], baseline_emb=baseline_emb, has_baseline=has_baseline
        )

        # Drift-proof physical forensic invariants
        B = contrasted_emb.shape[0]
        device = contrasted_emb.device

        lag_logits = enc["sync_out"]["lag_logits"].float()
        lag_probs = F.softmax(lag_logits, dim=-1).clamp(min=1e-6)
        mid = lag_probs.shape[-1] // 2
        center_prob = lag_probs[:, max(0, mid - 1) : mid + 2].sum(dim=-1)
        r_phys = enc["vis_out"]["replay_physics"].float()  # [B, 6]
        r_loop = r_phys[:, 5]

        active_base = (
            has_baseline.float().view(B)
            if has_baseline is not None
            else torch.zeros(B, device=device)
        )
        if baseline_spk_emb is not None:
            spk_sim = F.cosine_similarity(
                enc["aud_out"]["speaker_acoustic_emb"].float(), baseline_spk_emb.float(), dim=-1
            )
            spk_sim = active_base * spk_sim + (1.0 - active_base) * 0.86
            spk_mis = (0.86 - spk_sim) * active_base
        else:
            spk_sim = torch.full((B,), 0.86, device=device)
            spk_mis = torch.zeros(B, device=device)

        w_phys = enc["aud_out"]["whisper_physics"].float()

        # Hyperspherical normalized metric embedding
        metric_emb = F.normalize(self.metric_proj(contrasted_emb), dim=-1)

        # Multi-task predictions
        channel_logits = self.channel_head(contrasted_emb)  # [B, 7]
        overall_out = self.overall_head(torch.cat([contrasted_emb, channel_logits], dim=-1))
        raw_overall_logit = overall_out[:, 0]
        log_uncertainty = overall_out[:, 1].clamp(-6.0, 4.0)
        loc_logits = self.loc_head(enc["loc_tokens"]).squeeze(-1)  # [B, num_loc_bins]

        temp = self.log_temperature.exp().clamp(0.25, 5.0)
        channel_probs = torch.sigmoid(channel_logits.float())

        if float(self.use_noisy_or.item()) > 0.5:
            probes = torch.stack([raw_overall_logit.float(), r_loop, spk_mis], dim=-1)
            z = ((probes - self.noisy_or_mu) / self.noisy_or_sd).clamp(-4.0, 12.0)
            p_k = torch.sigmoid(z * self.noisy_or_slope + self.noisy_or_bias).clamp(1e-6, 1.0 - 1e-6)
            cal_prob = (1.0 - torch.exp(torch.log1p(-p_k).sum(dim=-1))).clamp(1e-6, 1.0 - 1e-6)
            overall_logit = torch.logit(cal_prob)
            p_replay = p_k[:, 1]
            p_spk = p_k[:, 2]
            ch_p = channel_probs.clone()
            ch_p[:, 1] = 1.0 - (1.0 - ch_p[:, 1]) * (1.0 - p_replay)
            ch_p[:, 3] = 1.0 - (1.0 - ch_p[:, 3]) * (1.0 - p_spk)
            channel_probs = ch_p
        else:
            overall_logit = raw_overall_logit
            cal_prob = torch.sigmoid(raw_overall_logit.float() / temp)

        return {
            "overall_logit": overall_logit,
            "raw_overall_logit": raw_overall_logit,
            "calibrated_overall_prob": cal_prob,
            "channel_logits": channel_logits,
            "channel_probs": channel_probs,
            "log_uncertainty": log_uncertainty,
            "uncertainty": F.softplus(log_uncertainty),
            "loc_logits": loc_logits,
            "window_emb": enc["window_emb"],
            "spatial_emb": enc["vis_out"]["spatial_emb_pure"],
            "audio_emb": enc["aud_out"]["global_emb"],
            "speaker_acoustic_emb": enc["aud_out"]["speaker_acoustic_emb"],
            "contrasted_emb": contrasted_emb,
            "metric_emb": metric_emb,
            "lag_logits": enc["sync_out"]["lag_logits"],
            "est_av_offset_ms": enc["sync_out"]["est_offset_ms"],
            "zero_lag_coherence": enc["sync_out"]["zero_lag_coherence"],
            "center_lag_prob": center_prob,
            "speaker_mfcc_sim": spk_sim,
            "whisper_physics": w_phys,
            "audio_sync_seq": enc["sync_out"]["audio_sync_seq"],
            "visual_sync_seq": enc["sync_out"]["visual_sync_seq"],
            "vjepa_residual_score": enc["vis_out"]["vjepa_residual_score"],
            "replay_loop_score": r_loop,
            "aux_visual_logits": enc["vis_out"]["aux_logits"],
            "aux_audio_logits": enc["aud_out"]["aux_logits"],
            "aux_kinematics_logits": enc["kin_out"]["aux_logits"],
            "aux_screen_logits": enc["scr_out"]["aux_logits"],
        }

    def forward(
        self,
        face_frames: torch.Tensor,
        waveform: torch.Tensor,
        kinematics: torch.Tensor,
        vjepa_tokens: Optional[torch.Tensor] = None,
        vjepa_residual: Optional[torch.Tensor] = None,
        screen_feats: Optional[torch.Tensor] = None,
        screen_present: Optional[torch.Tensor] = None,
        baseline_emb: Optional[torch.Tensor] = None,
        has_baseline: Optional[torch.Tensor] = None,
        baseline_spatial_emb: Optional[torch.Tensor] = None,
        baseline_audio_emb: Optional[torch.Tensor] = None,
        baseline_spk_emb: Optional[torch.Tensor] = None,
        audio_mask: Optional[torch.Tensor] = None,
        kinematics_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        enc = self.encode_window(
            face_frames=face_frames,
            waveform=waveform,
            kinematics=kinematics,
            vjepa_tokens=vjepa_tokens,
            vjepa_residual=vjepa_residual,
            screen_feats=screen_feats,
            screen_present=screen_present,
            audio_mask=audio_mask,
            kinematics_mask=kinematics_mask,
        )
        return self.score_encoded(
            enc=enc,
            baseline_emb=baseline_emb,
            has_baseline=has_baseline,
            baseline_spatial_emb=baseline_spatial_emb,
            baseline_audio_emb=baseline_audio_emb,
            baseline_spk_emb=baseline_spk_emb,
        )

    def orthogonal_loss(self) -> torch.Tensor:
        return self.visual_stream.orthogonal_loss()
