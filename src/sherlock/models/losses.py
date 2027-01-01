"""Frontier Multi-Stage Loss Functions for Sherlock-Omni.

Stage 1 (Self-Supervised Intrinsic Reality Pretraining on 100% Real Humans):
  - AV Temporal InfoNCE Contrastive Loss + Lag Classification (learns exact phoneme-viseme physics)

Stage 2 (Multi-Task Forensic + Metric + Codec-Invariance + Effort Orthogonal Training):
  - Asymmetric Focal BCE across 7 threat channels + unified fraud head
  - Hyperspherical Supervised Contrastive Loss (SupCon on L2-normalized forensic manifold)
  - WebRTC Codec-Invariance Consistency Loss (clean clip <-> brutal H.264/Opus/blur twin)
  - Effort Orthogonal Subspace Regularization Loss (prevents visual feature collapse)
  - Per-Stream Auxiliary Supervision + Temporal Localization Loss
"""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class Stage1SSLCoherenceLoss(nn.Module):
    """Self-supervised Audio-Visual intrinsic coherence & temporal alignment loss."""

    def __init__(self, temperature: float = 0.07) -> None:
        super().__init__()
        self.temperature = temperature

    def forward(
        self,
        audio_sync_seq: torch.Tensor,
        visual_sync_seq: torch.Tensor,
        lag_logits: torch.Tensor,
        target_lag_idx: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            audio_sync_seq:  [B, T, S] L2-normalized audio sync sequence
            visual_sync_seq: [B, T, S] L2-normalized lip sync sequence
            lag_logits:      [B, 2K+1] predicted lag distribution
            target_lag_idx:  [B] ground-truth lag class index (center K for real synced clip,
                             shifted index for synthetically shifted real clip)
        """
        # 1. Lag classification loss (teaches sharp peak at true AV lag)
        lag_ce = F.cross_entropy(lag_logits, target_lag_idx)

        # 2. Cross-sample InfoNCE on synchronized pairs (where target_lag_idx == center)
        center = lag_logits.shape[-1] // 2
        sync_mask = target_lag_idx == center
        if sync_mask.sum() >= 2:
            a_pool = F.normalize(audio_sync_seq[sync_mask].mean(dim=1), dim=-1)  # [N, S]
            v_pool = F.normalize(visual_sync_seq[sync_mask].mean(dim=1), dim=-1)  # [N, S]
            sim = (a_pool @ v_pool.T) / self.temperature
            labels = torch.arange(a_pool.shape[0], device=sim.device)
            nce = 0.5 * (F.cross_entropy(sim, labels) + F.cross_entropy(sim.T, labels))
        else:
            nce = torch.tensor(0.0, device=lag_logits.device)

        total = lag_ce + 0.5 * nce
        return {"total": total, "lag_ce": lag_ce, "nce": nce}


class AsymmetricFocalBCELoss(nn.Module):
    """Focal binary cross-entropy with optional positive weight and label smoothing."""

    def __init__(self, gamma: float = 2.0, pos_weight: float = 1.2, label_smoothing: float = 0.02) -> None:
        super().__init__()
        self.gamma = gamma
        self.pos_weight = pos_weight
        self.label_smoothing = label_smoothing

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        targets_smooth = targets * (1.0 - self.label_smoothing) + 0.5 * self.label_smoothing
        probs = torch.sigmoid(logits)
        pt = probs * targets_smooth + (1.0 - probs) * (1.0 - targets_smooth)
        focal = (1.0 - pt).clamp(min=1e-4).pow(self.gamma)

        bce = F.binary_cross_entropy_with_logits(logits, targets_smooth, reduction="none")
        weights = torch.where(targets > 0.5, self.pos_weight, 1.0)
        loss = focal * weights * bce

        if mask is not None:
            loss = loss * mask
            return loss.sum() / mask.sum().clamp(min=1.0)
        return loss.mean()


class HypersphericalSupConLoss(nn.Module):
    """Supervised Contrastive Loss on L2-normalized forensic manifold (GenD / SupCon)."""

    def __init__(self, temperature: float = 0.1) -> None:
        super().__init__()
        self.temperature = temperature

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """
        Args:
            embeddings: [B, D] L2-normalized
            labels: [B] integer class/attack-group labels (0=real, 1..7=attack family)
        """
        B = embeddings.shape[0]
        if B < 2:
            return torch.tensor(0.0, device=embeddings.device)

        sim = (embeddings @ embeddings.T) / self.temperature
        sim = sim - sim.max(dim=1, keepdim=True).values.detach()

        eye = torch.eye(B, device=embeddings.device, dtype=torch.bool)
        pos_mask = (labels.unsqueeze(0) == labels.unsqueeze(1)) & (~eye)
        valid_anchors = pos_mask.sum(dim=1) > 0
        if not valid_anchors.any():
            return torch.tensor(0.0, device=embeddings.device)

        exp_sim = torch.exp(sim) * (~eye).float()
        log_prob = sim - torch.log(exp_sim.sum(dim=1, keepdim=True).clamp(min=1e-8))
        mean_log_pos = (pos_mask.float() * log_prob).sum(dim=1) / pos_mask.sum(dim=1).clamp(min=1.0)
        return -mean_log_pos[valid_anchors].mean()


class SherlockForensicLoss(nn.Module):
    """Unified Stage-2 multi-task forensic training objective."""

    def __init__(
        self,
        lambda_channel: float = 1.0,
        lambda_overall: float = 1.5,
        lambda_aux: float = 0.4,
        lambda_supcon: float = 0.25,
        lambda_codec: float = 0.35,
        lambda_orth: float = 0.5,
        lambda_loc: float = 0.3,
        lambda_unc: float = 0.1,
    ) -> None:
        super().__init__()
        self.lambda_channel = lambda_channel
        self.lambda_overall = lambda_overall
        self.lambda_aux = lambda_aux
        self.lambda_supcon = lambda_supcon
        self.lambda_codec = lambda_codec
        self.lambda_orth = lambda_orth
        self.lambda_loc = lambda_loc
        self.lambda_unc = lambda_unc

        self.focal_channel = AsymmetricFocalBCELoss(gamma=2.0, pos_weight=1.5, label_smoothing=0.02)
        self.focal_overall = AsymmetricFocalBCELoss(gamma=2.0, pos_weight=1.0, label_smoothing=0.02)
        self.supcon = HypersphericalSupConLoss(temperature=0.1)

    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor],
        orth_loss: torch.Tensor,
        twin_outputs: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        targets keys:
          - overall_label: [B] float in {0, 1}
          - channel_labels: [B, 7] float in {0, 1}
          - channel_mask: optional [B, 7] float (e.g. mask screen channel when screen absent)
          - group_label: [B] long (0=real, 1..7=primary attack class for SupCon)
          - loc_labels: optional [B, num_loc_bins] float in {0, 1}
        """
        y_overall = targets["overall_label"].float()
        y_channels = targets["channel_labels"].float()
        ch_mask = targets.get("channel_mask", None)

        l_overall = self.focal_overall(outputs["overall_logit"], y_overall)
        l_channel = self.focal_channel(outputs["channel_logits"], y_channels, mask=ch_mask)

        # Per-stream auxiliary losses (ensures each specialist backbone stays razor-sharp!)
        l_aux_vis = self.focal_channel(outputs["aux_visual_logits"], y_channels[:, [0, 1]])
        l_aux_aud = self.focal_channel(outputs["aux_audio_logits"], y_channels[:, [2, 5, 4]])
        l_aux_kin = self.focal_channel(outputs["aux_kinematics_logits"], y_channels[:, [4, 3]])
        if ch_mask is not None:
            l_aux_scr = self.focal_channel(
                outputs["aux_screen_logits"].squeeze(-1), y_channels[:, 6], mask=ch_mask[:, 6]
            )
        else:
            l_aux_scr = self.focal_channel(outputs["aux_screen_logits"].squeeze(-1), y_channels[:, 6])
        l_aux = 0.35 * l_aux_vis + 0.35 * l_aux_aud + 0.25 * l_aux_kin + 0.05 * l_aux_scr

        # Hyperspherical SupCon across batch
        l_supcon = self.supcon(outputs["metric_emb"], targets["group_label"].long())

        # Uncertainty calibration loss (encourages higher uncertainty on hard/misclassified cases)
        err = (torch.sigmoid(outputs["overall_logit"]).detach() - y_overall).abs()
        unc = outputs["uncertainty"]
        l_unc = F.smooth_l1_loss(unc, err)

        # Temporal localization loss (per 0.5s bin inside 4s window)
        if "loc_labels" in targets and targets["loc_labels"] is not None:
            l_loc = self.focal_overall(outputs["loc_logits"], targets["loc_labels"].float())
        else:
            loc_y = y_overall.unsqueeze(-1).expand_as(outputs["loc_logits"])
            l_loc = self.focal_overall(outputs["loc_logits"], loc_y)

        # WebRTC Codec-Invariance consistency loss (clean view <-> compressed/degraded twin)
        if twin_outputs is not None:
            cos_inv = (1.0 - F.cosine_similarity(outputs["metric_emb"], twin_outputs["metric_emb"], dim=-1)).mean()
            p1 = torch.sigmoid(outputs["overall_logit"]).clamp(1e-5, 1.0 - 1e-5)
            p2 = torch.sigmoid(twin_outputs["overall_logit"]).clamp(1e-5, 1.0 - 1e-5)
            kl_inv = 0.5 * (
                p1 * torch.log(p1 / p2) + (1 - p1) * torch.log((1 - p1) / (1 - p2))
                + p2 * torch.log(p2 / p1) + (1 - p2) * torch.log((1 - p2) / (1 - p1))
            ).mean()
            l_codec = cos_inv + kl_inv
        else:
            l_codec = torch.tensor(0.0, device=y_overall.device)

        total = (
            self.lambda_overall * l_overall
            + self.lambda_channel * l_channel
            + self.lambda_aux * l_aux
            + self.lambda_supcon * l_supcon
            + self.lambda_codec * l_codec
            + self.lambda_orth * orth_loss
            + self.lambda_loc * l_loc
            + self.lambda_unc * l_unc
        )
        return {
            "total": total,
            "overall": l_overall.detach(),
            "channel": l_channel.detach(),
            "aux": l_aux.detach(),
            "supcon": l_supcon.detach(),
            "codec": l_codec.detach(),
            "orth": orth_loss.detach(),
            "loc": l_loc.detach(),
            "unc": l_unc.detach(),
        }
