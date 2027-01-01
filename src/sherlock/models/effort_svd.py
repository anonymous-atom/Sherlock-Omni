"""Effort: Orthogonal Subspace Decomposition (ICML 2025) for Generalizable Visual Forensics.

Decomposes pretrained linear layers W = U S V^T into:
  - Frozen semantic principal subspace:  W_sem = U[:, :r] @ diag(S[:r]) @ V[:r, :]
  - Trainable orthogonal forensic subspace: W_res = U_res @ diag(S_res) @ V_res

With explicit orthogonality regularization ||U_res^T U_sem||_F^2 + ||V_res V_sem^T||_F^2
and singular-value norm preservation, the backbone retains its full pretrained semantic rank
and learns generator-agnostic forensic traces without overfitting to any single generator.
"""

from __future__ import annotations

import math
from typing import Iterable, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class EffortSVDLinear(nn.Module):
    """Drop-in replacement for nn.Linear using Effort Orthogonal Subspace Decomposition."""

    def __init__(
        self,
        base_linear: nn.Linear,
        residual_rank: int = 32,
        init_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.in_features = base_linear.in_features
        self.out_features = base_linear.out_features

        with torch.no_grad():
            orig_device = base_linear.weight.device
            svd_device = torch.device("cuda") if (orig_device.type == "cpu" and torch.cuda.is_available()) else orig_device
            weight = base_linear.weight.detach().to(device=svd_device, dtype=torch.float32)
            U, S, Vh = torch.linalg.svd(weight, full_matrices=False)
            full_rank = S.shape[0]
            res_rank = max(1, min(residual_rank, full_rank - 1))
            sem_rank = full_rank - res_rank

            # Frozen principal semantic subspace
            U_sem = U[:, :sem_rank].contiguous()
            S_sem = S[:sem_rank].contiguous()
            Vh_sem = Vh[:sem_rank, :].contiguous()
            W_sem = ((U_sem * S_sem.unsqueeze(0)) @ Vh_sem).to(orig_device)
            U_sem = U_sem.to(orig_device)
            Vh_sem = Vh_sem.to(orig_device)

            # Trainable orthogonal forensic residual subspace (initialized from tail singular components)
            U_res = U[:, sem_rank:].contiguous().to(orig_device)
            S_res = (S[sem_rank:] * init_scale).contiguous().to(orig_device)
            Vh_res = Vh[sem_rank:, :].contiguous().to(orig_device)

            orig_norm = torch.linalg.norm(weight, ord="fro").to(orig_device)

        self.sem_rank = sem_rank
        self.res_rank = res_rank

        # Buffers (frozen semantic basis & reference Frobenius norm)
        self.register_buffer("W_sem", W_sem)
        self.register_buffer("U_sem", U_sem)
        self.register_buffer("Vh_sem", Vh_sem)
        self.register_buffer("orig_fro_norm", orig_norm)

        # Trainable orthogonal forensic parameters
        self.U_res = nn.Parameter(U_res)
        self.S_res = nn.Parameter(S_res)
        self.Vh_res = nn.Parameter(Vh_res)

        if base_linear.bias is not None:
            self.bias = nn.Parameter(base_linear.bias.detach().clone())
        else:
            self.register_parameter("bias", None)

    def _effective_weight(self, dtype: torch.dtype) -> torch.Tensor:
        W_res = (self.U_res * self.S_res.unsqueeze(0)) @ self.Vh_res
        W = self.W_sem + W_res
        return W.to(dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        W = self._effective_weight(x.dtype)
        bias = self.bias.to(x.dtype) if self.bias is not None else None
        return F.linear(x, W, bias)

    def orthogonal_loss(self) -> torch.Tensor:
        """Enforce U_res ⟂ U_sem, Vh_res ⟂ Vh_sem, internal orthonormality, and norm stability."""
        # Cross-subspace orthogonality with frozen semantic subspace
        u_cross = self.U_res.T @ self.U_sem  # [res_rank, sem_rank]
        v_cross = self.Vh_res @ self.Vh_sem.T  # [res_rank, sem_rank]

        # Internal orthonormality of residual basis
        eye = torch.eye(self.res_rank, device=self.U_res.device, dtype=self.U_res.dtype)
        u_self = self.U_res.T @ self.U_res - eye
        v_self = self.Vh_res @ self.Vh_res.T - eye

        orth_pen = (
            (u_cross.pow(2).mean() + v_cross.pow(2).mean())
            + 0.25 * (u_self.pow(2).mean() + v_self.pow(2).mean())
        )

        # Preserve overall matrix Frobenius norm (prevents distribution drift)
        W_full = self.W_sem + (self.U_res * self.S_res.unsqueeze(0)) @ self.Vh_res
        curr_norm = torch.linalg.norm(W_full, ord="fro")
        norm_pen = ((curr_norm - self.orig_fro_norm) / (self.orig_fro_norm + 1e-6)).pow(2)

        return orth_pen + 0.1 * norm_pen


def inject_effort_svd(
    module: nn.Module,
    target_suffixes: Tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "out_proj"),
    residual_rank: int = 32,
    layer_indices: Optional[Iterable[int]] = None,
    tune_layernorm: bool = True,
) -> List[EffortSVDLinear]:
    """Freeze base backbone, replace target attention projections with EffortSVDLinear,
    and optionally unfreeze LayerNorms (GenD / LNCLIP-DF synergy)."""
    for param in module.parameters():
        param.requires_grad = False

    allowed_layers = set(layer_indices) if layer_indices is not None else None
    replaced: List[EffortSVDLinear] = []

    for full_name, child in list(module.named_modules()):
        # Optional layer index filter (e.g. adapt top 12 layers of ViT-L/14)
        if allowed_layers is not None:
            parts = full_name.split(".")
            layer_idx = None
            for idx, part in enumerate(parts):
                if part in ("layers", "blocks", "layer") and idx + 1 < len(parts) and parts[idx + 1].isdigit():
                    layer_idx = int(parts[idx + 1])
                    break
            if layer_idx is not None and layer_idx not in allowed_layers:
                continue

        if tune_layernorm and isinstance(child, nn.LayerNorm):
            for p in child.parameters():
                p.requires_grad = True

        if isinstance(child, nn.Linear) and any(full_name.endswith(sfx) for sfx in target_suffixes):
            parent_name, attr_name = full_name.rsplit(".", 1) if "." in full_name else ("", full_name)
            parent = module.get_submodule(parent_name) if parent_name else module
            svd_layer = EffortSVDLinear(child, residual_rank=residual_rank)
            setattr(parent, attr_name, svd_layer)
            replaced.append(svd_layer)

    return replaced


def compute_effort_orthogonal_loss(module: nn.Module) -> torch.Tensor:
    """Aggregate Effort orthogonality regularization across all EffortSVDLinear modules."""
    losses = [m.orthogonal_loss() for m in module.modules() if isinstance(m, EffortSVDLinear)]
    if not losses:
        device = next(module.parameters()).device
        return torch.tensor(0.0, device=device)
    return torch.stack(losses).mean()
