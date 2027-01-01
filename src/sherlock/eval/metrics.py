"""Frontier Forensic Evaluation Metrics, Calibration, and Per-Generator Diagnostics."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    roc_auc_score,
    roc_curve,
)

from sherlock.taxonomy import THREAT_CHANNELS


def compute_eer(y_true: np.ndarray, y_score: np.ndarray) -> Tuple[float, float]:
    """Return (EER, EER_threshold)."""
    if len(np.unique(y_true)) < 2:
        return 0.0, 0.5
    fpr, tpr, thresholds = roc_curve(y_true, y_score)
    fnr = 1.0 - tpr
    idx = int(np.nanargmin(np.abs(fpr - fnr)))
    eer = float(0.5 * (fpr[idx] + fnr[idx]))
    thresh = float(thresholds[idx])
    return eer, thresh


def compute_tpr_at_fpr(y_true: np.ndarray, y_score: np.ndarray, target_fpr: float = 0.02) -> Tuple[float, float]:
    """Return (TPR at <= target_fpr, threshold)."""
    if len(np.unique(y_true)) < 2:
        return 0.0, 0.5
    fpr, tpr, thresholds = roc_curve(y_true, y_score)
    valid = np.where(fpr <= target_fpr)[0]
    if len(valid) == 0:
        return 0.0, 1.0
    idx = int(valid[-1])
    return float(tpr[idx]), float(thresholds[idx])


def compute_fpr_at_tpr(y_true: np.ndarray, y_score: np.ndarray, target_tpr: float = 0.95) -> float:
    if len(np.unique(y_true)) < 2:
        return 0.0
    fpr, tpr, _ = roc_curve(y_true, y_score)
    valid = np.where(tpr >= target_tpr)[0]
    if len(valid) == 0:
        return 1.0
    return float(fpr[int(valid[0])])


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 15) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        mask = (y_prob >= bins[i]) & (y_prob < bins[i + 1] if i < n_bins - 1 else y_prob <= bins[i + 1])
        if mask.any():
            acc = float(y_true[mask].mean())
            conf = float(y_prob[mask].mean())
            ece += (mask.sum() / n) * abs(acc - conf)
    return float(ece)


def fit_temperature_scaling(logits: np.ndarray, y_true: np.ndarray) -> float:
    """Find optimal scalar temperature T minimizing NLL on validation set."""
    logits = np.asarray(logits, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=np.float64)

    def nll(log_t: float) -> float:
        t = np.exp(log_t)
        z = np.clip(logits / t, -30.0, 30.0)
        # stable binary cross entropy from logits
        loss = np.maximum(z, 0) - z * y_true + np.log1p(np.exp(-np.abs(z)))
        return float(loss.mean())

    res = minimize_scalar(nll, bounds=(-2.0, 2.0), method="bounded")
    return float(np.exp(res.x))


def evaluate_binary_forensics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: Optional[float] = None,
) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=np.int32)
    y_prob = np.asarray(y_prob, dtype=np.float64)

    if len(np.unique(y_true)) < 2:
        pred = (y_prob >= (threshold if threshold is not None else 0.5)).astype(np.int32)
        return {
            "count": int(len(y_true)),
            "pos_rate": float(y_true.mean()) if len(y_true) else 0.0,
            "accuracy": float(accuracy_score(y_true, pred)) if len(y_true) else 0.0,
            "mean_prob": float(y_prob.mean()) if len(y_true) else 0.0,
        }

    auc = float(roc_auc_score(y_true, y_prob))
    ap = float(average_precision_score(y_true, y_prob))
    eer, eer_t = compute_eer(y_true, y_prob)
    tpr_at_2fpr, t_2fpr = compute_tpr_at_fpr(y_true, y_prob, 0.02)
    tpr_at_1fpr, _ = compute_tpr_at_fpr(y_true, y_prob, 0.01)
    fpr_at_95tpr = compute_fpr_at_tpr(y_true, y_prob, 0.95)

    thr = float(threshold if threshold is not None else eer_t)
    pred = (y_prob >= thr).astype(np.int32)
    acc = float(accuracy_score(y_true, pred))
    f1 = float(f1_score(y_true, pred, zero_division=0))
    neg = y_true == 0
    pos = y_true == 1
    fpr_val = float(pred[neg].mean()) if neg.any() else 0.0
    tpr_val = float(pred[pos].mean()) if pos.any() else 0.0
    ece = compute_ece(y_true, y_prob)

    return {
        "count": int(len(y_true)),
        "roc_auc": round(auc, 5),
        "pr_auc": round(ap, 5),
        "eer": round(eer, 5),
        "accuracy": round(acc, 5),
        "f1": round(f1, 5),
        "tpr": round(tpr_val, 5),
        "fpr": round(fpr_val, 5),
        "tpr_at_2pct_fpr": round(tpr_at_2fpr, 5),
        "tpr_at_1pct_fpr": round(tpr_at_1fpr, 5),
        "fpr_at_95pct_tpr": round(fpr_at_95tpr, 5),
        "ece": round(ece, 5),
        "threshold_used": round(thr, 5),
        "threshold_2pct_fpr": round(t_2fpr, 5),
    }


def evaluate_full_suite(
    y_overall: np.ndarray,
    p_overall: np.ndarray,
    y_channels: np.ndarray,
    p_channels: np.ndarray,
    generators: Optional[List[str]] = None,
    threshold: Optional[float] = None,
) -> Dict[str, object]:
    """Comprehensive overall + per-channel + per-generator evaluation."""
    report: Dict[str, object] = {}
    overall = evaluate_binary_forensics(y_overall, p_overall, threshold=threshold)
    thr = overall.get("threshold_used", 0.5)
    report["overall"] = overall

    per_channel = {}
    for idx, ch_name in enumerate(THREAT_CHANNELS):
        yt = y_channels[:, idx]
        yp = p_channels[:, idx]
        if len(np.unique(yt)) >= 2:
            per_channel[ch_name] = evaluate_binary_forensics(yt, yp)
        else:
            per_channel[ch_name] = {"count": int(len(yt)), "pos_count": int(yt.sum())}
    report["per_channel"] = per_channel

    if generators is not None:
        gen_arr = np.asarray(generators)
        real_mask = y_overall == 0
        per_gen = {}
        for g in sorted(set(generators)):
            g_mask = gen_arr == g
            if g.startswith("real") or g.startswith("benign"):
                pred_fp = (p_overall[g_mask] >= thr).mean()
                per_gen[g] = {
                    "count": int(g_mask.sum()),
                    "fpr": round(float(pred_fp), 5),
                    "mean_score": round(float(p_overall[g_mask].mean()), 5),
                }
            else:
                # Pair this generator's fakes against all real clips to measure generator-specific AUC & TPR
                comb = real_mask | g_mask
                m = evaluate_binary_forensics(y_overall[comb], p_overall[comb], threshold=thr)
                per_gen[g] = {
                    "fake_count": int(g_mask.sum()),
                    "roc_auc_vs_real": m.get("roc_auc", 0.0),
                    "tpr_at_thr": round(float((p_overall[g_mask] >= thr).mean()), 5),
                    "mean_score": round(float(p_overall[g_mask].mean()), 5),
                }
        report["per_generator"] = per_gen

    return report
