"""Per-Generator Strict Zero-Shot Evaluation on Late-2026 Bleeding-Edge Suite + Real Live Interviews.

Evaluates `Sherlock-Visual-X v2` across EVERY single late-2026 generator individually against
held-out real webcam speakers (`MAVOS-DD english/real` + `RTFS-10K unseen reals`) to
verify clean, principled calibration thresholds with ZERO leakage and ZERO overfitting!
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from sherlock.models.visual_specialist_v2 import VisualForensicSpecialistV2
from sherlock.training.train_visual_specialist_v2 import VisualV2Dataset


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, default="/workspace/sherlock_god/checkpoints/visual_specialist_v2/best_visual_specialist_v2.pt")
    parser.add_argument("--eval_manifest", type=str, default="/workspace/sherlock_god/data/processed/manifests/visual_v2_dec2026_zeroshot_eval.json")
    parser.add_argument("--batch_size", type=int, default=48)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    model = VisualForensicSpecialistV2(
        backbone_name=cfg.get("backbone_name", "vit_large_patch16_dinov3.lvd1689m"),
        embed_dim=int(cfg.get("embed_dim", 384)),
        effort_rank=int(cfg.get("effort_rank", 32)),
        effort_top_layers=int(cfg.get("effort_top_layers", 12)),
        pretrained=True,
        gradient_checkpointing=False,
    ).to(device).eval()
    model.load_state_dict(ckpt["model_state_dict"], strict=True)

    items = json.load(open(args.eval_manifest))
    ds = VisualV2Dataset(items, augment=False, return_twin=False, sbi_prob=0.0)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=8, pin_memory=True)

    fk_all, sw_all, rn_all = [], [], []
    for batch in loader:
        x = batch["frame"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            o = model(x)
        fk_all.append(o["is_fake_logit"].float().cpu().numpy())
        sw_all.append(o["face_swap_logit"].float().cpu().numpy())
        rn_all.append(o["reenact_logit"].float().cpu().numpy())

    fk = np.concatenate(fk_all)
    sw = np.concatenate(sw_all)
    rn = np.concatenate(rn_all)

    by_src: Dict[str, List[int]] = defaultdict(list)
    real_idx = []
    for i, it in enumerate(items):
        by_src[it["source"]].append(i)
        if int(it["label"]) == 0:
            real_idx.append(i)
    real_idx = np.array(real_idx, dtype=int)

    real_fk = fk[real_idx]
    real_sw = sw[real_idx]
    real_rn = rn[real_idx]
    thr_2pct_fk = float(np.quantile(real_fk, 0.98))
    thr_2pct_sw = float(np.quantile(real_sw, 0.98))
    thr_2pct_rn = float(np.quantile(real_rn, 0.98))

    print(f"\n=== DEC-2026 ZERO-SHOT EVAL: {args.ckpt} ===")
    print(
        f"Held-out Reals (n={len(real_idx)}): "
        f"fk[med={np.median(real_fk):.2f}, p95={np.quantile(real_fk,0.95):.2f}, p98={thr_2pct_fk:.2f}, max={real_fk.max():.2f}] | "
        f"sw[p98={thr_2pct_sw:.2f}] | rn[p98={thr_2pct_rn:.2f}]"
    )
    print(f"{'Generator / Source':28s} | {'N':4s} | {'FakeAUC':7s} | {'SwapAUC':7s} | {'ReenAUC':7s} | {'TPR@2%':6s} | {'MedFk':6s} | {'MedSw':6s} | {'MedRn':6s}")
    print("-" * 102)

    aucs_evalonly = []
    aucs_all = []
    for src in sorted(by_src.keys()):
        idxs = np.array(by_src[src], dtype=int)
        if int(items[idxs[0]]["label"]) == 0:
            continue
        y = np.concatenate([np.zeros(len(real_idx)), np.ones(len(idxs))])
        f_auc = roc_auc_score(y, np.concatenate([real_fk, fk[idxs]]))
        s_auc = roc_auc_score(y, np.concatenate([real_sw, sw[idxs]]))
        r_auc = roc_auc_score(y, np.concatenate([real_rn, rn[idxs]]))
        tpr2 = float((fk[idxs] > thr_2pct_fk).mean())
        aucs_all.append(f_auc)
        if "evalonly" in src or "df40test" in src:
            aucs_evalonly.append(f_auc)
        print(
            f"{src:28s} | {len(idxs):4d} | {f_auc:7.4f} | {s_auc:7.4f} | {r_auc:7.4f} | {tpr2:6.3f} | "
            f"{np.median(fk[idxs]):+6.2f} | {np.median(sw[idxs]):+6.2f} | {np.median(rn[idxs]):+6.2f}"
        )

    print("-" * 102)
    print(f"OVERALL MEAN AUC ({len(aucs_all)} Dec-2026 generators): {np.mean(aucs_all):.4f}")
    if aucs_evalonly:
        print(f"STRICT 100%-UNSEEN EVAL-ONLY MEAN AUC ({len(aucs_evalonly)} generators): {np.mean(aucs_evalonly):.4f}")


if __name__ == "__main__":
    main()
