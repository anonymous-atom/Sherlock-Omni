"""Stage-1 Self-Supervised Intrinsic Reality Pretraining (On 100% Authentic Humans).

Teaches `KinematicsBehavioralStream` + `AVSyncCorrelationModule` exact human phoneme-viseme
synchronization physics (-400ms..+400ms in 40ms steps) on 100% REAL TalkVid interview clips,
using Stage-0 AudioForensicStream's 50Hz phonetic tokens.

Why this is huge:
  - Zero fake labels needed -> zero generator overfitting!
  - Produces razor-sharp sub-40ms AV offset estimation that immediately exposes human proxy
    speakers, lip-mouthing cheaters, live Voice Conversion pipeline lag, and lip-sync avatars!
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from sherlock.data.webrtc_channel import augment_audio_webrtc_np
from sherlock.models.audio_stream import AudioForensicStream
from sherlock.models.av_sync import AVSyncCorrelationModule
from sherlock.models.kinematics_stream import KinematicsBehavioralStream
from sherlock.models.losses import Stage1SSLCoherenceLoss


class RealAVSyncDataset(Dataset):
    """Loads pre-extracted 4s authentic human clips (waveform + 25Hz kinematics) and creates
    synthetic self-supervised time-shift targets in [-max_lag, +max_lag] frames."""

    def __init__(self, npz_paths: List[str], max_lag: int = 10, augment: bool = True) -> None:
        self.paths = npz_paths
        self.max_lag = max_lag
        self.augment = augment

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        d = np.load(self.paths[idx])
        wav = d["waveform"].astype(np.float32)       # [64000]
        kin = d["kinematics"].astype(np.float32)     # [100, 48]
        valid = d["valid_mask"].astype(np.bool_)     # [100]

        rng = np.random.default_rng()
        if self.augment and rng.random() < 0.5:
            wav = augment_audio_webrtc_np(wav, sr=16000, rng=rng, severity=float(rng.uniform(0.3, 0.9)))

        # Self-supervised lag target: 50% exact synced (lag=0), 50% shifted in [-max_lag, +max_lag]
        if rng.random() < 0.50:
            lag = 0
        else:
            choices = [l for l in range(-self.max_lag, self.max_lag + 1) if l != 0]
            lag = int(rng.choice(choices))

        # Apply lag to lip/face kinematics relative to audio:
        # lag > 0 means visual occurs `lag` frames later -> v[t + lag] matches a[t]
        if lag != 0:
            kin_shifted = np.zeros_like(kin)
            valid_shifted = np.zeros_like(valid)
            if lag > 0:
                kin_shifted[lag:] = kin[:-lag]
                kin_shifted[:lag] = kin[0:1]
                valid_shifted[lag:] = valid[:-lag]
            else:
                k = -lag
                kin_shifted[:-k] = kin[k:]
                kin_shifted[-k:] = kin[-1:]
                valid_shifted[:-k] = valid[k:]
            kin = kin_shifted
            valid = valid_shifted

        # Zero out acoustic prosody slots [38:46] inside kinematics during SSL sync pretraining
        # so the model CANNOT cheat by matching audio RMS inside kinematics — it MUST use pure lip/jaw motion!
        kin_ssl = kin.copy()
        kin_ssl[:, 38:46] = 0.0

        return {
            "waveform": torch.from_numpy(np.clip(wav, -1.0, 1.0).astype(np.float32)),
            "kinematics": torch.from_numpy(kin_ssl),
            "valid_mask": torch.from_numpy(valid),
            "target_lag_idx": torch.tensor(lag + self.max_lag, dtype=torch.long),
        }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache_manifest", type=str, required=True)
    parser.add_argument("--audio_ckpt", type=str, required=True)
    parser.add_argument("--out_dir", type=str, default="/workspace/sherlock_god/checkpoints/stage1_ssl")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch_size", type=int, default=48)
    parser.add_argument("--lr", type=float, default=4e-4)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda")

    records = json.load(open(args.cache_manifest))
    real_train = [r["npz_path"] for r in records if r["split"] == "train" and r["overall_label"] == 0]
    real_val = [r["npz_path"] for r in records if r["split"] == "val" and r["overall_label"] == 0]
    print(f"[Stage1-SSL] Authentic clips: train={len(real_train)}, val={len(real_val)}")

    train_loader = DataLoader(RealAVSyncDataset(real_train, augment=True), batch_size=args.batch_size, shuffle=True, num_workers=6, pin_memory=True, drop_last=True)
    val_loader = DataLoader(RealAVSyncDataset(real_val, augment=False), batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)

    # Load frozen Stage-0 AudioForensicStream for rich 50Hz phonetic tokens
    audio_stream = AudioForensicStream(embed_dim=384, unfreeze_top_layers=0, pretrained=True).to(device)
    ckpt = torch.load(args.audio_ckpt, map_location="cpu", weights_only=False)
    audio_stream.load_state_dict(ckpt["audio_stream"], strict=False)
    for p in audio_stream.parameters():
        p.requires_grad = False
    # Allow sync_proj inside audio_stream to adapt cleanly
    for p in audio_stream.sync_proj.parameters():
        p.requires_grad = True

    kin_stream = KinematicsBehavioralStream(in_features=48, embed_dim=384, num_layers=4).to(device)
    av_sync = AVSyncCorrelationModule(embed_dim=384, sync_dim=192, max_lag_frames=10, fps=25.0).to(device)

    params = list(audio_stream.sync_proj.parameters()) + list(kin_stream.parameters()) + list(av_sync.parameters())
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs * len(train_loader))
    loss_fn = Stage1SSLCoherenceLoss(temperature=0.07)

    best_acc = -1.0
    for epoch in range(1, args.epochs + 1):
        audio_stream.eval()
        audio_stream.sync_proj.train()
        kin_stream.train()
        av_sync.train()
        run_loss = 0.0
        for batch in tqdm(train_loader, desc=f"SSL Epoch {epoch}/{args.epochs}", leave=False):
            wav = batch["waveform"].to(device, non_blocking=True)
            kin = batch["kinematics"].to(device, non_blocking=True)
            vmask = batch["valid_mask"].to(device, non_blocking=True)
            t_lag = batch["target_lag_idx"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                a_out = audio_stream(wav)
                k_out = kin_stream(kin, valid_mask=vmask)
                s_out = av_sync(a_out["frame_tokens"], k_out["lip_tokens"])
                losses = loss_fn(s_out["audio_sync_seq"], s_out["visual_sync_seq"], s_out["lag_logits"], t_lag)
            losses["total"].backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            scheduler.step()
            run_loss += float(losses["total"].detach())

        # Validation: exact lag accuracy & +/- 1 frame (40ms) tolerance accuracy
        kin_stream.eval()
        av_sync.eval()
        audio_stream.sync_proj.eval()
        correct_exact, correct_tol1, total_n = 0, 0, 0
        with torch.inference_mode():
            for batch in val_loader:
                wav = batch["waveform"].to(device)
                kin = batch["kinematics"].to(device)
                vmask = batch["valid_mask"].to(device)
                t_lag = batch["target_lag_idx"].to(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    a_out = audio_stream(wav)
                    k_out = kin_stream(kin, valid_mask=vmask)
                    s_out = av_sync(a_out["frame_tokens"], k_out["lip_tokens"])
                pred = s_out["lag_logits"].argmax(dim=-1)
                correct_exact += int((pred == t_lag).sum())
                correct_tol1 += int(((pred - t_lag).abs() <= 1).sum())
                total_n += int(t_lag.numel())

        acc_exact = correct_exact / max(total_n, 1)
        acc_tol1 = correct_tol1 / max(total_n, 1)
        print(f"[SSL Epoch {epoch:02d}] loss={run_loss/max(len(train_loader),1):.4f} | val_exact_lag_acc={acc_exact:.4f} | val_±40ms_acc={acc_tol1:.4f}")
        if acc_tol1 > best_acc:
            best_acc = acc_tol1
            torch.save(
                {
                    "audio_sync_proj": audio_stream.sync_proj.state_dict(),
                    "kinematics_stream": kin_stream.state_dict(),
                    "av_sync": av_sync.state_dict(),
                    "val_exact_acc": acc_exact,
                    "val_tol1_acc": acc_tol1,
                },
                Path(args.out_dir) / "best_stage1_ssl.pt",
            )
            print(f"  >>> Saved best Stage-1 SSL AV-Sync checkpoint! ±40ms_acc={best_acc:.4f}")


if __name__ == "__main__":
    main()
