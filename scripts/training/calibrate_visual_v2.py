#!/usr/bin/env python3
"""Principled Zero-Leakage Threshold Calibration for Sherlock-Visual-X v2.

Calibrates `cal_thresholds` (fake_thr, swap_thr, reen_thr) strictly on:
  1. Held-out real crops from `visual_v2_dec2026_zeroshot_eval.json` (MAVOS-DD EN + RTFS-10K unseen reals)
  2. Optional real authentic human webcam interviews passed via `--real_videos`
     using the EXACT 1.45x SCRFD 384x384 cropper & 8-frame 0.5*mean + 0.5*q75 temporal pooling from inference.py!
  3. Reports zero-shot TPR across all 23 Dec-2026 eval generators (including 7 100%-unseen eval-only generators)
     at the chosen operating point.

Strictly excludes all blind holdout test sets (zero leakage).
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from sherlock.models.visual_specialist_v2 import VisualForensicSpecialistV2


IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)


class CropManifestDataset(Dataset):
    def __init__(self, rows: List[dict]):
        self.rows = rows
        self.tf = transforms.Compose([
            transforms.Resize((384, 384), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ])

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        r = self.rows[idx]
        img = Image.open(r["path"]).convert("RGB")
        return self.tf(img), idx


def pool_8frame(vals: np.ndarray, seed: int = 42, n_draws: int = 2000) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = len(vals)
    if n == 0:
        return np.array([], dtype=np.float32)
    idx = rng.integers(0, n, size=(n_draws, 8))
    samples = vals[idx]
    return (0.5 * samples.mean(axis=1) + 0.5 * np.quantile(samples, 0.75, axis=1)).astype(np.float32)


@torch.inference_mode()
def score_manifest(model: VisualForensicSpecialistV2, rows: List[dict], device: torch.device, bs: int = 48):
    ds = CropManifestDataset(rows)
    dl = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=6, pin_memory=True)
    fk_all = np.zeros(len(rows), dtype=np.float32)
    sw_all = np.zeros(len(rows), dtype=np.float32)
    rn_all = np.zeros(len(rows), dtype=np.float32)
    for x, idxs in dl:
        x = x.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out = model(x)
        i_np = idxs.numpy()
        fk_all[i_np] = out["is_fake_logit"].float().cpu().numpy()
        sw_all[i_np] = out["face_swap_logit"].float().cpu().numpy()
        rn_all[i_np] = out["reenact_logit"].float().cpu().numpy()
    return fk_all, sw_all, rn_all


def crop_145x_384(fr_rgb: np.ndarray, bbox: np.ndarray) -> np.ndarray:
    H, W, _ = fr_rgb.shape
    x1, y1, x2, y2 = bbox
    cx, cy = 0.5 * (float(x1) + float(x2)), 0.5 * (float(y1) + float(y2))
    side = max(float(x2 - x1), float(y2 - y1))
    half = 0.725 * side
    bx1, by1 = int(round(cx - half)), int(round(cy - half))
    bx2, by2 = int(round(cx + half)), int(round(cy + half))
    pad_l, pad_t = max(0, -bx1), max(0, -by1)
    pad_r, pad_b = max(0, bx2 - W), max(0, by2 - H)
    cx1, cy1 = max(0, bx1), max(0, by1)
    cx2, cy2 = min(W, bx2), min(H, by2)
    sub = fr_rgb[cy1:cy2, cx1:cx2]
    if pad_l or pad_t or pad_r or pad_b:
        sub = cv2.copyMakeBorder(sub, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_REFLECT_101)
    interp = cv2.INTER_AREA if sub.shape[0] > 384 else cv2.INTER_CUBIC
    return cv2.resize(sub, (384, 384), interpolation=interp)


def get_duration_sec(video_path: str) -> float:
    out = subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", video_path],
        text=True,
    ).strip()
    return float(out)


@torch.inference_mode()
def score_real_interview_fast(
    model: VisualForensicSpecialistV2,
    face_app,
    video_path: str,
    device: torch.device,
) -> Dict[str, np.ndarray]:
    """Decode at 2 Hz via ffmpeg pipe (handles WebM without duration headers!) + SCRFD 1.45x 384x384!"""
    w_info = subprocess.check_output(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "csv=p=0:s=x", video_path],
        text=True,
    ).strip().splitlines()[0]
    W, H = [int(v) for v in w_info.split("x")]

    sample_fps = 2.0  # 8 frames per 4s window = exact 2.0 Hz!
    cmd = [
        "ffmpeg", "-v", "error", "-i", video_path,
        "-vf", f"fps={sample_fps}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ]
    raw = subprocess.check_output(cmd)
    n_fr = len(raw) // (H * W * 3)
    frames_2hz = np.frombuffer(raw[: n_fr * H * W * 3], dtype=np.uint8).reshape(n_fr, H, W, 3)
    dur = float(n_fr) / sample_fps

    # Match inference.py 18 evenly-spaced 4s windows
    eff_stride = 4.0 if dur > 20.0 else 2.0
    starts = list(np.arange(0.0, max(0.01, dur - 4.0 + 1e-3), eff_stride))
    if not starts:
        starts = [0.0]
    if len(starts) > 18:
        keep = np.linspace(0, len(starts) - 1, 18).round().astype(int).tolist()
        starts = [starts[k] for k in sorted(set(keep))]

    win_tensors = []
    for t_s in starts:
        i0 = int(round(t_s * sample_fps))
        idxs = np.linspace(i0, min(n_fr - 1, i0 + 7), 8).round().astype(int)
        crops = []
        last_box = None
        for fi in idxs:
            fr_rgb = frames_2hz[fi]
            faces = face_app.get(cv2.cvtColor(fr_rgb, cv2.COLOR_RGB2BGR))
            if faces:
                best = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
                last_box = best.bbox
            if last_box is not None:
                crops.append(crop_145x_384(fr_rgb, last_box))
        if len(crops) == 8:
            arr = np.stack(crops, axis=0).astype(np.float32).transpose(0, 3, 1, 2) / 255.0
            arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
            win_tensors.append(torch.from_numpy(arr))

    all_f384 = torch.stack(win_tensors, dim=0)
    fk_wins, sw_wins, rn_wins = [], [], []
    for b0 in range(0, len(all_f384), 6):
        f_b = all_f384[b0 : b0 + 6].to(device, non_blocking=True)
        Bv, Tv = f_b.shape[:2]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out = model(f_b.reshape(Bv * Tv, 3, 384, 384))
        fk_w = out["is_fake_logit"].float().view(Bv, Tv)
        sw_w = out["face_swap_logit"].float().view(Bv, Tv)
        rn_w = out["reenact_logit"].float().view(Bv, Tv)
        fk_wins.extend((0.5 * fk_w.mean(dim=1) + 0.5 * torch.quantile(fk_w, 0.75, dim=1)).cpu().tolist())
        sw_wins.extend((0.5 * sw_w.mean(dim=1) + 0.5 * torch.quantile(sw_w, 0.75, dim=1)).cpu().tolist())
        rn_wins.extend((0.5 * rn_w.mean(dim=1) + 0.5 * torch.quantile(rn_w, 0.75, dim=1)).cpu().tolist())
    return {
        "fk": np.array(fk_wins, dtype=np.float32),
        "sw": np.array(sw_wins, dtype=np.float32),
        "rn": np.array(rn_wins, dtype=np.float32),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/workspace/sherlock_god/checkpoints/visual_specialist_v2/best_visual_specialist_v2.pt")
    ap.add_argument("--eval_manifest", default="/workspace/sherlock_god/data/processed/manifests/visual_v2_dec2026_zeroshot_eval.json")
    ap.add_argument(
        "--real_videos",
        nargs="*",
        default=[],
        help="Optional local authentic webcam interview videos for real-world false-positive floor verification",
    )
    ap.add_argument("--margin", type=float, default=0.50, help="Safety margin above worst real window logit")
    ap.add_argument("--write", action="store_true", help="Write cal_thresholds directly into checkpoint")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    vcfg = ckpt["config"]
    model = VisualForensicSpecialistV2(
        backbone_name=vcfg.get("backbone_name", "vit_large_patch16_dinov3.lvd1689m"),
        embed_dim=int(vcfg.get("embed_dim", 384)),
        effort_rank=int(vcfg.get("effort_rank", 32)),
        effort_top_layers=int(vcfg.get("effort_top_layers", 12)),
        pretrained=True,
        gradient_checkpointing=False,
    )
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.to(device).eval()

    with open(args.eval_manifest) as f:
        rows = json.load(f)
    fk_m, sw_m, rn_m = score_manifest(model, rows, device)

    real_idx = np.array([i for i, r in enumerate(rows) if int(r["label"]) == 0])
    real_fk_w = pool_8frame(fk_m[real_idx], seed=1)
    real_sw_w = pool_8frame(sw_m[real_idx], seed=2)
    real_rn_w = pool_8frame(rn_m[real_idx], seed=3)

    print("=== 1. HELD-OUT REAL CROPS (MAVOS-DD EN + RTFS-10K Unseen) ===")
    for name, arr, warr in [("is_fake", fk_m[real_idx], real_fk_w), ("face_swap", sw_m[real_idx], real_sw_w), ("reenact", rn_m[real_idx], real_rn_w)]:
        print(
            f"  {name:10s} | 1-frame: med={np.median(arr):+.2f} p95={np.percentile(arr,95):+.2f} p99={np.percentile(arr,99):+.2f} "
            f"| 8-fr win: med={np.median(warr):+.2f} p99={np.percentile(warr,99):+.2f} p99.5={np.percentile(warr,99.5):+.2f}"
        )

    import onnxruntime as ort
    from insightface.app import FaceAnalysis
    use_cuda_ort = ("CUDAExecutionProvider" in ort.get_available_providers()) and (device.type == "cuda")
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if use_cuda_ort else ["CPUExecutionProvider"]
    face_app = FaceAnalysis(name="buffalo_l", allowed_modules=["detection"], providers=providers)
    face_app.prepare(ctx_id=0 if use_cuda_ort else -1, det_size=(160, 160))

    max_iv_fk, max_iv_sw, max_iv_rn = -10.0, -10.0, -10.0
    print("\n=== 2. REAL HUMAN LIVE INTERVIEWS (EXACT 1.45x SCRFD + 8-FRAME WINDOW POOLING) ===")
    for vp in args.real_videos:
        if not Path(vp).exists():
            print(f"  [SKIP] missing {vp}")
            continue
        res = score_real_interview_fast(model, face_app, vp, device)
        max_iv_fk = max(max_iv_fk, float(res["fk"].max()))
        max_iv_sw = max(max_iv_sw, float(res["sw"].max()))
        max_iv_rn = max(max_iv_rn, float(res["rn"].max()))
        print(
            f"  {Path(vp).name:28s} (N={len(res['fk']):2d}) | "
            f"fk: med={np.median(res['fk']):+.2f} max={res['fk'].max():+.2f} | "
            f"sw: med={np.median(res['sw']):+.2f} max={res['sw'].max():+.2f} | "
            f"rn: med={np.median(res['rn']):+.2f} max={res['rn'].max():+.2f}"
        )

    fake_thr = round(max(0.55, float(np.percentile(real_fk_w, 99.5)) + args.margin, max_iv_fk + args.margin), 3)
    swap_thr = round(max(0.55, float(np.percentile(real_sw_w, 99.5)) + args.margin, max_iv_sw + args.margin), 3)
    reen_thr = round(max(0.55, float(np.percentile(real_rn_w, 99.5)) + args.margin, max_iv_rn + args.margin), 3)
    print(f"\n=== CALIBRATED THRESHOLDS (margin={args.margin:+.2f}) ===")
    print(f"  fake_thr = {fake_thr:+.3f}  |  swap_thr = {swap_thr:+.3f}  |  reen_thr = {reen_thr:+.3f}")

    print("\n=== 3. ZERO-SHOT 8-FRAME WINDOW TPR AT CALIBRATED THRESHOLDS ===")
    by_src: Dict[str, List[int]] = {}
    for i, r in enumerate(rows):
        if int(r["label"]) == 1:
            by_src.setdefault(r["source"], []).append(i)
    for src in sorted(by_src.keys()):
        idxs = np.array(by_src[src])
        fk_w = pool_8frame(fk_m[idxs], seed=10, n_draws=400)
        sw_w = pool_8frame(sw_m[idxs], seed=10, n_draws=400)
        rn_w = pool_8frame(rn_m[idxs], seed=10, n_draws=400)
        hit_sw = (sw_w > swap_thr) & (fk_w > fake_thr - 0.60)
        hit_rn = (rn_w > reen_thr) & (fk_w > fake_thr - 0.60)
        hit_fk = fk_w > fake_thr
        hit_any = hit_sw | hit_rn | hit_fk
        print(
            f"  {src:26s} | TPR_any={100*hit_any.mean():5.1f}% | "
            f"sw_hit={100*hit_sw.mean():5.1f}% | rn_hit={100*hit_rn.mean():5.1f}% | "
            f"med(fk={np.median(fk_w):+.2f}, sw={np.median(sw_w):+.2f}, rn={np.median(rn_w):+.2f})"
        )

    if args.write:
        ckpt["cal_thresholds"] = {
            "fake_thr": float(fake_thr),
            "swap_thr": float(swap_thr),
            "reen_thr": float(reen_thr),
            "margin": float(args.margin),
            "max_real_iv_fk": float(max_iv_fk),
            "max_real_iv_sw": float(max_iv_sw),
            "max_real_iv_rn": float(max_iv_rn),
        }
        torch.save(ckpt, args.ckpt)
        print(f"\n[SAVED] Updated cal_thresholds in {args.ckpt}!")


if __name__ == "__main__":
    main()
