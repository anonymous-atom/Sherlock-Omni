#!/usr/bin/env python3
"""CLI Inference Runner for Sherlock-Omni (Video, Audio, and Image Deepfake Detection).

Usage:
  PYTHONPATH=src python scripts/inference/detect_deepfake.py --input clip.mp4
  PYTHONPATH=src python scripts/inference/detect_deepfake.py --input voice.wav
  PYTHONPATH=src python scripts/inference/detect_deepfake.py --input portrait.jpg
  PYTHONPATH=src python scripts/inference/detect_deepfake.py --input /path/to/folder --out_json results.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Dict, List

from sherlock.engine.inference import SherlockEngine
from sherlock.paths import CHECKPOINTS_DIR

VIDEO_EXTS = {".mp4", ".webm", ".mkv", ".mov", ".avi", ".m4v"}
AUDIO_EXTS = {".wav", ".mp3", ".flac", ".m4a", ".ogg", ".opus", ".aac"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def _collect_inputs(target: Path) -> List[Path]:
    if target.is_file():
        return [target]
    if target.is_dir():
        valid = VIDEO_EXTS | AUDIO_EXTS | IMAGE_EXTS
        return sorted(p for p in target.rglob("*") if p.is_file() and p.suffix.lower() in valid)
    raise FileNotFoundError(f"Input path does not exist: {target}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Sherlock-Omni Video, Audio & Image Deepfake Detector")
    parser.add_argument("--input", required=True, type=str, help="Path to a video, audio, image, or directory")
    parser.add_argument(
        "--ckpt",
        type=str,
        default=str(CHECKPOINTS_DIR / "sherlock_omni_v2_realworld" / "best_sherlock_omni.pt"),
        help="Path to SherlockOmni Stage-2 checkpoint",
    )
    parser.add_argument(
        "--visual_ckpt",
        type=str,
        default=str(CHECKPOINTS_DIR / "visual_specialist_v2" / "best_visual_specialist_v2.pt"),
        help="Path to Sherlock-Visual-X v2 checkpoint",
    )
    parser.add_argument(
        "--audio_ckpt",
        type=str,
        default=str(CHECKPOINTS_DIR / "audio_specialist_xlsr" / "best_audio_specialist.pt"),
        help="Path to Stage-0 XLS-R Audio Specialist checkpoint",
    )
    parser.add_argument("--device", type=str, default="cuda", help="Device (`cuda` or `cpu`)")
    parser.add_argument("--no_vjepa2", action="store_true", help="Disable V-JEPA 2 world-model temporal residual")
    parser.add_argument("--out_json", type=str, default="", help="Optional path to save full JSON report(s)")
    args = parser.parse_args()

    files = _collect_inputs(Path(args.input))
    if not files:
        print(f"No supported media files found under {args.input}")
        return

    engine = SherlockEngine(
        checkpoint_path=args.ckpt,
        device=args.device,
        use_vjepa2=not args.no_vjepa2,
        visual_s0_ckpt=args.visual_ckpt,
        audio_s0_ckpt=args.audio_ckpt,
    )

    outputs: List[Dict[str, object]] = []
    print(f"\n{'File':36s} | {'Type':5s} | {'Tier':8s} | {'Risk':6s} | {'Swap':6s} | {'LipSyn':6s} | {'Voice':6s} | {'AVSync':6s} | {'Sec':5s}")
    print("-" * 110)

    for path in files:
        ext = path.suffix.lower()
        t0 = time.time()
        if ext in AUDIO_EXTS:
            kind = "audio"
            rep = engine.analyze_audio(str(path))
        elif ext in IMAGE_EXTS:
            kind = "image"
            rep = engine.analyze_image(str(path))
        else:
            kind = "video"
            rep = engine.analyze_video(str(path))
        dt = time.time() - t0
        ch = rep.channel_peak_probs
        print(
            f"{path.name[:36]:36s} | {kind:5s} | {rep.risk_tier:8s} | {rep.overall_risk_score*100:5.1f}% | "
            f"{ch.get('face_swap', 0)*100:5.1f}% | {ch.get('face_reenact_lipsync', 0)*100:5.1f}% | "
            f"{ch.get('voice_clone_vc', 0)*100:5.1f}% | {ch.get('av_proxy_desync', 0)*100:5.1f}% | {dt:4.1f}s"
        )
        d = engine.to_dict(rep)
        d["media_type"] = kind
        d["elapsed_sec"] = round(dt, 2)
        outputs.append(d)

    if args.out_json:
        out_path = Path(args.out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = outputs[0] if len(outputs) == 1 else outputs
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nSaved JSON report to {out_path}")


if __name__ == "__main__":
    main()
