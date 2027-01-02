"""CLI entrypoint for Sherlock-Omni (`sherlock-detect`).

Run v1 (baseline) or v2 (latest) on any video, audio, image, or folder:
  sherlock-detect --version v2 --input sample.mp4
  sherlock-detect --version v1 --input sample.mp4
  sherlock-detect --download-weights
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Dict, List

from sherlock.engine.inference import SherlockEngine
from sherlock.paths import CHECKPOINTS_DIR, DEFAULT_HF_REPO_ID, ensure_checkpoints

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
    parser.add_argument("--input", type=str, default="", help="Path to a video, audio, image, or directory")
    parser.add_argument(
        "--version",
        type=str,
        choices=["v1", "v2"],
        default="v2",
        help="Detector version: v1 (baseline) or v2 (latest, default)",
    )
    parser.add_argument(
        "--download-weights",
        action="store_true",
        help=f"Pre-download required checkpoints from {DEFAULT_HF_REPO_ID} and exit (if --input is omitted)",
    )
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
    parser.add_argument("--max_duration", type=float, default=1800.0, help="Max seconds to inspect per file (default: 1800 = 30 min)")
    parser.add_argument("--no_vjepa2", action="store_true", help="Disable V-JEPA 2 world-model temporal residual")
    parser.add_argument("--out_json", type=str, default="", help="Optional path to save full JSON report(s)")
    args = parser.parse_args()

    if args.download_weights:
        ckpt_dir = ensure_checkpoints()
        print(f"Weights ready in {ckpt_dir}")
        if not args.input:
            return

    if not args.input:
        parser.error("--input is required unless --download-weights is used alone.")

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
        version=args.version,
    )

    outputs: List[Dict[str, object]] = []
    print(f"\n[Sherlock-Omni {args.version}]")
    print(f"{'File':36s} | {'Type':5s} | {'Tier':8s} | {'Risk':6s} | {'Swap':6s} | {'LipSyn':6s} | {'Voice':6s} | {'AVSync':6s} | {'Sec':5s}")
    print("-" * 110)

    for path in files:
        ext = path.suffix.lower()
        t0 = time.time()
        try:
            if ext in AUDIO_EXTS:
                kind = "audio"
                rep = engine.analyze_audio(str(path), max_duration_sec=args.max_duration)
            elif ext in IMAGE_EXTS:
                kind = "image"
                rep = engine.analyze_image(str(path))
            else:
                kind = "video"
                rep = engine.analyze_video(str(path), max_duration_sec=args.max_duration)
        except Exception as exc:
            dt = time.time() - t0
            print(f"{path.name[:36]:36s} | {'err':5s} | {'ERROR':8s} | {'  -  ':6s} | {str(exc)[:42]} ({dt:.1f}s)")
            outputs.append({"video_path": str(path), "version": args.version, "error": str(exc), "elapsed_sec": round(dt, 2)})
            continue
        dt = time.time() - t0
        ch = rep.channel_peak_probs
        print(
            f"{path.name[:36]:36s} | {kind:5s} | {rep.risk_tier:8s} | {rep.overall_risk_score*100:5.1f}% | "
            f"{ch.get('face_swap', 0)*100:5.1f}% | {ch.get('face_reenact_lipsync', 0)*100:5.1f}% | "
            f"{ch.get('voice_clone_vc', 0)*100:5.1f}% | {ch.get('av_proxy_desync', 0)*100:5.1f}% | {dt:4.1f}s"
        )
        d = engine.to_dict(rep)
        d["version"] = args.version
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
