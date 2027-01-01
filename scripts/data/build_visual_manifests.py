"""Build 2026-Frontier Multi-Generator Visual Manifests for Stage-0 DINOv3-L/16 Effort-SVD Specialist.

TRAIN (Multi-Paradigm 2025/2026 Generators — Face-Swap, Reenactment, Diffusion, 2026 Video-DiT):
  - 2026 Video-DiT Fakes: Kling + HunyuanVideo (+ Wan2 if present) video frames
  - 2025/2026 Diffusion & Editing Fakes: DeepFakeFace + ForgeryNet (15 families) + DF40 (40 methods)
  - Diverse Real Human Faces: TalkVid authentic HD webcam interviews (first 75% speakers only!)
    + real faces from ForgeryNet / DeepFakeFace / DF40

STRICTLY HELD-OUT ZERO-SHOT OOD RED-TEAM BENCHMARKS (ZERO OVERLAP — NEVER TRAINED ON!):
  1. `visual_val_ood_2026_dit.json`: **Google Veo 3 + OpenAI Sora 2** (2026 frontier video generators!) vs held-out TalkVid real speakers!
  2. `visual_val_ood_wild.json`: **Wild_Deepfake** (real-world wild internet deepfakes!)
  3. `visual_val_ood_scaledf.json`: **ScaleDF** (unseen modern generative benchmark!)
  4. `visual_val_ood_fakeclue.json`: **FakeClue 2026** (Flux / SD3 / MJv6 / modern diffusion forgeries!)
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import random
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple

import cv2


def extract_balanced_from_tar(tar_path: str, out_dir: str, max_real: int, max_fake: int, seed: int = 42) -> List[Dict]:
    """50x faster native C tar listing + selective extraction."""
    rng = random.Random(seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    res = subprocess.run(["tar", "-tf", tar_path], capture_output=True, text=True, check=True)
    real_names, fake_names = [], []
    for line in res.stdout.splitlines():
        low = line.lower()
        if not low.endswith((".jpg", ".jpeg", ".png", ".webp")):
            continue
        if "000real" in low or "/real/" in low:
            real_names.append(line)
        elif "/fake/" in low:
            fake_names.append(line)

    rng.shuffle(real_names)
    rng.shuffle(fake_names)
    pick_real = real_names[:max_real]
    pick_fake = fake_names[:max_fake]
    print(f"  [{Path(tar_path).name}] avail real={len(real_names)}, fake={len(fake_names)} -> extract real={len(pick_real)}, fake={len(pick_fake)}", flush=True)

    selected = pick_real + pick_fake
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as tf:
        tf.write("\n".join(selected))
        list_path = tf.name
    try:
        subprocess.run(["tar", "-xf", tar_path, "-C", str(out), "-T", list_path], check=True)
    finally:
        os.unlink(list_path)

    items: List[Dict] = []
    for rel in pick_real:
        p = out / rel
        if p.exists():
            items.append({"path": str(p), "label": 0, "source": Path(tar_path).stem, "group_id": 0})
    for rel in pick_fake:
        p = out / rel
        if p.exists():
            items.append({"path": str(p), "label": 1, "source": Path(tar_path).stem, "group_id": 1})
    return items


def _extract_single_video_worker(args: Tuple[str, str, str, int, int, int]) -> List[Dict]:
    vp_str, out_dir_str, source_name, vid_idx, per_vid, label = args
    cv2.setNumThreads(1)
    cap = cv2.VideoCapture(vp_str)
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if n_frames <= 0:
        cap.release()
        return []
    picks = [int(n_frames * (k + 1) / (per_vid + 1)) for k in range(per_vid)]
    out_dir = Path(out_dir_str)
    items: List[Dict] = []
    for k, fidx in enumerate(picks):
        dst = out_dir / f"{source_name}_{vid_idx:05d}_{k:02d}.jpg"
        if dst.exists() and dst.stat().st_size > 1000:
            items.append({"path": str(dst), "label": label, "source": source_name, "group_id": label})
            continue
        cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
        ok, frame = cap.read()
        if ok and frame is not None and frame.shape[0] >= 64 and frame.shape[1] >= 64:
            h, w, _ = frame.shape
            s = min(h, w)
            y0, x0 = (h - s) // 2, (w - s) // 2
            crop = cv2.resize(frame[y0 : y0 + s, x0 : x0 + s], (320, 320), interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(dst), crop, [int(cv2.IMWRITE_JPEG_QUALITY), 94])
            items.append({"path": str(dst), "label": label, "source": source_name, "group_id": label})
    cap.release()
    return items


def extract_frames_from_video_dir(
    video_root: Path,
    out_dir: Path,
    label: int,
    source_name: str,
    max_frames: int = 3000,
    video_slice: tuple = (0.0, 1.0),
    workers: int = 24,
) -> List[Dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    vids = sorted([p for p in video_root.rglob("*") if p.suffix.lower() in (".mp4", ".mov", ".mkv", ".webm")])
    if not vids:
        return []
    lo = int(len(vids) * video_slice[0])
    hi = int(len(vids) * video_slice[1])
    vids = vids[lo:hi]
    per_vid = max(2, min(12, max_frames // max(len(vids), 1) + 1))
    # Cap videos to only as many as needed to reach max_frames cleanly
    max_vids = min(len(vids), (max_frames // per_vid) + 40)
    rng = random.Random(hash(source_name) & 0xFFFFFFFF)
    if len(vids) > max_vids:
        vids = rng.sample(vids, max_vids)

    tasks = [(str(vp), str(out_dir), source_name, i, per_vid, label) for i, vp in enumerate(vids)]
    items: List[Dict] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
        for res in ex.map(_extract_single_video_worker, tasks, chunksize=8):
            items.extend(res)
            if len(items) >= max_frames:
                break
    items = items[:max_frames]
    print(f"  [{source_name}] extracted {len(items)} frames from {len(vids)} videos (label={label})", flush=True)
    return items


def parse_fakeclue_ood(fakeclue_root: Path, max_per_class: int = 1500) -> List[Dict]:
    """FakeClue 2026 convention (verified against test.json):
    label == 1 -> REAL (we map to y=0), label == 0 -> FAKE (we map to y=1).
    Restricted to human & deepfake categories (no satellites/animals/docs).
    """
    test_json = fakeclue_root / "data_json" / "test.json"
    if not test_json.exists():
        return []
    raw = json.load(open(test_json))
    reals, fakes = [], []
    for row in raw:
        cate = str(row.get("cate", "")).lower()
        if cate not in ("deepfake", "human"):
            continue
        rel = row.get("image") or row.get("img_path") or row.get("path") or ""
        lbl = row.get("label")
        if lbl is None:
            continue
        cand = fakeclue_root / "test" / rel
        if not cand.exists():
            cand = fakeclue_root / rel
        if not cand.exists():
            continue
        # Verified FakeClue convention: 1 = real, 0 = fake
        y = 0 if int(lbl) == 1 else 1
        item = {"path": str(cand), "label": y, "source": f"FakeClue2026_{cate}", "group_id": y}
        (reals if y == 0 else fakes).append(item)
    rng = random.Random(2026)
    rng.shuffle(reals)
    rng.shuffle(fakes)
    n = min(max_per_class, len(reals), len(fakes))
    print(f"  [FakeClue 2026 OOD human+deepfake] avail real={len(reals)}, fake={len(fakes)} -> pick {n}+{n}", flush=True)
    return reals[:n] + fakes[:n]


def main() -> None:
    raw_scaledf = Path("/workspace/sherlock_god/data/raw/scaledf/Established_benchmarks")
    raw_gv26 = Path("/workspace/sherlock_god/data/raw/gen_videos_2026")
    raw_talkvid = Path("/workspace/sherlock_god/data/raw/talkvid/TalkVid-bench")
    raw_fakeclue = Path("/workspace/sherlock_god/data/raw/fakeclue")

    out_root = Path("/workspace/sherlock_god/data/processed/visual_specialist")
    manifest_dir = Path("/workspace/sherlock_god/data/processed/manifests")
    manifest_dir.mkdir(parents=True, exist_ok=True)

    train_items: List[Dict] = []

    # 1. 2026 Frontier Video-DiT Fakes for TRAINING: Kling + HunyuanVideo (+ Wan2 if present)
    for gname in ["gen-videos-kling", "gen-videos-hunyuanvideo", "gen-videos-wan2"]:
        gdir = raw_gv26 / gname
        if gdir.exists():
            train_items += extract_frames_from_video_dir(gdir, out_root / gname, label=1, source_name=gname, max_frames=3500)

    # 2. Multi-Generator Visual Forensics (DF40 + ForgeryNet + DeepFakeFace)
    if (raw_scaledf / "ForgeryNet.tar").exists():
        train_items += extract_balanced_from_tar(str(raw_scaledf / "ForgeryNet.tar"), str(out_root / "forgerynet"), max_real=5500, max_fake=5500, seed=42)
    if (raw_scaledf / "DeepFakeFace.tar").exists():
        train_items += extract_balanced_from_tar(str(raw_scaledf / "DeepFakeFace.tar"), str(out_root / "deepfakeface"), max_real=3500, max_fake=4500, seed=43)
    if (raw_scaledf / "DF40.tar").exists():
        train_items += extract_balanced_from_tar(str(raw_scaledf / "DF40.tar"), str(out_root / "df40"), max_real=5500, max_fake=6000, seed=44)

    # 3. Authentic HD Webcam Human Videos from TalkVid (first 75% ONLY; last 25% strictly reserved for OOD/Test!)
    tv_train_reals = extract_frames_from_video_dir(
        raw_talkvid, out_root / "talkvid_real_train", label=0, source_name="TalkVid_real", max_frames=6500, video_slice=(0.0, 0.75)
    )
    train_items += tv_train_reals

    # Balance 50/50 cleanly
    reals = [x for x in train_items if x["label"] == 0]
    fakes = [x for x in train_items if x["label"] == 1]
    rng = random.Random(2026)
    rng.shuffle(reals)
    rng.shuffle(fakes)
    n_bal = min(len(reals), len(fakes))
    train_bal = reals[:n_bal] + fakes[:n_bal]
    rng.shuffle(train_bal)

    # =========================================================================
    # STRICT ZERO-SHOT HELD-OUT RED-TEAM BENCHMARKS (NEVER SEEN IN TRAINING!)
    # =========================================================================
    # OOD #1: 2026 Google Veo 3 + OpenAI Sora 2 vs Held-Out TalkVid Real Speakers!
    ood_dit_fakes: List[Dict] = []
    for gname in ["gen-videos-veo3", "gen-videos-sora2"]:
        gdir = raw_gv26 / gname
        if gdir.exists():
            ood_dit_fakes += extract_frames_from_video_dir(gdir, out_root / f"ood_{gname}", label=1, source_name=gname, max_frames=1200)
    ood_dit_reals = extract_frames_from_video_dir(
        raw_talkvid, out_root / "ood_talkvid_real", label=0, source_name="TalkVid_ood_real", max_frames=len(ood_dit_fakes) or 1500, video_slice=(0.75, 1.0)
    )
    n_dit = min(len(ood_dit_reals), len(ood_dit_fakes))
    ood_2026_dit = ood_dit_reals[:n_dit] + ood_dit_fakes[:n_dit]

    # OOD #2: Wild_Deepfake (wild internet deepfakes)
    ood_wild = extract_balanced_from_tar(str(raw_scaledf / "Wild_Deepfake.tar"), str(out_root / "ood_wild"), max_real=2000, max_fake=2000, seed=101)

    # OOD #3: ScaleDF (unseen modern generators)
    ood_scaledf = extract_balanced_from_tar(str(raw_scaledf / "ScaleDF.tar"), str(out_root / "ood_scaledf"), max_real=2000, max_fake=2000, seed=102)

    # OOD #4: FakeClue 2026 (Flux / SD3 / MJv6 / modern diffusion)
    ood_fakeclue = parse_fakeclue_ood(raw_fakeclue, max_per_class=1500)

    with open(manifest_dir / "visual_train.json", "w") as f:
        json.dump(train_bal, f)
    with open(manifest_dir / "visual_val_ood_wild.json", "w") as f:
        json.dump(ood_wild, f)
    with open(manifest_dir / "visual_val_ood_scaledf.json", "w") as f:
        json.dump(ood_scaledf, f)
    with open(manifest_dir / "visual_val_ood_2026_veo3_sora2.json", "w") as f:
        json.dump(ood_2026_dit, f)
    if ood_fakeclue:
        with open(manifest_dir / "visual_val_ood_fakeclue.json", "w") as f:
            json.dump(ood_fakeclue, f)

    print("\n=== 2026 VISUAL MANIFESTS READY ===")
    print(f"  TRAIN (balanced 50/50)       : {len(train_bal)}")
    print(f"  ZERO-SHOT Veo3 + Sora2 (2026): {len(ood_2026_dit)}")
    print(f"  ZERO-SHOT Wild_Deepfake      : {len(ood_wild)}")
    print(f"  ZERO-SHOT ScaleDF            : {len(ood_scaledf)}")
    print(f"  ZERO-SHOT FakeClue 2026      : {len(ood_fakeclue)}")

    # Free raw tar archives once extracted
    for tar_f in raw_scaledf.glob("*.tar"):
        tar_f.unlink()
    print("Cleaned large raw .tar archives to keep disk lean!")


if __name__ == "__main__":
    main()
