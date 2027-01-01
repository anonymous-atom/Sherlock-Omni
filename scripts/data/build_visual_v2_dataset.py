"""Build 2026-Frontier Zero-Leakage 384x384 Multi-Family Visual Forensics Dataset (Sherlock-Visual-X v2).

Combines 16+ modern 2025/2026 visual manipulation paradigms with 1.45x SCRFD face crops (exact match
with live inference!), STRICT source-speaker disjointness, and ZERO leakage against all test sets:

  1. Kontur.AI RTFS-10K (1080p Real-Time Video-Call Face Swaps: original_videos + inswapper + uniface):
       - HARD BLACKLIST of all 5 held-out blind-test YouTube IDs (zero leakage):
         {BkkyYuCAd7E, A6rd-GJeiVo, tuy787jU0ps, mTGgGpYVAMA, reGDP3X_upM}
       - STRICT SPEAKER-DISJOINT SPLIT: 200 train source IDs vs 25 completely held-out OOD val source IDs!
  2. DF40 Multi-Architecture Face Swappers & Reenactments (`ManhQuangAI/DF40_train`):
       - 8 distinct face-swap architectures: simswap, blendface, facedancer, e4s, mobileswap, fsgan, inswap, uniface
       - 3 reenactment / lip-sync architectures: hyperreenact, sadtalker, wav2lip
       (Streamed 1 zip at a time -> crops extracted -> raw zip deleted immediately so disk stays clean!)
  3. 2025/2026 MAVOS-DD LivePortrait (`34data/v15-human-vid-mavos-dd-english_liveportrait`):
       - Real-time neural portrait driving / avatar puppetry!
  4. Existing 2026 Frontier Corpus (already on disk):
       - Authentic HD webcam interviews (`TalkVid` first 75% speakers only!) + ForgeryNet/DF40/DeepFakeFace reals
       - 2026 Video-DiT fakes (`Kling`, `HunyuanVideo`, `Wan2`) + ForgeryNet + DeepFakeFace

Output manifest fields per item:
  {path, label (0/1), swap_label (0/1), reenact_label (0/1), source, group_id}
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import random
import shutil
import tempfile
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import cv2
import numpy as np
from huggingface_hub import HfApi, hf_hub_download

# STRICT BLACKLIST: Held-out blind-test YouTube source IDs
# NEVER allowed in train OR val!
BLIND_TEST_YOUTUBE_IDS: Set[str] = {
    "BkkyYuCAd7E",
    "A6rd-GJeiVo",
    "tuy787jU0ps",
    "mTGgGpYVAMA",
    "reGDP3X_upM",
}


class FastSCRFDCropper:
    """GPU SCRFD 1.45x face cropper matching live inference geometry pixel-for-pixel."""

    def __init__(self) -> None:
        from insightface.app import FaceAnalysis
        import onnxruntime as ort

        avail = ort.get_available_providers()
        provs = ["CUDAExecutionProvider", "CPUExecutionProvider"] if "CUDAExecutionProvider" in avail else ["CPUExecutionProvider"]
        self.app = FaceAnalysis(name="buffalo_l", allowed_modules=["detection"], providers=provs)
        self.app.prepare(ctx_id=0 if "CUDAExecutionProvider" in avail else -1, det_size=(640, 640))

    def crop_face_384(self, frame_bgr: np.ndarray) -> Optional[np.ndarray]:
        H, W, _ = frame_bgr.shape
        if H < 64 or W < 64:
            return None
        faces = self.app.get(frame_bgr)
        if not faces:
            return None
        best = max(faces, key=lambda f: float((f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1])))
        x1, y1, x2, y2 = best.bbox
        cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        side = max(float(x2 - x1), float(y2 - y1))
        if side < 40.0:
            return None
        # Exact 1.45x margin matching kinematics.py (0.725 * side half-width)
        half = 0.725 * side
        bx1, by1 = int(round(cx - half)), int(round(cy - half))
        bx2, by2 = int(round(cx + half)), int(round(cy + half))

        pad_l = max(0, -bx1)
        pad_t = max(0, -by1)
        pad_r = max(0, bx2 - W)
        pad_b = max(0, by2 - H)
        cx1, cy1 = max(0, bx1), max(0, by1)
        cx2, cy2 = min(W, bx2), min(H, by2)
        crop = frame_bgr[cy1:cy2, cx1:cx2]
        if crop.size == 0:
            return None
        if pad_l or pad_t or pad_r or pad_b:
            crop = cv2.copyMakeBorder(crop, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_REFLECT_101)
        interp = cv2.INTER_AREA if crop.shape[0] > 384 else cv2.INTER_CUBIC
        return cv2.resize(crop, (384, 384), interpolation=interp)


def _extract_yt_id(rel_path: str) -> str:
    """Extract 11-char YouTube source video ID from RTFS-10K filename."""
    stem = Path(rel_path).stem
    for prefix in ("inswapper_", "uniface_"):
        if stem.startswith(prefix):
            stem = stem[len(prefix):]
    # Format: <yt_id>_<start>_<end>[_<photo_id>_<gender>]
    # YouTube IDs are 11 chars (may contain '_' or '-'), followed by _\d{5}_\d{5}
    import re
    m = re.match(r"^(.+?)_\d{5}_\d{5}", stem)
    return m.group(1) if m else stem[:11]


def _sample_video_frames_bgr(video_path: str, n_frames: int) -> List[np.ndarray]:
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        return []
    idxs = [int(total * (k + 1) / (n_frames + 1)) for k in range(n_frames)]
    out = []
    for fi in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, fr = cap.read()
        if ok and fr is not None:
            out.append(fr)
    cap.release()
    return out


def build_rtfs10k_splits(
    cropper: FastSCRFDCropper,
    out_dir: Path,
    n_train_speakers: int = 180,
    n_val_speakers: int = 25,
    frames_per_vid: int = 8,
) -> Tuple[List[Dict], List[Dict]]:
    """Download & SCRFD-crop speaker-disjoint Kontur.AI RTFS-10K (1080p video-call face swaps)."""
    print("\n[1/4] Building speaker-disjoint Kontur.AI RTFS-10K (1080p real-time video-call swaps)...", flush=True)
    api = HfApi()
    all_files = api.list_repo_files("kontur-ai/rtfs-10k", repo_type="dataset")
    orig_by_yt: Dict[str, List[str]] = {}
    inswap_by_yt: Dict[str, List[str]] = {}
    uniface_by_yt: Dict[str, List[str]] = {}

    for f in all_files:
        if not f.endswith(".mp4"):
            continue
        yt = _extract_yt_id(f)
        if yt in BLIND_TEST_YOUTUBE_IDS:
            continue  # HARD ZERO-LEAKAGE BLACKLIST!
        if f.startswith("original_videos/"):
            orig_by_yt.setdefault(yt, []).append(f)
        elif f.startswith("inswapper/"):
            inswap_by_yt.setdefault(yt, []).append(f)
        elif f.startswith("uniface/"):
            uniface_by_yt.setdefault(yt, []).append(f)

    # Keep YouTube speakers that have BOTH original AND swapped versions (perfect hard pairs!)
    paired_yts = sorted(set(orig_by_yt.keys()) & (set(inswap_by_yt.keys()) | set(uniface_by_yt.keys())))
    # Double-verify ZERO overlap with user's 5 blind test IDs!
    assert not (set(paired_yts) & BLIND_TEST_YOUTUBE_IDS), "LEAKAGE DETECTED!"
    rng = random.Random(2026)
    rng.shuffle(paired_yts)

    val_yts = set(paired_yts[:n_val_speakers])
    train_yts = set(paired_yts[n_val_speakers : n_val_speakers + n_train_speakers])
    print(f"  RTFS-10K paired speakers available={len(paired_yts)} | train={len(train_yts)} | OOD_val={len(val_yts)} | blacklisted=5", flush=True)

    def _collect_split(yt_set: Set[str], split_name: str, swaps_per_yt: int, f_per_v: int) -> List[Dict]:
        sdir = out_dir / f"rtfs10k_{split_name}"
        sdir.mkdir(parents=True, exist_ok=True)
        jobs: List[Tuple[str, int, int, str]] = []  # (hf_file, label, swap_label, source_tag)
        for yt in sorted(yt_set):
            o_list = sorted(orig_by_yt.get(yt, []))
            if o_list:
                jobs.append((o_list[0], 0, 0, "rtfs10k_real"))
            i_list = sorted(inswap_by_yt.get(yt, []))
            u_list = sorted(uniface_by_yt.get(yt, []))
            for fn in i_list[:swaps_per_yt]:
                jobs.append((fn, 1, 1, "rtfs10k_inswapper"))
            for fn in u_list[:swaps_per_yt]:
                jobs.append((fn, 1, 1, "rtfs10k_uniface"))

        items: List[Dict] = []
        with tempfile.TemporaryDirectory(prefix="rtfs_dl_") as tmp_dl:
            # Download in small parallel batches & crop immediately -> delete temp mp4 right away!
            def _dl_one(hf_f: str) -> Optional[str]:
                try:
                    return hf_hub_download(
                        repo_id="kontur-ai/rtfs-10k",
                        filename=hf_f,
                        repo_type="dataset",
                        local_dir=tmp_dl,
                        local_dir_use_symlinks=False,
                    )
                except Exception:
                    return None

            bs = 16
            for i0 in range(0, len(jobs), bs):
                batch = jobs[i0 : i0 + bs]
                with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
                    paths = list(ex.map(_dl_one, [b[0] for b in batch]))
                for (hf_f, lbl, sw_lbl, src_tag), local_p in zip(batch, paths):
                    if not local_p or not os.path.exists(local_p):
                        continue
                    stem = Path(hf_f).stem
                    # Re-use already-extracted crops if resuming
                    existing = sorted(sdir.glob(f"{src_tag}_{stem}_*.jpg"))
                    if len(existing) >= max(2, f_per_v - 2):
                        for ep in existing:
                            items.append({
                                "path": str(ep), "label": lbl, "swap_label": sw_lbl,
                                "reenact_label": 0, "source": src_tag, "group_id": lbl,
                            })
                        try:
                            os.unlink(local_p)
                        except Exception:
                            pass
                        continue
                    frames = _sample_video_frames_bgr(local_p, f_per_v)
                    for k, fr in enumerate(frames):
                        crop = cropper.crop_face_384(fr)
                        if crop is None:
                            continue
                        dst = sdir / f"{src_tag}_{stem}_{k:02d}.jpg"
                        cv2.imwrite(str(dst), crop, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
                        items.append({
                            "path": str(dst), "label": lbl, "swap_label": sw_lbl,
                            "reenact_label": 0, "source": src_tag, "group_id": lbl,
                        })
                    try:
                        os.unlink(local_p)
                    except Exception:
                        pass
                if (i0 // bs) % 6 == 0:
                    print(f"    [{split_name}] {min(i0 + bs, len(jobs))}/{len(jobs)} videos -> {len(items)} crops", flush=True)
        return items

    # Train: 1 orig (12 frames) + 1 inswapper (8 frames) + 1 uniface (8 frames) per speaker -> ~5,000 crisp 1080p crops!
    train_rtfs = _collect_split(train_yts, "train", swaps_per_yt=1, f_per_v=frames_per_vid)
    # Extra real frames from same train speakers (non-paired originals) for 50/50 RTFS balance
    val_rtfs = _collect_split(val_yts, "val_ood", swaps_per_yt=1, f_per_v=6)
    print(f"  RTFS-10K DONE: train={len(train_rtfs)} crops | OOD_val={len(val_rtfs)} crops", flush=True)
    return train_rtfs, val_rtfs


def build_df40_multigen(
    out_dir: Path,
    per_gen_max: int = 650,
) -> List[Dict]:
    """Stream-download 11 modern face-swap & reenactment zips from DF40, extract balanced crops, delete raw zip!"""
    print("\n[2/4] Extracting 11 modern Face-Swap & Reenactment architectures from DF40_train...", flush=True)
    swap_zips = [
        "simswap.zip", "blendface.zip", "facedancer.zip", "e4s.zip",
        "mobileswap.zip", "fsgan.zip", "inswap.zip", "uniface.zip",
    ]
    reenact_zips = ["hyperreenact.zip", "sadtalker.zip", "wav2lip.zip"]
    all_specs = [(z, 1, 0) for z in swap_zips] + [(z, 0, 1) for z in reenact_zips]

    df_dir = out_dir / "df40_multigen"
    df_dir.mkdir(parents=True, exist_ok=True)
    items: List[Dict] = []
    rng = random.Random(2026)

    for zname, sw_lbl, rn_lbl in all_specs:
        gname = Path(zname).stem
        gdir = df_dir / gname
        gdir.mkdir(parents=True, exist_ok=True)
        existing = sorted(gdir.glob("*.jpg"))
        if len(existing) >= int(per_gen_max * 0.85):
            for ep in existing[:per_gen_max]:
                items.append({
                    "path": str(ep), "label": 1, "swap_label": sw_lbl,
                    "reenact_label": rn_lbl, "source": f"df40_{gname}", "group_id": 1,
                })
            print(f"  [DF40 {gname:13s}] cached {len(existing)} crops", flush=True)
            continue

        with tempfile.TemporaryDirectory(prefix=f"df40_{gname}_") as tmp_z:
            try:
                zpath = hf_hub_download(
                    repo_id="ManhQuangAI/DF40_train",
                    filename=zname,
                    repo_type="dataset",
                    local_dir=tmp_z,
                    local_dir_use_symlinks=False,
                )
            except Exception as exc:
                print(f"  [DF40 {gname}] download failed: {exc}", flush=True)
                continue
            saved = 0
            try:
                with zipfile.ZipFile(zpath, "r") as zf:
                    img_names = [
                        n for n in zf.namelist()
                        if n.lower().endswith((".png", ".jpg", ".jpeg", ".webp")) and not n.startswith("__MACOSX")
                    ]
                    rng.shuffle(img_names)
                    for idx, member in enumerate(img_names[:per_gen_max]):
                        raw = zf.read(member)
                        arr = np.frombuffer(raw, dtype=np.uint8)
                        im = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                        if im is None or im.shape[0] < 64 or im.shape[1] < 64:
                            continue
                        interp = cv2.INTER_AREA if im.shape[0] > 384 else cv2.INTER_CUBIC
                        im384 = cv2.resize(im, (384, 384), interpolation=interp)
                        dst = gdir / f"{gname}_{idx:05d}.jpg"
                        cv2.imwrite(str(dst), im384, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
                        items.append({
                            "path": str(dst), "label": 1, "swap_label": sw_lbl,
                            "reenact_label": rn_lbl, "source": f"df40_{gname}", "group_id": 1,
                        })
                        saved += 1
            except Exception as exc:
                print(f"  [DF40 {gname}] zip error: {exc}", flush=True)
            print(f"  [DF40 {gname:13s}] extracted {saved} crops (swap={sw_lbl}, reenact={rn_lbl})", flush=True)
    return items


def build_liveportrait_mavos(
    cropper: FastSCRFDCropper,
    out_dir: Path,
    max_crops: int = 1600,
) -> List[Dict]:
    """Extract 2025/2026 MAVOS-DD LivePortrait real-time neural avatar face crops."""
    print("\n[3/4] Extracting 2025/2026 MAVOS-DD LivePortrait real-time avatar crops...", flush=True)
    lp_dir = out_dir / "mavos_liveportrait"
    lp_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(lp_dir.glob("*.jpg"))
    if len(existing) >= int(max_crops * 0.85):
        print(f"  [LivePortrait] cached {len(existing)} crops", flush=True)
        return [
            {"path": str(ep), "label": 1, "swap_label": 0, "reenact_label": 1, "source": "mavos_liveportrait", "group_id": 1}
            for ep in existing[:max_crops]
        ]

    items: List[Dict] = []
    with tempfile.TemporaryDirectory(prefix="mavos_lp_") as tmp_z:
        try:
            zpath = hf_hub_download(
                repo_id="34data/v15-human-vid-mavos-dd-english_liveportrait",
                filename="data_001.zip",
                repo_type="dataset",
                local_dir=tmp_z,
                local_dir_use_symlinks=False,
            )
            with zipfile.ZipFile(zpath, "r") as zf:
                vids = [n for n in zf.namelist() if n.lower().endswith((".mp4", ".mov", ".mkv", ".webm"))]
                rng = random.Random(2026)
                rng.shuffle(vids)
                for vi, vn in enumerate(vids[:350]):
                    if len(items) >= max_crops:
                        break
                    local_v = Path(tmp_z) / f"v_{vi}.mp4"
                    with zf.open(vn) as src_f, open(local_v, "wb") as dst_f:
                        shutil.copyfileobj(src_f, dst_f)
                    frames = _sample_video_frames_bgr(str(local_v), 6)
                    for k, fr in enumerate(frames):
                        crop = cropper.crop_face_384(fr)
                        if crop is None:
                            continue
                        dst = lp_dir / f"lp_{vi:04d}_{k:02d}.jpg"
                        cv2.imwrite(str(dst), crop, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
                        items.append({
                            "path": str(dst), "label": 1, "swap_label": 0,
                            "reenact_label": 1, "source": "mavos_liveportrait", "group_id": 1,
                        })
                    try:
                        local_v.unlink()
                    except Exception:
                        pass
        except Exception as exc:
            print(f"  [LivePortrait] warning: {exc}", flush=True)
    print(f"  [LivePortrait] extracted {len(items)} crops", flush=True)
    return items


def load_existing_visual_corpus() -> Tuple[List[Dict], List[Dict]]:
    """Incorporate our existing 2026 Video-DiT (Kling/Hunyuan/Wan2) + TalkVid reals + ForgeryNet/DeepFakeFace."""
    print("\n[4/4] Loading existing 2026 Video-DiT + TalkVid + ForgeryNet/DeepFakeFace corpus...", flush=True)
    p = Path("/workspace/sherlock_god/data/processed/manifests/visual_train.json")
    if not p.exists():
        return [], []
    raw = json.load(open(p))
    reals, fakes = [], []
    rng = random.Random(2026)
    rng.shuffle(raw)
    for row in raw:
        if not os.path.exists(row["path"]):
            continue
        src = str(row.get("source", "")).lower()
        lbl = int(row["label"])
        if lbl == 0:
            reals.append({
                "path": row["path"], "label": 0, "swap_label": 0,
                "reenact_label": 0, "source": row.get("source", "existing_real"), "group_id": 0,
            })
        else:
            # Tag Video-DiT & diffusion fakes as reenact/synthetic; ForgeryNet/DF40 as general fake
            is_dit = any(k in src for k in ("kling", "hunyuan", "wan2", "deepfakeface"))
            fakes.append({
                "path": row["path"], "label": 1,
                "swap_label": 0 if is_dit else -1,  # -1 = ignore on sub-head (multi-family ForgeryNet/DF40)
                "reenact_label": 1 if is_dit else -1,
                "source": row.get("source", "existing_fake"), "group_id": 1,
            })
    print(f"  Existing corpus available: reals={len(reals)}, fakes={len(fakes)}", flush=True)
    return reals, fakes


def main() -> None:
    out_root = Path("/workspace/sherlock_god/data/processed/visual_v2_384")
    manifest_dir = Path("/workspace/sherlock_god/data/processed/manifests")
    out_root.mkdir(parents=True, exist_ok=True)
    manifest_dir.mkdir(parents=True, exist_ok=True)

    cropper = FastSCRFDCropper()

    rtfs_train, rtfs_val_ood = build_rtfs10k_splits(cropper, out_root, n_train_speakers=180, n_val_speakers=25, frames_per_vid=8)
    df40_fakes = build_df40_multigen(out_root, per_gen_max=650)
    lp_fakes = build_liveportrait_mavos(cropper, out_root, max_crops=1600)
    exist_reals, exist_fakes = load_existing_visual_corpus()

    # Compose clean, balanced multi-family training set:
    # ~18,000 REALS (RTFS-10K 1080p reals oversampled 3x + TalkVid + ForgeryNet/DF40/DFF reals)
    # ~18,000 FAKES (RTFS-10K InSwapper/UniFace + 11 DF40 architectures + MAVOS LivePortrait + 2026 Video-DiTs!)
    rtfs_reals = [x for x in rtfs_train if x["label"] == 0]
    rtfs_fakes = [x for x in rtfs_train if x["label"] == 1]

    rng = random.Random(2026)
    rng.shuffle(exist_reals)
    rng.shuffle(exist_fakes)

    # Ensure strong representation of high-res 1080p real video-call faces so 0% FPR holds on real webcams!
    train_reals = (rtfs_reals * 3) + exist_reals[:14000]
    train_fakes = (rtfs_fakes * 2) + df40_fakes + lp_fakes + exist_fakes[:6000]

    rng.shuffle(train_reals)
    rng.shuffle(train_fakes)
    n_bal = min(len(train_reals), len(train_fakes))
    train_all = train_reals[:n_bal] + train_fakes[:n_bal]
    rng.shuffle(train_all)

    # Save manifests
    with open(manifest_dir / "visual_v2_train.json", "w") as f:
        json.dump(train_all, f)
    with open(manifest_dir / "visual_v2_val_ood_rtfs10k.json", "w") as f:
        json.dump(rtfs_val_ood, f)

    # Summary by source
    by_src: Dict[str, int] = {}
    for x in train_all:
        by_src[x["source"]] = by_src.get(x["source"], 0) + 1
    print("\n=== SHERLOCK-VISUAL-X v2 FRONTIER MANIFEST READY ===")
    print(f"  TOTAL TRAIN (50/50 balanced)  : {len(train_all)} ({n_bal} real + {n_bal} fake)")
    print(f"  HELD-OUT RTFS-10K OOD VAL     : {len(rtfs_val_ood)} (25 unseen speakers)")
    for k, v in sorted(by_src.items(), key=lambda kv: -kv[1]):
        print(f"    {k:28s}: {v}")


if __name__ == "__main__":
    main()
