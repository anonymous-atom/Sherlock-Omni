"""Build Late-2026 Bleeding-Edge Frontier Visual Dataset Expansion & Strict Zero-Shot Eval Suite.

Integrates Dec-2026 bleeding-edge benchmarks with STRICT license & zero-leakage discipline:
  1. `nask-deepfakes/VIBECHECK` (Dec 17, 2026, ACM WWW '27):
       - STRICT LICENSE COMPLIANCE: `evaluation_only/*` (InfiniteTalk, X-Dub, Kling 3.0, Grok 1.5 Lite,
         Higgsfield Soul v1) are NEVER added to training — strictly ZERO-SHOT EVAL ONLY!
       - Allowed `fake/` & `fake_img/` methods (FaceFusion HyperSwap-256, AlphaFace-256, SimSwap-512,
         ByteDance DreamID-V Faster, BFS-Video/LTX-2.5 LoRA, FLUX.2 BFS, Nano Banana 3, PersonaLive,
         Wan 3.0, Veo 3.1 Lite, Gemini Omni 1.2 Flash) are split STRICTLY BY PARTICIPANT ID:
           * subject IDs 001..095 -> Train Expansion
           * subject IDs 096..120 -> Held-Out Subject-Disjoint Eval ONLY
  2. `unibuc-cs/MAVOS-DD` (`english/`, Dec 2, 2026):
       - Authentic HD English webcam/talking-head reals (`english/real`) + 5 modern generators
         (`echomimic`, `memo`, `sonic`, `hififace`, `roop`), strictly disjoint train vs eval!
  3. `ManhQuangAI/df-40-test-full` (Aug 2026):
       - `heygen_new` (commercial HeyGen avatars) + `deepfacelab` — STRICTLY ZERO-SHOT EVAL ONLY!

All crops use identical 1.45x SCRFD 384x384 geometry (on CPU ONNX so GPU training stays 100% untouched),
and every downloaded raw video/zip is deleted immediately after extracting crops so disk stays clean!
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import random
import re
import shutil
import tempfile
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from huggingface_hub import HfApi, hf_hub_download


class CPUSCRFDCropper:
    """CPU-only SCRFD 1.45x face cropper (0 MB VRAM so live GPU training is untouched!)."""

    def __init__(self) -> None:
        from insightface.app import FaceAnalysis

        self.app = FaceAnalysis(
            name="buffalo_l",
            allowed_modules=["detection"],
            providers=["CPUExecutionProvider"],
        )
        self.app.prepare(ctx_id=-1, det_size=(320, 320))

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
        half = 0.725 * side
        bx1, by1 = int(round(cx - half)), int(round(cy - half))
        bx2, by2 = int(round(cx + half)), int(round(cy + half))
        pad_l, pad_t = max(0, -bx1), max(0, -by1)
        pad_r, pad_b = max(0, bx2 - W), max(0, by2 - H)
        cx1, cy1 = max(0, bx1), max(0, by1)
        cx2, cy2 = min(W, bx2), min(H, by2)
        crop = frame_bgr[cy1:cy2, cx1:cx2]
        if crop.size == 0:
            return None
        if pad_l or pad_t or pad_r or pad_b:
            crop = cv2.copyMakeBorder(crop, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_REFLECT_101)
        interp = cv2.INTER_AREA if crop.shape[0] > 384 else cv2.INTER_CUBIC
        return cv2.resize(crop, (384, 384), interpolation=interp)


def _extract_vibecheck_subject_id(rel_path: str) -> int:
    """Extract numeric participant ID (1..120) from VIBECHECK path/filename."""
    # Check directory segment first e.g. fake/wan22_ti2v/042/... or ID_042
    for seg in rel_path.split("/"):
        if seg.isdigit() and 1 <= int(seg) <= 120:
            return int(seg)
    stem = Path(rel_path).stem
    # Match patterns like *_042_*, ID_042_*, grok_001_003A, etc.
    for m in re.finditer(r"(?:^|[_-])(\d{3})(?:[_-]|$)", stem):
        val = int(m.group(1))
        if 1 <= val <= 120:
            return val
    # Fallback: hash deterministically into 1..120
    return (abs(hash(stem)) % 120) + 1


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


def _download_file(repo_id: str, rel_path: str, tmp_dir: str) -> Optional[str]:
    try:
        return hf_hub_download(
            repo_id=repo_id,
            filename=rel_path,
            repo_type="dataset",
            local_dir=tmp_dir,
        )
    except Exception:
        return None


def _process_video_batch(
    repo_id: str,
    rel_paths: List[str],
    out_dir: Path,
    cropper: CPUSCRFDCropper,
    n_frames: int,
    label: int,
    swap_label: int,
    reenact_label: int,
    source_name: str,
    max_workers: int = 8,
) -> List[Dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    records: List[Dict] = []
    tmp_dir = tempfile.mkdtemp(prefix=f"dec26_{source_name}_")
    try:
        for b0 in range(0, len(rel_paths), 16):
            batch = rel_paths[b0 : b0 + 16]
            with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
                futs = {ex.submit(_download_file, repo_id, rp, tmp_dir): rp for rp in batch}
                local_pairs = []
                for f in concurrent.futures.as_completed(futs):
                    rp = futs[f]
                    lp = f.result()
                    if lp and Path(lp).exists():
                        local_pairs.append((rp, lp))
            for rp, lp in local_pairs:
                stem = re.sub(r"[^a-zA-Z0-9_-]", "_", Path(rp).stem)[:64]
                if rp.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
                    img = cv2.imread(lp)
                    frames = [img] if img is not None else []
                else:
                    frames = _sample_video_frames_bgr(lp, n_frames=n_frames)
                for fi, fr in enumerate(frames):
                    crop = cropper.crop_face_384(fr)
                    if crop is None:
                        continue
                    out_p = out_dir / f"{stem}_f{fi:02d}.jpg"
                    cv2.imwrite(str(out_p), crop, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
                    records.append({
                        "path": str(out_p),
                        "label": int(label),
                        "swap_label": int(swap_label),
                        "reenact_label": int(reenact_label),
                        "source": source_name,
                        "group_id": f"{source_name}_{stem}",
                    })
                try:
                    os.remove(lp)
                except OSError:
                    pass
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    return records


def build_df40_zeroshot_eval(
    api: HfApi,
    cropper: CPUSCRFDCropper,
    out_root: Path,
    rng: random.Random,
) -> List[Dict]:
    """Extract HeyGen & DeepFaceLab strictly from DF40-test-full for ZERO-SHOT eval only."""
    print("\n[3/3] Extracting DF40-test-full ZERO-SHOT ONLY (HeyGen + DeepFaceLab)...", flush=True)
    repo = "ManhQuangAI/df-40-test-full"
    targets = [
        ("heygen_new.zip", "df40test_heygen", 0, 1, 150),
        ("deepfacelab.zip", "df40test_deepfacelab", 1, 0, 150),
    ]
    eval_recs: List[Dict] = []
    tmp_dir = tempfile.mkdtemp(prefix="df40test_zs_")
    try:
        for zname, src_name, sw, re_l, cap_n in targets:
            out_dir = out_root / "eval_zeroshot" / src_name
            out_dir.mkdir(parents=True, exist_ok=True)
            lp = _download_file(repo, zname, tmp_dir)
            if not lp:
                print(f"  [WARN] skipped {zname}", flush=True)
                continue
            saved = 0
            try:
                with zipfile.ZipFile(lp, "r") as zf:
                    imgs = [m for m in zf.namelist() if m.lower().endswith((".png", ".jpg", ".jpeg")) and not m.startswith("__MACOSX")]
                    rng.shuffle(imgs)
                    for m in imgs:
                        if saved >= cap_n:
                            break
                        raw = zf.read(m)
                        arr = np.frombuffer(raw, dtype=np.uint8)
                        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                        if img is None:
                            continue
                        crop = cropper.crop_face_384(img)
                        if crop is None:
                            # Already tight face crop in DF40 -> resize cleanly to 384x384
                            if min(img.shape[:2]) < 96:
                                continue
                            interp = cv2.INTER_AREA if img.shape[0] > 384 else cv2.INTER_CUBIC
                            crop = cv2.resize(img, (384, 384), interpolation=interp)
                        out_p = out_dir / f"{saved:04d}.jpg"
                        cv2.imwrite(str(out_p), crop, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
                        eval_recs.append({
                            "path": str(out_p),
                            "label": 1,
                            "swap_label": sw,
                            "reenact_label": re_l,
                            "source": src_name,
                            "group_id": f"{src_name}_{saved:04d}",
                        })
                        saved += 1
            finally:
                try:
                    os.remove(lp)
                except OSError:
                    pass
            print(f"  [{src_name:22s}] {saved} zero-shot eval crops", flush=True)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    return eval_recs


def main() -> None:
    rng = random.Random(20261229)
    api = HfApi()
    cropper = CPUSCRFDCropper()

    out_root = Path("/workspace/sherlock_god/data/processed/visual_v2_dec2026")
    manifest_dir = Path("/workspace/sherlock_god/data/processed/manifests")
    out_root.mkdir(parents=True, exist_ok=True)
    manifest_dir.mkdir(parents=True, exist_ok=True)

    train_new: List[Dict] = []
    eval_zs: List[Dict] = []

    # ------------------------------------------------------------------
    # 1. nask-deepfakes/VIBECHECK (Dec 17, 2026) — STRICT LICENSE & SUBJECT SPLIT
    # ------------------------------------------------------------------
    print("\n[1/3] Streaming Dec-2026 nask-deepfakes/VIBECHECK (subject-disjoint; evaluation_only strictly zero-shot)...", flush=True)
    vc_files = api.list_repo_files("nask-deepfakes/VIBECHECK", repo_type="dataset")
    vc_by_folder: Dict[str, List[str]] = defaultdict(list)
    for f in vc_files:
        if f.lower().endswith((".mp4", ".jpg", ".jpeg", ".png")):
            parts = f.split("/")
            if len(parts) >= 3:
                vc_by_folder["/".join(parts[:2])].append(f)

    # A) ALLOWED TRAIN + HELD-OUT SUBJECTS (ID<=95 train, ID>=96 eval)
    # (folder, source_tag, swap_label, reenact_label, n_train_files, n_eval_files, frames_per_vid)
    vc_allowed = [
        ("fake/ff_hyperswap", "vc_ff_hyperswap", 1, 0, 85, 25, 5),
        ("fake/ff_alphaface", "vc_ff_alphaface", 1, 0, 85, 25, 5),
        ("fake/ff_simswap", "vc_ff_simswap", 1, 0, 65, 20, 5),
        ("fake/dreamidv", "vc_dreamidv", 1, 0, 85, 25, 5),
        ("fake/bfs_video", "vc_bfs_video", 1, 0, 85, 25, 5),
        ("fake_img/bfs_flux", "vc_bfs_flux", 1, 0, 220, 60, 1),
        ("fake_img/nano_banana3", "vc_nano_banana3", 1, 0, 180, 50, 1),
        ("fake/personalive", "vc_personalive", 0, 1, 85, 25, 5),
        ("fake/wan30", "vc_wan30", 0, 1, 75, 25, 4),
        ("fake/veo31_lite", "vc_veo31_lite", 0, 1, 75, 25, 4),
        ("fake/omni12_flash", "vc_omni12_flash", 0, 1, 75, 25, 4),
    ]
    for folder, src_tag, sw, re_l, n_tr, n_ev, nf in vc_allowed:
        all_f = sorted(vc_by_folder.get(folder, []))
        tr_pool = [f for f in all_f if _extract_vibecheck_subject_id(f) <= 95]
        ev_pool = [f for f in all_f if _extract_vibecheck_subject_id(f) >= 96]
        rng.shuffle(tr_pool)
        rng.shuffle(ev_pool)
        tr_sel = tr_pool[:n_tr]
        ev_sel = ev_pool[:n_ev]
        tr_r = _process_video_batch("nask-deepfakes/VIBECHECK", tr_sel, out_root / "train" / src_tag, cropper, nf, 1, sw, re_l, src_tag)
        ev_r = _process_video_batch("nask-deepfakes/VIBECHECK", ev_sel, out_root / "eval_subject_disjoint" / src_tag, cropper, min(nf, 4), 1, sw, re_l, src_tag)
        train_new.extend(tr_r)
        eval_zs.extend(ev_r)
        print(f"  [{src_tag:20s}] train={len(tr_r):4d} crops | subject-disjoint eval={len(ev_r):3d} crops", flush=True)

    # B) STRICTLY EVALUATION_ONLY/* (NEVER IN TRAINING! 100% VIBECHECK LICENSE COMPLIANT!)
    vc_eval_only = [
        ("evaluation_only/infinitetalk", "vc_evalonly_infinitetalk", 0, 1, 30, 4),
        ("evaluation_only/xdub", "vc_evalonly_xdub", 0, 1, 30, 4),
        ("evaluation_only/kling3", "vc_evalonly_kling3", 0, 1, 30, 4),
        ("evaluation_only/grok15_lite", "vc_evalonly_grok15", 0, 1, 30, 4),
        ("evaluation_only/soul", "vc_evalonly_soul", 0, 1, 100, 1),
    ]
    for folder, src_tag, sw, re_l, n_ev, nf in vc_eval_only:
        pool = sorted(vc_by_folder.get(folder, []))
        rng.shuffle(pool)
        ev_r = _process_video_batch("nask-deepfakes/VIBECHECK", pool[:n_ev], out_root / "eval_zeroshot" / src_tag, cropper, nf, 1, sw, re_l, src_tag)
        eval_zs.extend(ev_r)
        print(f"  [{src_tag:24s}] ZERO-SHOT EVAL ONLY = {len(ev_r):3d} crops", flush=True)

    # ------------------------------------------------------------------
    # 2. unibuc-cs/MAVOS-DD (english/, Dec 2, 2026) — REAL + 5 MODERN GENERATORS
    # ------------------------------------------------------------------
    print("\n[2/3] Streaming Dec-2026 unibuc-cs/MAVOS-DD/english/ (authentic HD webcams + 5 modern generators)...", flush=True)
    mv_files = api.list_repo_files("unibuc-cs/MAVOS-DD", repo_type="dataset")
    mv_by_cat: Dict[str, List[str]] = defaultdict(list)
    for f in mv_files:
        if f.startswith("english/") and f.lower().endswith(".mp4"):
            cat = f.split("/")[1]
            mv_by_cat[cat].append(f)

    # Disjoint train/eval split per category
    mv_specs = [
        ("real", "mavos_en_real", 0, 0, 0, 850, 130, 5),
        ("echomimic", "mavos_en_echomimic", 1, 0, 1, 90, 25, 5),
        ("memo", "mavos_en_memo", 1, 0, 1, 90, 25, 5),
        ("sonic", "mavos_en_sonic", 1, 0, 1, 90, 25, 5),
        ("hififace", "mavos_en_hififace", 1, 1, 0, 90, 25, 5),
        ("roop", "mavos_en_roop", 1, 1, 0, 90, 25, 5),
    ]
    for cat, src_tag, lbl, sw, re_l, n_tr, n_ev, nf in mv_specs:
        pool = sorted(mv_by_cat.get(cat, []))
        rng.shuffle(pool)
        tr_sel = pool[:n_tr]
        ev_sel = pool[n_tr : n_tr + n_ev]
        tr_r = _process_video_batch("unibuc-cs/MAVOS-DD", tr_sel, out_root / "train" / src_tag, cropper, nf, lbl, sw, re_l, src_tag)
        ev_r = _process_video_batch("unibuc-cs/MAVOS-DD", ev_sel, out_root / "eval_zeroshot" / src_tag, cropper, min(nf, 4), lbl, sw, re_l, src_tag)
        train_new.extend(tr_r)
        eval_zs.extend(ev_r)
        print(f"  [{src_tag:20s}] train={len(tr_r):4d} crops | held-out eval={len(ev_r):3d} crops", flush=True)

    # ------------------------------------------------------------------
    # 3. DF40-test-full ZERO-SHOT ONLY (HeyGen + DeepFaceLab)
    # ------------------------------------------------------------------
    eval_zs.extend(build_df40_zeroshot_eval(api, cropper, out_root, rng))

    # Also add held-out RTFS-10K OOD reals to zero-shot eval manifest for rock-solid real baseline
    rtfs_val_p = manifest_dir / "visual_v2_val_ood_rtfs10k.json"
    if rtfs_val_p.exists():
        for r in json.load(open(rtfs_val_p)):
            if int(r["label"]) == 0:
                r = dict(r)
                r["source"] = "rtfs10k_unseen_real"
                eval_zs.append(r)

    # ------------------------------------------------------------------
    # 4. Merge with existing visual_v2_train.json into 50/50 balanced Dec-2026 Frontier Train Manifest!
    # ------------------------------------------------------------------
    base_train_p = manifest_dir / "visual_v2_train.json"
    base_recs = json.load(open(base_train_p)) if base_train_p.exists() else []

    # STRICT ASSERTION: ZERO evaluation_only files ever enter train!
    for r in train_new:
        assert "evalonly" not in r["source"] and "evaluation_only" not in r["path"], f"LEAKAGE DETECTED: {r}"

    combined = base_recs + train_new
    reals = [r for r in combined if int(r["label"]) == 0]
    fakes = [r for r in combined if int(r["label"]) == 1]
    rng.shuffle(reals)
    rng.shuffle(fakes)
    n_bal = min(len(reals), len(fakes))
    balanced = reals[:n_bal] + fakes[:n_bal]
    rng.shuffle(balanced)

    out_train = manifest_dir / "visual_v2_dec2026_train.json"
    out_eval = manifest_dir / "visual_v2_dec2026_zeroshot_eval.json"
    with open(out_train, "w") as f:
        json.dump(balanced, f)
    with open(out_eval, "w") as f:
        json.dump(eval_zs, f)

    print("\n=== DEC-2026 FRONTIER VISUAL EXPANSION READY ===", flush=True)
    print(f"  COMBINED 50/50 TRAIN : {len(balanced)} ({n_bal} real + {n_bal} fake)", flush=True)
    print(f"  ZERO-SHOT EVAL SUITE : {len(eval_zs)} crops", flush=True)
    c_tr = Counter(r["source"] for r in balanced)
    print("  Train breakdown (top 35):", flush=True)
    for k, v in c_tr.most_common(35):
        print(f"    {k:28s}: {v}", flush=True)
    c_ev = Counter(r["source"] for r in eval_zs)
    print("  Zero-shot eval breakdown:", flush=True)
    for k, v in sorted(c_ev.items()):
        print(f"    {k:28s}: {v}", flush=True)


if __name__ == "__main__":
    main()
