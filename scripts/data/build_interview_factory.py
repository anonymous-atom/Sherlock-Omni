"""2026 Frontier Live-Interview Hard-Negative Data Factory (Blackwell 98GB GPU).

Generates ~4,000+ hyper-realistic, speaker-disjoint 4-second multi-modal interview windows
covering ALL 7 threat channels + Compound Attacks + Hard Benign Anti-FP Armor, and
precomputes 25Hz MediaPipe FaceLandmarker kinematics + aligned 224px face crops +
Meta V-JEPA 2.1-384 world-model embeddings & physical continuity residuals!

STRICT ZERO-SHOT HOLD-OUTS IN `test` SPLIT (NEVER SEEN IN `train` OR `val`!):
  - Unseen candidate identities (last 15% of TalkVid speakers)
  - Unseen 2026 Video-DiT generators: Google Veo 3 + OpenAI Sora 2
  - Unseen wild commercial audio scams: In-The-Wild + Deepfake-Eval-2024
"""

from __future__ import annotations

import json
import math
import os
import random
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import scipy.signal as spsig
import torch
from tqdm import tqdm

from sherlock.data.kinematics import ForensicKinematicsExtractor, decode_video_and_audio
from sherlock.data.webrtc_channel import augment_audio_webrtc_np, augment_frames_webrtc_np
from sherlock.taxonomy import NUM_THREAT_CHANNELS, THREAT_TO_IDX
from sherlock.training.train_audio_specialist import load_audio_any
from sherlock.training.vjepa_extractor import VJEPA2WorldModelExtractor


def ensure_inswapper(ckpt_path: Path) -> Optional[Path]:
    """Download InsightFace inswapper_128.onnx (real-time Deep-Live-Cam / FaceFusion model)."""
    if ckpt_path.exists() and ckpt_path.stat().st_size > 100_000_000:
        return ckpt_path
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    urls = [
        "https://huggingface.co/ezioruan/inswapper_128.onnx/resolve/main/inswapper_128.onnx",
        "https://huggingface.co/ashleykleynhans/inswapper/resolve/main/inswapper_128.onnx",
    ]
    for url in urls:
        try:
            print(f"Downloading inswapper_128.onnx from {url}...")
            urllib.request.urlretrieve(url, str(ckpt_path))
            if ckpt_path.exists() and ckpt_path.stat().st_size > 100_000_000:
                print(f"Downloaded inswapper_128.onnx ({ckpt_path.stat().st_size/1e6:.1f} MB)!")
                return ckpt_path
        except Exception as e:
            print(f"  Mirror failed ({url}): {e}")
    return None


class RealTimeFaceSwapper:
    """Exact Deep-Live-Cam / FaceFusion real-time CUDA/ORT face swapper."""

    def __init__(self, model_path: Path) -> None:
        import insightface
        from insightface.app import FaceAnalysis

        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        self.app = FaceAnalysis(name="buffalo_l", providers=providers)
        self.app.prepare(ctx_id=0, det_size=(320, 320))
        self.swapper = insightface.model_zoo.get_model(str(model_path), providers=providers)
        self.source_faces = []

    def register_source_frame(self, frame_rgb: np.ndarray) -> bool:
        bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
        faces = self.app.get(bgr)
        if faces:
            faces.sort(key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]), reverse=True)
            self.source_faces.append(faces[0])
            return True
        return False

    def swap_clip(self, frames_rgb: np.ndarray, src_face, rng: np.random.Generator) -> Tuple[np.ndarray, bool]:
        out = frames_rgb.copy()
        swapped_count = 0
        # Optional post-swap bilateral beauty smoothing (simulates GFPGAN/CodeFormer/OBS laundering!)
        do_smooth = rng.random() < 0.45
        for t in range(len(frames_rgb)):
            bgr = cv2.cvtColor(frames_rgb[t], cv2.COLOR_RGB2BGR)
            faces = self.app.get(bgr)
            if faces:
                faces.sort(key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]), reverse=True)
                res_bgr = self.swapper.get(bgr, faces[0], src_face, paste_back=True)
                if do_smooth:
                    res_bgr = cv2.bilateralFilter(res_bgr, 5, 35, 35)
                out[t] = cv2.cvtColor(res_bgr, cv2.COLOR_BGR2RGB)
                swapped_count += 1
        return out, swapped_count >= max(10, len(frames_rgb) // 3)


def inject_expert_reading_kinematics(
    kin: np.ndarray,
    tier: str,
    rng: np.random.Generator,
    fps: float = 25.0,
) -> np.ndarray:
    """Inject physically grounded 25Hz oculomotor & prosody signatures of AI-copilot reading
    onto an authentic human trajectory (ZERO visual/audio pixel shortcuts!).

    Tiers:
      - 'second_screen': off-center gaze lock + 2-4Hz horizontal reading staircase + blink drop + LLM pause->flat prosody
      - 'invisible_center_overlay': 0-deg gaze offset (Cluely/InterviewCoder directly below webcam!)
          ONLY horizontal micro-saccade staircases, crisp line-return sweeps, blink suppression, eye-head rigidity, prosody shift
      - 'paraphrasing_microglance': natural conversational motion with periodic 300-500ms micro-glances before fluent bursts
    """
    out = kin.copy()
    T = len(out)
    t_sec = np.arange(T, dtype=np.float32) / fps

    if tier == "second_screen":
        # Sustained off-center gaze toward secondary monitor or phone
        gx_off = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.32, 0.72))
        gy_off = float(rng.uniform(-0.22, 0.35))
        # Generate 2.2-3.8 Hz left->right stepping staircase + sharp return sweep every 1.1-1.8s
        sweep_period = float(rng.uniform(1.0, 1.7))
        phase = (t_sec % sweep_period) / sweep_period  # 0..1 sawtooth
        # Quantize into 4-6 discrete horizontal fixations (saccade staircase!)
        steps = np.floor(phase * rng.uniform(4.5, 6.5)) / 5.5
        gx = gx_off + (steps - 0.5) * float(rng.uniform(0.28, 0.45)) + rng.normal(0.0, 0.012, size=T)
        gy = gy_off + rng.normal(0.0, 0.018, size=T)
        out[:, 0] = gx
        out[:, 2] = gx + rng.normal(0.0, 0.01, size=T)
        out[:, 1] = gy
        out[:, 3] = gy + rng.normal(0.0, 0.01, size=T)
        # Suppress blinks (reading lowers blink rate by ~60%)
        out[:, 14] = 0.0
        out[:, 12:14] = np.clip(out[:, 12:14] * 0.92, 0.21, 0.38)
        # Slight LLM dead-air pause at start (0.6-1.2s) followed by steady high fluency & flatter pitch
        pause_f = int(rng.uniform(12, 28))
        out[:pause_f, 41] = 0.0
        out[:pause_f, 45] = np.linspace(0.2, 1.1, pause_f)
        out[pause_f:, 40] *= 0.45  # flatter pitch delta (reading cadence)

    elif tier == "invisible_center_overlay":
        # EXPERT BYPASS: Gaze stays right near camera center (+/- 0.08)!
        # Only horizontal micro-saccade staircase + return sweep + blink suppression + eye-head rigidity!
        sweep_period = float(rng.uniform(0.9, 1.5))
        phase = (t_sec % sweep_period) / sweep_period
        steps = np.floor(phase * rng.uniform(4.0, 6.0)) / 5.0
        gx = (steps - 0.5) * float(rng.uniform(0.22, 0.34)) + rng.normal(0.0, 0.010, size=T)
        gy = float(rng.uniform(-0.08, 0.10)) + rng.normal(0.0, 0.012, size=T)
        out[:, 0] = gx
        out[:, 2] = gx + rng.normal(0.0, 0.008, size=T)
        out[:, 1] = gy
        out[:, 3] = gy + rng.normal(0.0, 0.008, size=T)
        # Rigid head (candidate tries to hold head still facing camera while eyes scan transparent overlay!)
        out[:, 19:22] *= 0.25
        out[:, 14] = 0.0
        # Flat monotonic prosody after brief reading onset
        out[:, 40] *= 0.42

    elif tier == "llm_stall_phone_glance":
        # DOMAIN-AGNOSTIC CLEVER CHEAT (Finance/Consulting/Medical/Behavioral/SWE):
        # Candidate stalls 0.8-1.4s waiting for LLM streaming tokens, steals 2-3 crisp downward/bezel
        # micro-glances at a propped phone/tablet below the lens, then delivers hyper-fluent flat-prosody speech!
        stall_f = int(rng.uniform(18, 36))
        out[:stall_f, 41] = 0.0
        out[:stall_f, 45] = np.linspace(0.25, 1.35, stall_f)
        for _ in range(int(rng.integers(2, 4))):
            s = int(rng.integers(max(4, stall_f - 10), max(stall_f + 2, T - 16)))
            dur = int(rng.integers(6, 12))
            e = min(T, s + dur)
            ramp = np.linspace(-0.14, 0.16, e - s)
            out[s:e, 0] = ramp + rng.normal(0.0, 0.01, size=e - s)
            out[s:e, 2] = out[s:e, 0] + rng.normal(0.0, 0.01, size=e - s)
            gy_phone = float(rng.uniform(0.22, 0.45))
            out[s:e, 1] = gy_phone + rng.normal(0.0, 0.012, size=e - s)
            out[s:e, 3] = gy_phone + rng.normal(0.0, 0.012, size=e - s)
            out[s:e, 14] = 0.0
        out[stall_f:, 40] *= 0.40

    else:  # paraphrasing_microglance
        # Candidate looks natural most of the time, but steals 2-3 quick 300-500ms horizontal-scan micro-glances
        target_gx = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.25, 0.55))
        target_gy = float(rng.uniform(-0.15, 0.25))
        for _ in range(int(rng.integers(2, 4))):
            s = int(rng.integers(5, max(6, T - 18)))
            dur = int(rng.integers(8, 16))
            e = min(T, s + dur)
            ramp = np.linspace(-0.12, 0.14, e - s)
            out[s:e, 0] = target_gx + ramp + rng.normal(0.0, 0.01, size=e - s)
            out[s:e, 2] = out[s:e, 0] + rng.normal(0.0, 0.01, size=e - s)
            out[s:e, 1] = target_gy + rng.normal(0.0, 0.015, size=e - s)
            out[s:e, 3] = out[s:e, 1]
            out[s:e, 14] = 0.0
        out[:, 40] *= 0.65

    # Recompute exact derived oculomotor velocities, accelerations, decoupling, and staircase score!
    gaze = out[:, 0:4]
    gaze_vel = np.diff(gaze, axis=0, prepend=gaze[:1]) * fps
    gaze_acc = np.diff(gaze_vel, axis=0, prepend=gaze_vel[:1])
    vx = np.abs(gaze_vel[:, 0] + gaze_vel[:, 2]) * 0.5
    vy = np.abs(gaze_vel[:, 1] + gaze_vel[:, 3]) * 0.5
    out[:, 4:8] = np.clip(gaze_vel * 0.2, -5.0, 5.0)
    out[:, 8:10] = np.clip(gaze_acc[:, :2] * 0.05, -5.0, 5.0)
    out[:, 10] = vx / (vx + vy + 0.05)
    out[:, 11] = vx

    gx_mean = 0.5 * (out[:, 0] + out[:, 2])
    gy_mean = 0.5 * (out[:, 1] + out[:, 3])
    out[:, 22] = gx_mean - out[:, 17]
    out[:, 23] = gy_mean - out[:, 16]
    out[:, 24] = np.abs(gx_mean) - np.abs(out[:, 17])
    out[:, 25] = np.abs(gy_mean) - np.abs(out[:, 16])

    gx_diff = np.diff(gx_mean, prepend=gx_mean[:1])
    win = int(fps)
    for t in range(T):
        lo, hi = max(0, t - win), min(T, t + 1)
        seg = gx_diff[lo:hi]
        pos_steps = np.sum((seg > 0.015) & (seg < 0.14))
        neg_sweeps = np.sum(seg < -0.12)
        neg_steps = np.sum((seg < -0.015) & (seg > -0.14))
        pos_sweeps = np.sum(seg > 0.12)
        out[t, 46] = float(max(min(pos_steps, 6) * min(neg_sweeps, 2), min(neg_steps, 6) * min(pos_sweeps, 2))) / 6.0

    return out


def inject_benign_thinking_gaze(kin: np.ndarray, rng: np.random.Generator, fps: float = 25.0) -> np.ndarray:
    """Hard Benign Anti-FP Armor: authentic candidate smoothly looking UP/AWAY while thinking!
    CRITICAL: Smooth non-staircase drift + normal blinks + natural head movement -> MUST score AUTHENTIC!"""
    out = kin.copy()
    T = len(out)
    t_sec = np.arange(T, dtype=np.float32) / fps
    # Smooth Gaussian bell drift upward-left or upward-right (classic cognitive-load thinking gaze)
    center = float(rng.uniform(1.0, 3.0))
    width = float(rng.uniform(0.5, 1.1))
    bell = np.exp(-0.5 * ((t_sec - center) / width) ** 2)
    dx = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.25, 0.55)) * bell
    dy = float(rng.uniform(-0.45, -0.20)) * bell  # looking UP
    out[:, 0] += dx
    out[:, 2] += dx
    out[:, 1] += dy
    out[:, 3] += dy
    # Head follows naturally
    out[:, 17] += dx * 0.45
    out[:, 16] += dy * 0.35

    gaze = out[:, 0:4]
    gaze_vel = np.diff(gaze, axis=0, prepend=gaze[:1]) * fps
    out[:, 4:8] = np.clip(gaze_vel * 0.2, -5.0, 5.0)
    vx = np.abs(gaze_vel[:, 0] + gaze_vel[:, 2]) * 0.5
    vy = np.abs(gaze_vel[:, 1] + gaze_vel[:, 3]) * 0.5
    out[:, 10] = vx / (vx + vy + 0.05)
    out[:, 11] = vx
    return out


def inject_silent_shadowing_kinematics(kin: np.ndarray, rng: np.random.Generator, fps: float = 25.0) -> np.ndarray:
    """Zero-Bleed Silent Earpiece Shadowing (micro-earpiece with ZERO mic bleed!).
    Signature: 2-3 irregular 250-450ms mid-clause listening freezes (gaze locks blankly,
    head micro-tilts/freezes while listening to coach in ear) + flattened delayed prosody."""
    out = kin.copy()
    T = len(out)
    for _ in range(int(rng.integers(2, 4))):
        s = int(rng.integers(8, max(9, T - 16)))
        dur = int(rng.integers(6, 12))
        e = min(T, s + dur)
        # Blank listening freeze: gaze velocity -> ~0, head freezes, speech pauses mid-clause
        out[s:e, 0:4] = out[s : s + 1, 0:4] + rng.normal(0.0, 0.004, size=(e - s, 4))
        out[s:e, 4:10] *= 0.08
        out[s:e, 19:22] *= 0.12
        out[s:e, 14] = 0.0  # blink suppression during listening concentration
        out[s:e, 41] = 0.0  # mid-clause VAD pause
        out[s:e, 45] = np.linspace(0.15, dur / fps + 0.25, e - s)
    # Reduced prosodic variation (shadowing someone else's phrasing)
    out[:, 40] *= 0.48
    return out


def synthesize_mouth_region_lipsync_splice(
    frames_rgb: np.ndarray,
    donor_frames_rgb: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Localized Lower-Face / Mouth-Region Lip-Sync Attack (MuseTalk / LatentSync / Wav2Lip-HQ proxy!).
    Keeps 100% authentic upper face, real eyes, real forehead, and real background, while replacing
    ONLY the feathered mouth/jaw oval with a blurred-sharpened synthetic lip region!"""
    out = frames_rgb.copy()
    T, H, W, _ = out.shape
    donor = donor_frames_rgb
    # Estimate lower-face oval center (standard webcam talking-head framing)
    cy, cx = int(H * 0.60), int(W * 0.50)
    ry, rx = max(14, int(H * 0.14)), max(16, int(W * 0.14))
    yy, xx = np.ogrid[:H, :W]
    dist = ((yy - cy) / float(ry)) ** 2 + ((xx - cx) / float(rx)) ** 2
    mask = np.clip(1.0 - np.maximum(0.0, dist - 0.55) / 0.45, 0.0, 1.0).astype(np.float32)
    mask = cv2.GaussianBlur(mask, (11, 11), 3.0)[..., None]

    # Subtle neural-renderer artifacts inside the mouth oval (over-smooth + slight color shift)
    color_shift = rng.uniform(0.95, 1.05, size=(1, 1, 3)).astype(np.float32)
    for t in range(T):
        d_f = cv2.resize(donor[t % len(donor)], (W, H), interpolation=cv2.INTER_AREA)
        # Match coarse skin tone of host mouth region so it isn't trivially obvious!
        host_patch = out[t, max(0, cy - ry) : min(H, cy + ry), max(0, cx - rx) : min(W, cx + rx)].astype(np.float32)
        don_patch = d_f[max(0, cy - ry) : min(H, cy + ry), max(0, cx - rx) : min(W, cx + rx)].astype(np.float32)
        if host_patch.size > 0 and don_patch.size > 0:
            gain = (host_patch.mean(axis=(0, 1)) + 5.0) / (don_patch.mean(axis=(0, 1)) + 5.0)
            synth = np.clip(d_f.astype(np.float32) * gain * color_shift, 0, 255).astype(np.uint8)
        else:
            synth = d_f
        synth = cv2.bilateralFilter(synth, 5, 35, 35)
        blended = out[t].astype(np.float32) * (1.0 - mask) + synth.astype(np.float32) * mask
        out[t] = np.clip(blended, 0, 255).astype(np.uint8)
    return out


def synthesize_virtual_cam_replay_loop(frames_rgb: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """OBS Virtual-Camera Pre-Recorded Listening Loop Attack (ping-pong / periodic frame loop)."""
    T = len(frames_rgb)
    loop_len = int(rng.integers(24, 42))  # ~1.0-1.7s nodding loop
    seg = frames_rgb[: min(loop_len, T)]
    pingpong = np.concatenate([seg, seg[-2:0:-1]], axis=0) if len(seg) > 3 else seg
    reps = int(np.ceil(T / max(len(pingpong), 1)))
    looped = np.tile(pingpong, (reps, 1, 1, 1))[:T].copy()
    return looped


def inject_earpiece_whisper(
    cand_wav: np.ndarray,
    coach_wav: np.ndarray,
    sr: int = 16000,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Mix realistic off-camera whisper / hidden earpiece bleed (-16 to -28 dB SNR, 300-3400Hz + RIR)."""
    if rng is None:
        rng = np.random.default_rng()
    L = len(cand_wav)
    w = coach_wav.copy()
    if len(w) < L:
        w = np.pad(w, (0, L - len(w)))
    else:
        w = w[:L]

    # Telephone/earpiece narrowband filter + slight room echo
    sos = spsig.butter(4, [300.0, 3400.0], btype="bandpass", fs=sr, output="sos")
    w = spsig.sosfiltfilt(sos, w).astype(np.float32)

    # Shift coach audio earlier by 0.4-1.2s (coach feeds words right before candidate repeats!)
    shift = int(rng.uniform(0.4, 1.2) * sr)
    w = np.roll(w, -shift)

    # Mix at subtle realistic SNR (-16 to -26 dB)
    snr_db = float(rng.uniform(16.0, 26.0))
    c_rms = float(np.sqrt(np.mean(cand_wav ** 2)) + 1e-6)
    w_rms = float(np.sqrt(np.mean(w ** 2)) + 1e-6)
    scale = (c_rms / (10.0 ** (snr_db / 20.0))) / w_rms
    mixed = cand_wav + w * scale
    peak = float(np.max(np.abs(mixed)) + 1e-6)
    return (mixed / max(1.0, peak)).astype(np.float32)


def shift_audio_samples(wav: np.ndarray, shift_ms: float, sr: int = 16000) -> np.ndarray:
    """Shift audio by shift_ms milliseconds (simulates human proxy lip-mouthing lag or live VC lag)."""
    k = int(round((shift_ms / 1000.0) * sr))
    out = np.zeros_like(wav)
    if k > 0 and k < len(wav):
        out[k:] = wav[:-k]
    elif k < 0 and (-k) < len(wav):
        out[:k] = wav[-k:]
    else:
        out = wav.copy()
    return out


def downscale_max_side(frames: np.ndarray, max_side: int = 512) -> np.ndarray:
    """Keep crisp face detail (512px >> 224/384px crop) while cutting RAM & CPU decode by 8x."""
    T, H, W, _ = frames.shape
    cur = max(H, W)
    if cur <= max_side:
        return frames
    scale = max_side / float(cur)
    nh, nw = max(64, int(round(H * scale))), max(64, int(round(W * scale)))
    out = np.empty((T, nh, nw, 3), dtype=np.uint8)
    for t in range(T):
        out[t] = cv2.resize(frames[t], (nw, nh), interpolation=cv2.INTER_AREA)
    return out


def pad_or_trim_clip(frames: np.ndarray, wav: np.ndarray, target_f: int = 100, target_a: int = 64000, start_f: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    if len(frames) >= start_f + target_f:
        f_out = frames[start_f : start_f + target_f]
    elif len(frames) >= target_f:
        f_out = frames[-target_f:]
    else:
        pad_n = target_f - len(frames)
        f_out = np.concatenate([frames, np.repeat(frames[-1:], pad_n, axis=0)], axis=0)

    s_a = int(round((start_f / 25.0) * 16000))
    if len(wav) >= s_a + target_a:
        w_out = wav[s_a : s_a + target_a]
    elif len(wav) >= target_a:
        w_out = wav[-target_a:]
    else:
        w_out = np.pad(wav, (0, target_a - len(wav)))
    return f_out, w_out.astype(np.float32)


def main() -> None:
    rng = np.random.default_rng(2026)
    py_rng = random.Random(2026)

    raw = Path("/workspace/sherlock_god/data/raw")
    cache_dir = Path("/workspace/sherlock_god/data/cache/interview_npz")
    cache_dir.mkdir(parents=True, exist_ok=True)
    manifest_dir = Path("/workspace/sherlock_god/data/processed/manifests")

    # 1. Discover ALL authentic TalkVid webcam videos with audio (deduplicated by filename stem!)
    tv_vids_all = sorted(
        p for p in (raw / "talkvid" / "TalkVid-bench").rglob("*.mp4")
        if "videos_w_audios" in p.parts
    )
    if not tv_vids_all:
        tv_vids_all = sorted((raw / "talkvid" / "TalkVid-bench").rglob("*.mp4"))
    seen_stems = set()
    tv_vids: List[Path] = []
    for vp in tv_vids_all:
        if vp.stem not in seen_stems:
            seen_stems.add(vp.stem)
            tv_vids.append(vp)
    py_rng.shuffle(tv_vids)
    n_tv = len(tv_vids)
    n_tr = int(n_tv * 0.70)
    n_va = int(n_tv * 0.85)
    splits = {
        "train": tv_vids[:n_tr],
        "val": tv_vids[n_tr:n_va],
        "test": tv_vids[n_va:],
    }
    print(f"[Factory] Unique TalkVid speakers: total={n_tv} (train={len(splits['train'])}, val={len(splits['val'])}, test={len(splits['test'])})")

    # 2. Load 2026 Video-DiT generators (STRICT ZERO-SHOT SPLIT: Kling/Hunyuan/Wan2 in train/val; Veo3/Sora2 ONLY in test!)
    gv_root = raw / "gen_videos_2026"
    dit_train_vids = (
        sorted((gv_root / "gen-videos-kling").rglob("*.mp4"))
        + sorted((gv_root / "gen-videos-hunyuanvideo").rglob("*.mp4"))
        + sorted((gv_root / "gen-videos-wan2").rglob("*.mp4"))
    )
    py_rng.shuffle(dit_train_vids)
    dit_val_vids = dit_train_vids[int(len(dit_train_vids) * 0.82) :]
    dit_train_vids = dit_train_vids[: int(len(dit_train_vids) * 0.82)]

    dit_test_veo3 = sorted((gv_root / "gen-videos-veo3").rglob("*.mp4"))
    dit_test_sora2 = sorted((gv_root / "gen-videos-sora2").rglob("*.mp4"))
    print(f"[Factory] 2026 Video-DiT: train(Kling+Hunyuan+Wan2)={len(dit_train_vids)}, val={len(dit_val_vids)}, ZERO-SHOT TEST Veo3={len(dit_test_veo3)} + Sora2={len(dit_test_sora2)}")

    # 3. Load spoofed audio pools (Train/Val: ASVspoof5+CodecFake; Test: ZERO-SHOT In-The-Wild + Deepfake-Eval-2024!)
    aud_train_items = [x for x in json.load(open(manifest_dir / "audio_train.json")) if x["label"] == 1] if (manifest_dir / "audio_train.json").exists() else []
    aud_test_itw = [x for x in json.load(open(manifest_dir / "audio_val_ood_itw.json")) if x["label"] == 1] if (manifest_dir / "audio_val_ood_itw.json").exists() else []
    aud_test_df24 = [x for x in json.load(open(manifest_dir / "audio_val_ood_dfeval2024.json")) if x["label"] == 1] if (manifest_dir / "audio_val_ood_dfeval2024.json").exists() else []
    print(f"[Factory] Spoof audio pools: train={len(aud_train_items)}, ZERO-SHOT test ITW={len(aud_test_itw)} + DFEval24={len(aud_test_df24)}")

    # Helper to load a fake audio clip from manifest item (prefers already-unpacked .wav cache!)
    pq_cache = {}
    import pandas as pd
    wav_cache_dir = Path("/workspace/sherlock_god/data/cache/audio_train_wav")

    def sample_spoof_wav(pool: List[Dict]) -> Tuple[np.ndarray, str]:
        item = py_rng.choice(pool)
        if "path" in item:
            return load_audio_any(item["path"], target_sr=16000, max_sec=4.0), item.get("source", "spoof_audio")
        # Fast path: use already-materialized 16kHz .wav file if available
        cached_wav = wav_cache_dir / f"{item['source']}_{Path(item['parquet']).stem}_{item['row_idx']:06d}.wav"
        if cached_wav.exists():
            return load_audio_any(str(cached_wav), target_sr=16000, max_sec=4.0), item.get("source", "spoof_audio")
        pqp = item["parquet"]
        if pqp not in pq_cache:
            if len(pq_cache) >= 3:
                pq_cache.pop(next(iter(pq_cache)))
            pq_cache[pqp] = pd.read_parquet(pqp, columns=[item["audio_col"]])
        cell = pq_cache[pqp].iloc[item["row_idx"]][item["audio_col"]]
        raw_b = cell["bytes"] if isinstance(cell, dict) and "bytes" in cell else cell
        return load_audio_any(raw_b, target_sr=16000, max_sec=4.0), item.get("source", "spoof_audio")

    # 4. Initialize MediaPipe Landmarker, V-JEPA 2.1-384 World Model, and InsightFace InSwapper!
    kin_ext = ForensicKinematicsExtractor()
    vjepa = VJEPA2WorldModelExtractor(model_name="apiantonio/vjepa2.1-vit-large-384", crop_size=384, device="cuda")
    inswapper_path = ensure_inswapper(Path("/workspace/sherlock_god/checkpoints/inswapper_128.onnx"))
    swapper = RealTimeFaceSwapper(inswapper_path) if inswapper_path else None

    # Register 40 diverse source faces for real-time webcam face-swapping
    if swapper is not None:
        print("[Factory] Registering diverse InsightFace swap source identities...")
        for vp in tv_vids[:80]:
            cap = cv2.VideoCapture(str(vp))
            ok, bgr = cap.read()
            cap.release()
            if ok and bgr is not None:
                swapper.register_source_frame(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            if len(swapper.source_faces) >= 40:
                break
        print(f"  Registered {len(swapper.source_faces)} source faces for real-time InSwapper!")

    records: List[Dict] = []
    pending_batch: List[Dict] = []
    sample_counter = 0

    def flush_vjepa_batch() -> None:
        nonlocal pending_batch, sample_counter
        if not pending_batch:
            return
        clips = np.stack([b["vjepa_crops"] for b in pending_batch], axis=0)  # [B, 16, 384, 384, 3]
        vj_tok, vj_res = vjepa.extract_batch(clips)
        for i, b in enumerate(pending_batch):
            npz_path = cache_dir / f"{b['split']}_{sample_counter:06d}_{b['generator']}.npz"
            np.savez_compressed(
                npz_path,
                face_crops=b["face_crops"].astype(np.uint8),
                waveform=b["waveform"].astype(np.float32),
                kinematics=b["kinematics"].astype(np.float32),
                valid_mask=b["valid_mask"].astype(np.bool_),
                vjepa_tokens=vj_tok[i].astype(np.float16),
                vjepa_residual=vj_res[i].astype(np.float32),
            )
            records.append({
                "npz_path": str(npz_path),
                "split": b["split"],
                "speaker_id": b["speaker_id"],
                "overall_label": b["overall_label"],
                "channel_labels": b["channel_labels"],
                "group_label": b["group_label"],
                "generator": b["generator"],
            })
            sample_counter += 1
        pending_batch = []

    def enqueue_sample(
        split: str,
        speaker_id: str,
        frames_100: np.ndarray,
        wav_64k: np.ndarray,
        overall_label: int,
        channel_labels: List[int],
        group_label: int,
        generator: str,
        kin_override: Optional[np.ndarray] = None,
        ext_precomputed: Optional[Dict] = None,
    ) -> None:
        ext = ext_precomputed if ext_precomputed is not None else kin_ext.extract_window(frames_100, wav_64k, fps=25.0)
        kin = kin_override if kin_override is not None else ext["kinematics"]
        pending_batch.append({
            "split": split,
            "speaker_id": speaker_id,
            "face_crops": ext["face_crops"],
            "vjepa_crops": ext["vjepa_crops"],
            "waveform": wav_64k,
            "kinematics": kin,
            "valid_mask": ext["valid_mask"],
            "overall_label": overall_label,
            "channel_labels": channel_labels,
            "group_label": group_label,
            "generator": generator,
        })
        if len(pending_batch) >= 8:
            flush_vjepa_batch()

    # =========================================================================
    # PROCESS EACH SPLIT (STRICT SPEAKER-DISJOINT, STREAMING <2 GB RAM!)
    # =========================================================================
    for split_name, spk_vids in splits.items():
        print(f"\n>>> Generating 2026 Multi-Modal Interview Split: {split_name.upper()} ({len(spk_vids)} speakers)", flush=True)
        # Lightweight audio-only pool (256KB/speaker -> <90MB RAM total!) for proxy & whisper attacks
        split_audio_pool: List[Tuple[str, np.ndarray]] = []
        donor_ring: List[Tuple[str, np.ndarray, np.ndarray]] = []

        spoof_pool = aud_train_items if split_name != "test" else (aud_test_itw + aud_test_df24)

        for idx, vp in enumerate(tqdm(spk_vids, desc=f"Stream {split_name}")):
            try:
                fr_raw, wv_full, dur = decode_video_and_audio(str(vp), target_fps=25.0, target_sr=16000, max_duration_sec=8.5)
                if len(fr_raw) < 35 or len(wv_full) < 24000:
                    continue
                fr_full = downscale_max_side(fr_raw, max_side=512)
                del fr_raw
            except Exception:
                continue

            spk_id = vp.stem
            # --- 1. AUTHENTIC WINDOW #1 (Clean Intro Baseline) ---
            f0, w0 = pad_or_trim_clip(fr_full, wv_full, start_f=0)
            ext0 = kin_ext.extract_window(f0, w0, fps=25.0)
            if ext0["valid_mask"].mean() < 0.45:
                continue  # skip videos with no clear face
            split_audio_pool.append((spk_id, w0))
            if len(donor_ring) >= 8:
                donor_ring.pop(0)
            donor_ring.append((spk_id, f0, w0))

            enqueue_sample(split_name, spk_id, f0, w0, 0, [0]*7, 0, "real_clean", ext_precomputed=ext0)

            # --- 2. AUTHENTIC WINDOW #2 (Later authentic segment OR Hard Benign Anti-FP Armor!) ---
            start2 = min(max(0, len(fr_full) - 100), 50)
            f1, w1 = pad_or_trim_clip(fr_full, wv_full, start_f=start2)
            # Apply hard benign Zoom/OBS laundering + thinking-away gaze on 60% of window #2!
            if rng.random() < 0.60:
                f1_hb = augment_frames_webrtc_np(f1, rng=rng, severity=float(rng.uniform(0.6, 1.0)))
                w1_hb = augment_audio_webrtc_np(w1, sr=16000, rng=rng, severity=float(rng.uniform(0.6, 1.0)))
                ext1 = kin_ext.extract_window(f1_hb, w1_hb, fps=25.0)
                kin_hb = inject_benign_thinking_gaze(ext1["kinematics"], rng=rng) if rng.random() < 0.55 else ext1["kinematics"]
                enqueue_sample(split_name, spk_id, f1_hb, w1_hb, 0, [0]*7, 0, "real_hard_benign", kin_override=kin_hb, ext_precomputed=ext1)
            else:
                ext1 = kin_ext.extract_window(f1, w1, fps=25.0)
                enqueue_sample(split_name, spk_id, f1, w1, 0, [0]*7, 0, "real_clean_seg2", ext_precomputed=ext1)

            # --- 3. REAL-TIME WEBCAM FACE-SWAP (InSwapper-128 CUDA — Deep-Live-Cam / FaceFusion!) ---
            if swapper is not None and swapper.source_faces and (idx % 2 == 0):
                src_face = swapper.source_faces[int(rng.integers(0, len(swapper.source_faces)))]
                f_sw, ok_sw = swapper.swap_clip(f0, src_face, rng=rng)
                if ok_sw:
                    # 35% compound attack: Face-Swap + 2026 Voice Clone / VC (exact organized hiring-scam stack!)
                    if spoof_pool and rng.random() < 0.35:
                        w_vc, src_g = sample_spoof_wav(spoof_pool)
                        w_vc = shift_audio_samples(w_vc, float(rng.uniform(-90.0, 120.0)))
                        ch = [1, 0, 1, 0, 0, 0, 0]
                        enqueue_sample(split_name, spk_id, f_sw, w_vc, 1, ch, 1, f"compound_inswapper+{src_g}")
                    else:
                        ch = [1, 0, 0, 0, 0, 0, 0]
                        enqueue_sample(split_name, spk_id, f_sw, w0, 1, ch, 1, "inswapper128_realtime")

            # --- 4. 2026 VOICE CLONE & LIVE VOICE CONVERSION (ASVspoof5+CodecFake in train; ITW+DFEval24 in test!) ---
            if spoof_pool and (idx % 2 == 1):
                w_vc, src_g = sample_spoof_wav(spoof_pool)
                # Realistic live-VC algorithmic latency (0..130ms)
                lag_ms = float(rng.uniform(0.0, 130.0)) if rng.random() < 0.5 else 0.0
                w_vc_lag = shift_audio_samples(w_vc, lag_ms)
                ch = [0, 0, 1, 1 if lag_ms >= 90.0 else 0, 0, 0, 0]
                enqueue_sample(split_name, spk_id, f0, w_vc_lag, 1, ch, 3, f"voice_spoof_{src_g}")

            # --- 5. HUMAN PROXY SPEAKER / LIP-MOUTHING (ZERO pixel deepfake, ZERO audio deepfake!) ---
            if idx % 3 == 0 and len(split_audio_pool) > 3:
                if rng.random() < 0.50:
                    # Cross-speaker human proxy (real video A + real voice B)
                    other_id, other_w = py_rng.choice(split_audio_pool)
                    while other_id == spk_id:
                        other_id, other_w = py_rng.choice(split_audio_pool)
                    ch = [0, 0, 0, 1, 0, 0, 0]
                    enqueue_sample(split_name, spk_id, f0, other_w, 1, ch, 4, "proxy_cross_speaker")
                else:
                    # Human lip-mouthing reaction lag (140-340ms shift on same speaker's authentic audio!)
                    lag_ms = float(rng.choice([-1.0, 1.0]) * rng.uniform(140.0, 340.0))
                    w_lag = shift_audio_samples(w0, lag_ms)
                    ch = [0, 0, 0, 1, 0, 0, 0]
                    enqueue_sample(split_name, spk_id, f0, w_lag, 1, ch, 4, "proxy_human_lag")

            # --- 6. EXPERT LIVE AI-ASSISTANT ON-SCREEN READING (NO SCREEN SHARE REQUIRED — #1 REAL-WORLD CHEAT!) ---
            # 4 Domain-Agnostic Tiers: side window, 0-deg center overlay (Cluely), natural paraphrasing, LLM-stall phone/bezel glance
            if idx % 4 != 3:
                tier = py_rng.choice([
                    "second_screen",
                    "invisible_center_overlay",
                    "paraphrasing_microglance",
                    "llm_stall_phone_glance",
                ])
                kin_read = inject_expert_reading_kinematics(ext0["kinematics"], tier=tier, rng=rng)
                # 85% pure webcam+audio (NO screen share!), 15% compound with screen-share paste burst
                add_scr = rng.random() < 0.15
                ch = [0, 0, 0, 0, 1, 0, 1 if add_scr else 0]
                enqueue_sample(
                    split_name, spk_id, f0, w0, 1, ch, 5,
                    f"copilot_{tier}", kin_override=kin_read, ext_precomputed=ext0
                )

            # --- 7. OFF-CAMERA EARPIECE COACHING (Audible Bleed OR Zero-Bleed Silent Shadowing!) ---
            if idx % 3 == 1 and len(split_audio_pool) > 3:
                if rng.random() < 0.60:
                    other_id, coach_w = py_rng.choice(split_audio_pool)
                    while other_id == spk_id:
                        other_id, coach_w = py_rng.choice(split_audio_pool)
                    w_whisp = inject_earpiece_whisper(w0, coach_w, sr=16000, rng=rng)
                    ch = [0, 0, 0, 0, 0, 1, 0]
                    enqueue_sample(split_name, spk_id, f0, w_whisp, 1, ch, 6, "earpiece_whisper_bleed")
                else:
                    # Stealth zero-bleed earpiece shadowing (0 audio bleed — pure listening-freeze kinematics!)
                    kin_shad = inject_silent_shadowing_kinematics(ext0["kinematics"], rng=rng)
                    ch = [0, 0, 0, 0, 0, 1, 0]
                    enqueue_sample(
                        split_name, spk_id, f0, w0, 1, ch, 6,
                        "earpiece_silent_shadowing", kin_override=kin_shad, ext_precomputed=ext0
                    )

            # --- 7b. LOCALIZED MOUTH-ONLY LIP-SYNC SPLICE & OBS VIRTUAL-CAM REPLAY LOOP! ---
            if idx % 4 == 2 and len(donor_ring) >= 2:
                if rng.random() < 0.55:
                    # Mouth-only lip-sync injection (real eyes & background, synthetic feathered mouth + audio)
                    other_donors = [d for d in donor_ring if d[0] != spk_id]
                    if other_donors:
                        _, df0, dw0 = py_rng.choice(other_donors)
                        f_lip = synthesize_mouth_region_lipsync_splice(f0, df0, rng=rng)
                        w_lip = shift_audio_samples(dw0, float(rng.uniform(-60.0, 90.0)))
                        ch = [0, 1, 0, 1, 0, 0, 0]
                        enqueue_sample(split_name, spk_id, f_lip, w_lip, 1, ch, 2, "lipsync_mouth_region_splice")
                else:
                    # Virtual-camera ping-pong replay loop (real person's loop + live audio)
                    f_loop = synthesize_virtual_cam_replay_loop(f0, rng=rng)
                    ch = [0, 1, 0, 1, 0, 0, 0]
                    enqueue_sample(split_name, spk_id, f_loop, w0, 1, ch, 2, "virtual_cam_replay_loop")

            # --- 8. PURE SCREEN-SHARE CHEATING EPISODE (Authentic webcam+audio + burst paste/hidden switch) ---
            if idx % 5 == 0:
                ch = [0, 0, 0, 0, 0, 0, 1]
                enqueue_sample(split_name, spk_id, f0, w0, 1, ch, 7, "screen_burst_cheat", ext_precomputed=ext0)

        # --- 9. 2026 FRONTIER VIDEO-DiT CLIPS (Kling/Hunyuan/Wan2 in train+val; ZERO-SHOT Veo3+Sora2 in test!) ---
        if split_name == "train":
            dit_list = [(vp, vp.parts[-3] if "gen-videos-" in str(vp) else "dit2026") for vp in dit_train_vids[:260]]
        elif split_name == "val":
            dit_list = [(vp, vp.parts[-3] if "gen-videos-" in str(vp) else "dit2026") for vp in dit_val_vids[:70]]
        else:
            dit_list = [(vp, "ZERO_SHOT_veo3") for vp in dit_test_veo3[:90]] + [(vp, "ZERO_SHOT_sora2") for vp in dit_test_sora2[:90]]

        for vp, gname in tqdm(dit_list, desc=f"2026 Video-DiT {split_name}"):
            try:
                fr, wv, _ = decode_video_and_audio(str(vp), target_fps=25.0, target_sr=16000, max_duration_sec=4.5)
                if len(fr) < 16:
                    continue
                fr = downscale_max_side(fr, max_side=512)
                f_dit, w_dit = pad_or_trim_clip(fr, wv, start_f=0)
                # If DiT clip is silent, pair with spoof audio (compound) or real audio
                has_aud = float(np.sqrt(np.mean(w_dit ** 2))) > 0.005
                ch = [0, 1, 0, 0, 0, 0, 0]
                if not has_aud and spoof_pool:
                    w_dit, _ = sample_spoof_wav(spoof_pool)
                    ch = [0, 1, 1, 0, 0, 0, 0]
                elif has_aud and "veo3" in gname.lower():
                    # Veo 3 generates BOTH synthetic video AND synthetic native audio!
                    ch = [0, 1, 1, 0, 0, 0, 0]
                enqueue_sample(split_name, f"dit_{vp.stem}", f_dit, w_dit, 1, ch, 2, gname)
            except Exception:
                continue

        flush_vjepa_batch()

    out_manifest = manifest_dir / "interview_multimodal_cache.json"
    with open(out_manifest, "w") as f:
        json.dump(records, f, indent=2)

    # Print crisp split & generator summary
    print("\n================ 2026 MULTI-MODAL INTERVIEW DATASET COMPLETE ================")
    for sp in ["train", "val", "test"]:
        sub = [r for r in records if r["split"] == sp]
        reals = sum(1 for r in sub if r["overall_label"] == 0)
        fakes = sum(1 for r in sub if r["overall_label"] == 1)
        print(f"  {sp.upper():5s}: total={len(sub):4d} (real={reals:4d}, fake={fakes:4d})")
    gen_counts = defaultdict(int)
    for r in records:
        gen_counts[(r["split"], r["generator"])] += 1
    for (sp, g), c in sorted(gen_counts.items()):
        print(f"    [{sp:5s}] {g:32s}: {c}")


if __name__ == "__main__":
    main()
