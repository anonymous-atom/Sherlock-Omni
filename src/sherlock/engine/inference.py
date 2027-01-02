"""Production Multimodal Video, Audio & Image Deepfake Detection Engine (`SherlockEngine`).

Supports:
  - `analyze_video(video_path)`: Full Video + Audio Deepfake Detection (Face Swap, Lip-Sync / Avatar /
    Replay Loop, Voice Clone / TTS / VC, and Proxy Speaker / A/V Desync)
  - `analyze_audio(audio_path)`: Standalone Audio Deepfake Detection (XLS-R-300M + Nes2Net)
  - `analyze_image(image_path)`: Standalone Image Face-Swap / Synthetic-Face Detection (Sherlock-Visual-X v2)
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
import subprocess
import tempfile
from typing import Dict, List, Optional

import cv2
import librosa
import numpy as np
import soundfile as sf
import torch

from sherlock.data.kinematics import (
    ForensicKinematicsExtractor,
    decode_sparse_windows_and_audio,
    decode_video_and_audio,
    probe_video_duration,
)
from sherlock.engine.neural_frontends import NeuralPerceptualFrontends
from sherlock.models.audio_stream import AudioForensicStream
from sherlock.models.sherlock_omni import SherlockOmni
from sherlock.models.visual_specialist_v2 import VisualForensicSpecialistV2
from sherlock.models.vjepa_extractor import VJEPA2WorldModelExtractor
from sherlock.models.wholeframe_aigc import WholeFrameAIGCSpecialist
from sherlock.paths import CHECKPOINTS_DIR, ensure_checkpoints
from sherlock.taxonomy import (
    DEEPFAKE_CHANNELS,
    InterviewIntegrityReport,
    THREAT_CHANNELS,
    THREAT_DESCRIPTIONS,
    WindowForensicResult,
)


_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)


def _frames_to_clip_tensor(frames_rgb: np.ndarray) -> torch.Tensor:
    """Convert [T, H, W, 3] uint8 RGB frames into ImageNet-normalized [T, 3, H, W] float32 tensor."""
    x = frames_rgb.astype(np.float32).transpose(0, 3, 1, 2) / 255.0
    return torch.from_numpy((x - _IMAGENET_MEAN) / _IMAGENET_STD)


def _window_speech_stats(kin: np.ndarray, valid_mask: np.ndarray) -> Dict[str, float]:
    """Compute minimal face-visibility and voiced-speech stats needed for gating."""
    valid_ratio = float(valid_mask.mean()) if len(valid_mask) else 0.0
    if int(valid_mask.sum()) < 15:
        return {"valid_ratio": valid_ratio, "speech_duty": 0.0, "f0_expressiveness": 0.0}
    voiced = kin[:, 41] > 0.5
    speech_duty = float(voiced.mean())
    f0_expr = float(np.std(kin[voiced, 40])) if int(voiced.sum()) >= 5 else 0.0
    return {"valid_ratio": valid_ratio, "speech_duty": speech_duty, "f0_expressiveness": f0_expr}


def _build_deepfake_flags(
    valid_ratio: float,
    channel_probs: Dict[str, float],
    av_offset_ms: float,
    vjepa_res: float,
    face_consistency: float = 1.0,
) -> List[str]:
    """Emit concise, evidence-grounded deepfake flags for a scored window."""
    flags: List[str] = []
    if valid_ratio < 0.45:
        flags.append(f"Low face visibility ({valid_ratio * 100:.0f}%) — high uncertainty")
    if face_consistency < 0.72 and valid_ratio >= 0.50:
        flags.append(f"Intra-call face continuity drop (sim={face_consistency:.2f})")
    if channel_probs.get("face_swap", 0.0) >= 0.50:
        flags.append(f"Real-time face-swap signature ({channel_probs['face_swap'] * 100:.0f}%)")
    if channel_probs.get("face_reenact_lipsync", 0.0) >= 0.50:
        flags.append(f"Neural reenactment / AI video / replay artifact ({channel_probs['face_reenact_lipsync'] * 100:.0f}%)")
    if channel_probs.get("voice_clone_vc", 0.0) >= 0.50:
        flags.append(f"Synthetic voice / live VC spectral anomaly ({channel_probs['voice_clone_vc'] * 100:.0f}%)")
    if channel_probs.get("av_proxy_desync", 0.0) >= 0.45:
        flags.append(f"Audio-visual desync / proxy lag ({av_offset_ms:+.0f} ms)")
    if vjepa_res >= 0.55 and (
        channel_probs.get("face_swap", 0.0) >= 0.35 or channel_probs.get("face_reenact_lipsync", 0.0) >= 0.35
    ):
        flags.append(f"V-JEPA 2.1 temporal physics residual ({vjepa_res:.2f})")
    return flags


def _extract_window_384_crops_tensor(
    frames_rgb: np.ndarray,
    face_boxes: Optional[np.ndarray],
    s_f: int,
    e_f: int,
    fallback_vjepa_crops: np.ndarray,
    n_frames: int = 8,
    face_kps: Optional[np.ndarray] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract evenly-spaced 1.45x SCRFD 384x384 crops + strict valid frontal-face mask."""
    T_total = len(frames_rgb)
    e_clamped = min(T_total, max(s_f + 1, e_f))
    idxs = np.linspace(s_f, e_clamped - 1, n_frames).round().astype(int)
    crops = []
    valid = []
    use_scrfd = face_boxes is not None and len(face_boxes) >= T_total
    use_kps = face_kps is not None and len(face_kps) >= T_total
    for k, fi in enumerate(idxs):
        crop = None
        is_valid = False
        if use_scrfd:
            fr = frames_rgb[fi]
            H, W, _ = fr.shape
            x1, y1, x2, y2 = face_boxes[fi]
            cx, cy = 0.5 * (float(x1) + float(x2)), 0.5 * (float(y1) + float(y2))
            side = max(float(x2 - x1), float(y2 - y1))
            if side >= 36.0:
                pose_ok = True
                if use_kps:
                    kp = face_kps[fi]  # [5, 2]: le, re, nose, lm, rm
                    ey = 0.5 * (float(kp[0, 1]) + float(kp[1, 1]))
                    my = 0.5 * (float(kp[3, 1]) + float(kp[4, 1]))
                    ny = float(kp[2, 1])
                    ex = 0.5 * (float(kp[0, 0]) + float(kp[1, 0]))
                    nx = float(kp[2, 0])
                    eye_d = abs(float(kp[1, 0]) - float(kp[0, 0]))
                    if (my - ey) > 10.0:
                        kp_pitch_ratio = (ny - ey) / (my - ey)
                        if kp_pitch_ratio > 0.66 or kp_pitch_ratio < 0.22:
                            pose_ok = False
                    if eye_d > 8.0 and abs(nx - ex) > 0.85 * eye_d:
                        pose_ok = False
                half = 0.725 * side
                bx1, by1 = int(round(cx - half)), int(round(cy - half))
                bx2, by2 = int(round(cx + half)), int(round(cy + half))
                pad_l, pad_t = max(0, -bx1), max(0, -by1)
                pad_r, pad_b = max(0, bx2 - W), max(0, by2 - H)
                cx1, cy1 = max(0, bx1), max(0, by1)
                cx2, cy2 = min(W, bx2), min(H, by2)
                sub = fr[cy1:cy2, cx1:cx2]
                if sub.size > 0:
                    if pad_l or pad_t or pad_r or pad_b:
                        sub = cv2.copyMakeBorder(sub, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_REFLECT_101)
                    interp = cv2.INTER_AREA if sub.shape[0] > 384 else cv2.INTER_CUBIC
                    crop = cv2.resize(sub, (384, 384), interpolation=interp)
                    is_valid = pose_ok
        if crop is None:
            fb_idx = min(len(fallback_vjepa_crops) - 1, k * 2)
            fb = fallback_vjepa_crops[fb_idx]
            crop = fb if (fb.shape[0] == 384 and fb.shape[1] == 384) else cv2.resize(fb, (384, 384), interpolation=cv2.INTER_CUBIC)
        crops.append(crop)
        valid.append(is_valid)
    arr = np.stack(crops, axis=0).astype(np.float32).transpose(0, 3, 1, 2) / 255.0
    arr = (arr - _IMAGENET_MEAN) / _IMAGENET_STD
    return torch.from_numpy(arr), torch.tensor(valid, dtype=torch.bool)


def _extract_window_fullframe_384_tensor(
    frames_rgb: np.ndarray,
    s_f: int,
    e_f: int,
    n_frames: int = 8,
) -> torch.Tensor:
    """Extract evenly-spaced center-square 384x384 full-scene frames for WholeFrameAIGCSpecialist."""
    T_total = len(frames_rgb)
    e_clamped = min(T_total, max(s_f + 1, e_f))
    idxs = np.linspace(s_f, e_clamped - 1, n_frames).round().astype(int)
    frames_sq = []
    for fi in idxs:
        fr = frames_rgb[fi]
        H, W, _ = fr.shape
        side = min(H, W)
        y0, x0 = (H - side) // 2, (W - side) // 2
        sq = fr[y0 : y0 + side, x0 : x0 + side]
        interp = cv2.INTER_AREA if side > 384 else cv2.INTER_CUBIC
        frames_sq.append(cv2.resize(sq, (384, 384), interpolation=interp))
    arr = np.stack(frames_sq, axis=0).astype(np.float32).transpose(0, 3, 1, 2) / 255.0
    arr = (arr - _IMAGENET_MEAN) / _IMAGENET_STD
    return torch.from_numpy(arr)


def _load_audio_mono_16k(audio_path: str, target_sr: int = 16000, max_duration_sec: float = 1800.0) -> tuple[np.ndarray, float]:
    """Load any audio or video file's audio track as float32 mono 16kHz waveform."""
    try:
        wav, sr = sf.read(audio_path, dtype="float32", always_2d=False)
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        if sr != target_sr:
            wav = librosa.resample(wav, orig_sr=sr, target_sr=target_sr).astype(np.float32)
    except Exception:
        with tempfile.TemporaryDirectory() as td:
            tmp_wav = str(Path(td) / "audio.wav")
            cmd = [
                "ffmpeg", "-y", "-loglevel", "error", "-i", str(audio_path),
                "-vn", "-ac", "1", "-ar", str(target_sr), "-f", "wav", tmp_wav,
            ]
            subprocess.run(cmd, check=True)
            wav, _ = sf.read(tmp_wav, dtype="float32", always_2d=False)
            if wav.ndim > 1:
                wav = wav.mean(axis=1)
    max_samples = int(max_duration_sec * target_sr)
    if len(wav) > max_samples:
        wav = wav[:max_samples]
    return wav.astype(np.float32), float(len(wav)) / float(target_sr)


class SherlockEngine:
    """High-precision multimodal video, audio & image deepfake detection engine."""

    def __init__(
        self,
        checkpoint_path: str = str(CHECKPOINTS_DIR / "sherlock_omni_v2_realworld" / "best_sherlock_omni.pt"),
        device: str = "cuda",
        use_vjepa2: bool = True,
        landmarker_path: str = str(CHECKPOINTS_DIR / "face_landmarker.task"),
        visual_s0_ckpt: str = str(CHECKPOINTS_DIR / "visual_specialist_v2" / "best_visual_specialist_v2.pt"),
        audio_s0_ckpt: str = str(CHECKPOINTS_DIR / "audio_specialist_xlsr" / "best_audio_specialist.pt"),
        version: str = "v2",
    ) -> None:
        version = str(version).strip().lower()
        if version not in ("v1", "v2"):
            raise ValueError(f"Unsupported version '{version}'. Expected 'v1' or 'v2'.")
        self.version = version
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        if not Path(checkpoint_path).exists():
            ensure_checkpoints()
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

        self.model = SherlockOmni(
            embed_dim=384,
            effort_rank=32,
            effort_top_layers=12,
            wavlm_unfreeze_layers=4,
            pretrained_backbones=True,
            gradient_checkpointing=False,
        )
        self.model.load_state_dict(ckpt["model_state_dict"], strict=False)
        self.model.to(self.device).eval()

        # Zero-Drift Frozen Stage-0 Visual Specialist (Sherlock-Visual-X v2 @ 384x384)
        self.visual_s0: Optional[VisualForensicSpecialistV2] = None
        self.visual_s0_is_v2 = False
        self.vis_s0_v2_fake_thr = 1.85
        self.vis_s0_v2_swap_thr = 1.05
        self.vis_s0_v2_reen_thr = 1.45
        if visual_s0_ckpt and Path(visual_s0_ckpt).exists():
            vc = torch.load(visual_s0_ckpt, map_location="cpu", weights_only=False)
            vcfg = vc.get("config", {})
            vs2 = VisualForensicSpecialistV2(
                backbone_name=vcfg.get("backbone_name", "vit_large_patch16_dinov3.lvd1689m"),
                embed_dim=int(vcfg.get("embed_dim", 384)),
                effort_rank=int(vcfg.get("effort_rank", 32)),
                effort_top_layers=int(vcfg.get("effort_top_layers", 12)),
                pretrained=True,
                gradient_checkpointing=False,
            )
            vs2.load_state_dict(vc["model_state_dict"], strict=True)
            self.visual_s0 = vs2.to(self.device).eval()
            self.visual_s0_is_v2 = True
            vcal = vc.get("cal_thresholds", {})
            if isinstance(vcal, dict):
                self.vis_s0_v2_fake_thr = float(vcal.get("fake_thr", self.vis_s0_v2_fake_thr))
                self.vis_s0_v2_swap_thr = float(vcal.get("swap_thr", self.vis_s0_v2_swap_thr))
                self.vis_s0_v2_reen_thr = float(vcal.get("reen_thr", self.vis_s0_v2_reen_thr))
            print(
                f"[SherlockDeepfake] Loaded Sherlock-Visual-X v2 (384x384, thr: fake={self.vis_s0_v2_fake_thr:.2f}, "
                f"swap={self.vis_s0_v2_swap_thr:.2f}, reen={self.vis_s0_v2_reen_thr:.2f})",
                flush=True,
            )

        # Zero-Drift Frozen Stage-0 Audio Deepfake Specialist (Wav2Vec2-XLS-R-300M + Nes2Net)
        self.audio_s0: Optional[AudioForensicStream] = None
        if audio_s0_ckpt and Path(audio_s0_ckpt).exists():
            ac = torch.load(audio_s0_ckpt, map_location="cpu", weights_only=False)
            as0 = AudioForensicStream(embed_dim=384, unfreeze_top_layers=0, pretrained=True)
            as0.load_state_dict(ac["audio_stream"], strict=False)
            if "spoof_head" in ac:
                as0.specialist_spoof_head.load_state_dict(ac["spoof_head"], strict=True)
            self.audio_s0 = as0.to(self.device).eval()
            print("[SherlockDeepfake] Loaded Stage-0 XLS-R Audio Deepfake Specialist", flush=True)

        # Cohort-centered VoxCeleb Speaker Verification guard (microsoft/wavlm-base-plus-sv)
        self.sv_model = None
        self.sv_cohort_mean: Optional[torch.Tensor] = None
        try:
            from transformers import AutoModelForAudioXVector

            self.sv_model = AutoModelForAudioXVector.from_pretrained("microsoft/wavlm-base-plus-sv").to(self.device).eval()
            mu_path = CHECKPOINTS_DIR / "wavlm_sv_cohort_mean.pt"
            if mu_path.exists():
                self.sv_cohort_mean = torch.load(str(mu_path), map_location=self.device, weights_only=False).float()
        except Exception:
            self.sv_model = None

        s0_cal = ckpt.get("stage0_guard_cal", {})
        self.vis_s0_thr = max(float(s0_cal.get("vis_s0_logit_thr", 2.65)), 2.65)
        self.aud_s0_thr = max(float(s0_cal.get("aud_s0_logit_thr", 2.05)), 2.05)

        # v1 (baseline) uses single-tier audio cutoff and face-seam specialist only.
        # v2 (latest) adds two-tier sustained audio cutoff + full-scene WholeFrameAIGC co-specialist.
        self.wf_aigc: Optional[WholeFrameAIGCSpecialist] = None
        self.wf_aigc_thr = 3.95
        if self.version == "v2":
            self.aud_s0_sustained_thr = 1.35
            self.aud_s0_slope = 1.4
            try:
                self.wf_aigc = WholeFrameAIGCSpecialist(device=str(self.device))
                print(
                    f"[SherlockDeepfake:{self.version}] Loaded WholeFrameAIGC Co-Specialist (thr={self.wf_aigc_thr:.2f})",
                    flush=True,
                )
            except Exception as exc:
                print(f"[SherlockDeepfake:{self.version}] Warning: WholeFrameAIGCSpecialist unavailable ({exc})", flush=True)
        else:
            self.aud_s0_sustained_thr = self.aud_s0_thr
            self.aud_s0_slope = 1.2
            print(f"[SherlockDeepfake:{self.version}] Baseline mode (face-seam visual + single-tier audio)", flush=True)

        self.temperature = float(ckpt.get("temperature", 1.0))
        self.threshold_alert = 0.60
        self.kin_extractor = ForensicKinematicsExtractor(model_path=landmarker_path)
        self.vjepa = VJEPA2WorldModelExtractor(device=str(self.device)) if use_vjepa2 else None

        # Perceptual Frontends (SCRFD 5-pt + LR-ASD 25Hz)
        self.neural_frontends: Optional[NeuralPerceptualFrontends] = None
        try:
            self.neural_frontends = NeuralPerceptualFrontends(device=str(self.device))
        except Exception as exc:
            print(f"[SherlockDeepfake] Warning: NeuralPerceptualFrontends unavailable ({exc})", flush=True)

    @staticmethod
    def _extract_active_speech_clip(
        wav_16k: np.ndarray,
        target_len: int = 64000,
        asd_win_25hz: Optional[np.ndarray] = None,
        use_asd_gate: bool = False,
        asd_thr: float = -0.15,
    ) -> tuple[np.ndarray, float]:
        """Strip silence and off-camera voices (via 25Hz LR-ASD) before XLS-R & WavLM-SV."""
        frame_len = 400  # 25ms -> 40 frames/sec
        n_frames = len(wav_16k) // frame_len
        if n_frames < 4:
            return wav_16k, 0.0
        frames = wav_16k[: n_frames * frame_len].reshape(n_frames, frame_len)
        rms = np.sqrt(np.mean(frames.astype(np.float32) ** 2, axis=1) + 1e-10)
        p90 = float(np.percentile(rms, 90))
        thr = max(0.004, p90 * 0.20)
        active_mask = rms >= thr
        if use_asd_gate and asd_win_25hz is not None and len(asd_win_25hz) >= 4:
            asd_40hz = np.interp(
                np.linspace(0, len(asd_win_25hz) - 1, n_frames),
                np.arange(len(asd_win_25hz)),
                asd_win_25hz,
            )
            active_mask = active_mask & (asd_40hz >= asd_thr)
        active_frac = float(active_mask.mean())
        if active_mask.sum() < 28:
            return wav_16k, active_frac
        active_wav = frames[active_mask].reshape(-1).astype(np.float32)
        if len(active_wav) >= target_len:
            return active_wav[:target_len], active_frac
        reps = int(np.ceil(target_len / max(len(active_wav), 1)))
        return np.tile(active_wav, reps)[:target_len].astype(np.float32), active_frac

    @torch.inference_mode()
    def analyze_video(
        self,
        video_path: str,
        window_sec: float = 4.0,
        stride_sec: float = 2.0,
        max_duration_sec: float = 1800.0,
    ) -> InterviewIntegrityReport:
        """Analyze a video (visual + audio + A/V sync) for deepfake manipulation across
        `face_swap`, `face_reenact_lipsync`, `voice_clone_vc`, and `av_proxy_desync`."""
        fps = 25.0
        sr = 16000
        win_f = int(window_sec * fps)
        win_a = int(window_sec * sr)
        max_windows = 18

        # Long videos (>90s, e.g. 5-30 min calls): seek-decode only the 18 evenly spaced 4s
        # windows so memory stays <1.5 GB and runtime stays ~10-16s (never OOMs or times out).
        # Short/medium videos (<=90s) keep the exact full-decode path.
        sparse_starts_sec: Optional[List[float]] = None
        probed_dur = probe_video_duration(video_path)
        if probed_dur is not None and probed_dur > 90.0:
            eff_dur = min(probed_dur, float(max_duration_sec))
            max_start = max(0.0, eff_dur - window_sec - 0.5)
            cand_starts = np.linspace(0.0, max_start, max_windows).tolist()
            sparse = decode_sparse_windows_and_audio(
                video_path,
                window_starts_sec=cand_starts,
                window_sec=window_sec,
                target_fps=fps,
                target_sr=sr,
                max_height=720,
            )
            if sparse is not None:
                frames_rgb, wav_16k, starts, sparse_starts_sec = sparse
                duration_sec = eff_dur

        if sparse_starts_sec is None:
            frames_rgb, wav_16k, duration_sec = decode_video_and_audio(
                video_path, target_fps=fps, target_sr=sr, max_duration_sec=max_duration_sec
            )

        # Shared Deepfake Perceptual Pass (SCRFD 5-pt + 25Hz LR-ASD)
        tracks = None
        asd_scores = None
        use_asd_gate = False
        asd_cand_thr = -0.15
        if self.neural_frontends is not None and len(frames_rgb) >= 10:
            try:
                tracks = self.neural_frontends.analyze_video_tracks(frames_rgb, wav_16k, fps=fps)
                asd_scores = tracks["asd_scores"]
                asd_p15 = float(np.percentile(asd_scores, 15))
                asd_p95 = float(np.percentile(asd_scores, 95))
                use_asd_gate = bool(
                    (asd_p95 >= 0.25 and asd_p15 <= -0.35)
                    or ((asd_p95 - asd_p15) >= 1.25 and asd_p15 <= -0.60)
                )
                asd_cand_thr = max(-0.85, min(-0.15, asd_p95 - 1.05))
            except Exception as exc:
                print(f"[SherlockDeepfake] Warning: neural_frontends pass failed ({exc})", flush=True)
                tracks = None

        if sparse_starts_sec is None:
            eff_stride_sec = max(stride_sec, 4.0) if duration_sec > 20.0 else stride_sec
            stride_f = max(1, int(eff_stride_sec * fps))

            total_f = len(frames_rgb)
            if total_f < win_f:
                pad_n = win_f - total_f
                frames_rgb = np.concatenate([frames_rgb, np.repeat(frames_rgb[-1:], pad_n, axis=0)], axis=0)
                total_f = len(frames_rgb)
            if len(wav_16k) < win_a:
                wav_16k = np.pad(wav_16k, (0, win_a - len(wav_16k)))

            starts = list(range(0, max(1, total_f - win_f + 1), stride_f))
            if starts[-1] + win_f < total_f:
                starts.append(total_f - win_f)
            if len(starts) > max_windows:
                keep_idx = np.linspace(0, len(starts) - 1, max_windows).round().astype(int).tolist()
                starts = [starts[k] for k in sorted(set(keep_idx))]
        n_win = len(starts)

        all_exts = self.kin_extractor.extract_all_windows(
            frames_rgb=frames_rgb,
            wav_16k=wav_16k,
            starts=starts,
            win_f=win_f,
            fps=fps,
        )

        win_feats = []
        face_list, face384_list, face384_valid_list, full384_list, wav_list, active_wav_list, kin_list, vmask_list, vj_crops_list = [], [], [], [], [], [], [], [], []
        scrfd_boxes = tracks.get("face_boxes") if isinstance(tracks, dict) else None
        scrfd_kps = tracks.get("kps") if isinstance(tracks, dict) else None

        for idx, s_f in enumerate(starts):
            e_f = s_f + win_f
            t_start = sparse_starts_sec[idx] if sparse_starts_sec is not None else (s_f / fps)
            t_end = t_start + window_sec
            s_a = int((s_f / fps) * sr)
            e_a = s_a + win_a
            w_seg = wav_16k[s_a:e_a]
            if len(w_seg) < win_a:
                w_seg = np.pad(w_seg, (0, win_a - len(w_seg)))

            wav_rms = float(np.sqrt(np.mean(w_seg.astype(np.float32) ** 2))) if len(w_seg) else 0.0
            asd_win = asd_scores[s_f : min(len(asd_scores), e_f)] if asd_scores is not None else None
            _, raw_speech_frac = self._extract_active_speech_clip(w_seg, target_len=win_a, use_asd_gate=False)
            active_wav, active_speech_frac = self._extract_active_speech_clip(
                w_seg,
                target_len=win_a,
                asd_win_25hz=asd_win,
                use_asd_gate=use_asd_gate,
                asd_thr=asd_cand_thr,
            )
            asd_mean_w = float(np.mean(asd_win)) if (asd_win is not None and len(asd_win) > 0) else 0.0
            cand_speech_purity = active_speech_frac / max(raw_speech_frac, 1e-4) if raw_speech_frac >= 0.10 else 0.0
            is_interviewer_or_mix = use_asd_gate and (
                (asd_mean_w < asd_cand_thr - 0.10) or (raw_speech_frac >= 0.25 and cand_speech_purity < 0.70)
            )
            ext = all_exts[idx]
            stats = _window_speech_stats(ext["kinematics"], ext["valid_mask"])
            has_voiced_speech = (stats["speech_duty"] >= 0.08) or (stats["f0_expressiveness"] > 0.05)
            is_muted = (wav_rms < 0.004) or (active_speech_frac < 0.25) or is_interviewer_or_mix or (not has_voiced_speech)

            face_list.append(_frames_to_clip_tensor(ext["face_crops"]))
            if self.visual_s0_is_v2:
                f384_t, f384_v = _extract_window_384_crops_tensor(
                    frames_rgb=frames_rgb,
                    face_boxes=scrfd_boxes,
                    s_f=s_f,
                    e_f=e_f,
                    fallback_vjepa_crops=ext["vjepa_crops"],
                    n_frames=8,
                    face_kps=scrfd_kps,
                )
                face384_list.append(f384_t)
                face384_valid_list.append(f384_v)
                if self.wf_aigc is not None:
                    full384_list.append(_extract_window_fullframe_384_tensor(frames_rgb, s_f=s_f, e_f=e_f, n_frames=8))
            wav_list.append(torch.from_numpy(w_seg.astype(np.float32)))
            active_wav_list.append(torch.from_numpy(active_wav.astype(np.float32)))
            kin_list.append(torch.from_numpy(ext["kinematics"]))
            vmask_list.append(torch.from_numpy(ext["valid_mask"]))
            vj_crops_list.append(ext["vjepa_crops"])

            win_feats.append({
                "start_sec": t_start,
                "end_sec": t_end,
                "is_muted": is_muted,
                "active_speech_frac": active_speech_frac,
                "valid_ratio": stats["valid_ratio"],
                "vis_s0_logit": -10.0,
                "vis_s0_swap_logit": -10.0,
                "vis_s0_reen_logit": -10.0,
                "wf_aigc_logit": -10.0,
                "aud_s0_logit": -10.0,
            })

        # Memory-bounded GPU Pass 1 (<=12 GiB peak VRAM)
        bs = 8
        vjepa_bs = 4
        all_face = torch.stack(face_list, dim=0)
        all_face384 = torch.stack(face384_list, dim=0) if face384_list else None
        all_face384_valid = torch.stack(face384_valid_list, dim=0) if face384_valid_list else None
        all_full384 = torch.stack(full384_list, dim=0) if full384_list else None
        all_wav = torch.stack(wav_list, dim=0)
        all_active_wav = torch.stack(active_wav_list, dim=0)
        all_kin = torch.stack(kin_list, dim=0)
        all_vmask = torch.stack(vmask_list, dim=0)

        vj_tok_all, vj_res_all = None, None
        if self.vjepa is not None:
            vj_crops_np = np.stack(vj_crops_list, axis=0)
            tok_chunks, res_chunks = [], []
            for b0 in range(0, n_win, vjepa_bs):
                t_c, r_c = self.vjepa.extract_batch(vj_crops_np[b0 : b0 + vjepa_bs])
                tok_chunks.append(torch.from_numpy(t_c))
                res_chunks.append(torch.from_numpy(r_c))
            vj_tok_all = torch.cat(tok_chunks, dim=0)
            vj_res_all = torch.cat(res_chunks, dim=0)
            del vj_crops_np
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

        enc_chunks = []
        raw_probs: List[float] = []
        raw_embs: List[torch.Tensor] = []
        raw_spatial_embs: List[torch.Tensor] = []
        raw_audio_embs: List[torch.Tensor] = []
        raw_spk_embs: List[torch.Tensor] = []
        raw_sv_embs: List[Optional[torch.Tensor]] = [None] * n_win

        for b0 in range(0, n_win, bs):
            b1 = min(n_win, b0 + bs)
            face_b = all_face[b0:b1].to(self.device, non_blocking=True)
            wav_b = all_wav[b0:b1].to(self.device, non_blocking=True)
            act_b = all_active_wav[b0:b1].to(self.device, non_blocking=True)
            kin_b = all_kin[b0:b1].to(self.device, non_blocking=True)
            vm_b = all_vmask[b0:b1].to(self.device, non_blocking=True)
            vjt_b = vj_tok_all[b0:b1].to(self.device, non_blocking=True) if vj_tok_all is not None else None
            vjr_b = vj_res_all[b0:b1].to(self.device, non_blocking=True) if vj_res_all is not None else None

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
                enc_b = self.model.encode_window(
                    face_frames=face_b, waveform=wav_b, kinematics=kin_b,
                    vjepa_tokens=vjt_b, vjepa_residual=vjr_b,
                    kinematics_mask=vm_b,
                )
                out0_b = self.model.score_encoded(enc_b)
                if self.visual_s0 is not None and self.visual_s0_is_v2 and all_face384 is not None:
                    f384_b = all_face384[b0:b1].to(self.device, non_blocking=True)
                    f384_vm = all_face384_valid[b0:b1] if all_face384_valid is not None else None
                    Bv, Tv = f384_b.shape[:2]
                    v2_out = self.visual_s0(f384_b.reshape(Bv * Tv, 3, 384, 384))
                    fk_w = v2_out["is_fake_logit"].float().view(Bv, Tv).cpu()
                    sw_w = v2_out["face_swap_logit"].float().view(Bv, Tv).cpu()
                    rn_w = v2_out["reenact_logit"].float().view(Bv, Tv).cpu()
                    wf_w = None
                    if self.wf_aigc is not None and all_full384 is not None:
                        wf_in = all_full384[b0:b1].reshape(Bv * Tv, 3, 384, 384)
                        wf_np = self.wf_aigc.score_normalized_crops(wf_in)
                        wf_w = torch.from_numpy(wf_np).view(Bv, Tv)
                    vis_s0_b, vis_s0_sw_b, vis_s0_rn_b, wf_s0_b = [], [], [], []
                    for bi in range(Bv):
                        vm_i = f384_vm[bi] if f384_vm is not None else torch.ones(Tv, dtype=torch.bool)
                        # Whole-frame AIGC specialist scores the full scene independently of frontal face pose
                        wf_s0_b.append(float(torch.median(wf_w[bi]).item()) if wf_w is not None else -10.0)
                        if int(vm_i.sum().item()) >= 4:
                            vis_s0_b.append(float(torch.median(fk_w[bi][vm_i]).item()))
                            vis_s0_sw_b.append(float(torch.median(sw_w[bi][vm_i]).item()))
                            vis_s0_rn_b.append(float(torch.median(rn_w[bi][vm_i]).item()))
                        else:
                            vis_s0_b.append(-10.0)
                            vis_s0_sw_b.append(-10.0)
                            vis_s0_rn_b.append(-10.0)
                else:
                    vis_s0_b = [-10.0] * (b1 - b0)
                    vis_s0_sw_b = [-10.0] * (b1 - b0)
                    vis_s0_rn_b = [-10.0] * (b1 - b0)
                    wf_s0_b = [-10.0] * (b1 - b0)
                aud_s0_b = (
                    self.audio_s0(act_b)["specialist_spoof_logit"].float().cpu().tolist()
                    if self.audio_s0 is not None else [-10.0] * (b1 - b0)
                )

            if self.sv_model is not None:
                unmuted_rel = [j for j in range(b1 - b0) if not win_feats[b0 + j]["is_muted"]]
                if unmuted_rel:
                    sv_in = act_b[unmuted_rel].float()
                    sv_in = (sv_in - sv_in.mean(dim=-1, keepdim=True)) / sv_in.std(dim=-1, keepdim=True).clamp(min=1e-5)
                    sv_e = torch.nn.functional.normalize(self.sv_model(input_values=sv_in).embeddings.float(), dim=-1)
                    if self.sv_cohort_mean is not None:
                        sv_e = torch.nn.functional.normalize(sv_e - self.sv_cohort_mean.to(sv_e.device).unsqueeze(0), dim=-1)
                    for k_u, j in enumerate(unmuted_rel):
                        raw_sv_embs[b0 + j] = sv_e[k_u].detach()

            enc_chunks.append({
                "window_emb": enc_b["window_emb"].detach(),
                "loc_tokens": enc_b["loc_tokens"].detach(),
                "vis_out": {
                    "spatial_emb_pure": enc_b["vis_out"]["spatial_emb_pure"].detach(),
                    "replay_physics": enc_b["vis_out"]["replay_physics"].detach(),
                    "vjepa_residual_score": enc_b["vis_out"]["vjepa_residual_score"].detach(),
                    "aux_logits": enc_b["vis_out"]["aux_logits"].detach(),
                },
                "aud_out": {
                    "global_emb": enc_b["aud_out"]["global_emb"].detach(),
                    "speaker_acoustic_emb": enc_b["aud_out"]["speaker_acoustic_emb"].detach(),
                    "whisper_physics": enc_b["aud_out"]["whisper_physics"].detach(),
                    "aux_logits": enc_b["aud_out"]["aux_logits"].detach(),
                },
                "kin_out": {"aux_logits": enc_b["kin_out"]["aux_logits"].detach()},
                "scr_out": {"aux_logits": enc_b["scr_out"]["aux_logits"].detach()},
                "sync_out": {
                    "lag_logits": enc_b["sync_out"]["lag_logits"].detach(),
                    "est_offset_ms": enc_b["sync_out"]["est_offset_ms"].detach(),
                    "zero_lag_coherence": enc_b["sync_out"]["zero_lag_coherence"].detach(),
                    "audio_sync_seq": enc_b["sync_out"]["audio_sync_seq"].detach(),
                    "visual_sync_seq": enc_b["sync_out"]["visual_sync_seq"].detach(),
                },
            })

            p0_list = out0_b["calibrated_overall_prob"].float().cpu().tolist()
            w_emb_b = out0_b["window_emb"].detach()
            sp_emb_b = torch.nn.functional.normalize(out0_b["spatial_emb"].detach().float(), dim=-1)
            au_emb_b = out0_b["audio_emb"].detach()
            sk_emb_b = out0_b["speaker_acoustic_emb"].detach()
            for j in range(b1 - b0):
                gi = b0 + j
                win_feats[gi]["vis_s0_logit"] = float(vis_s0_b[j])
                win_feats[gi]["vis_s0_swap_logit"] = float(vis_s0_sw_b[j])
                win_feats[gi]["vis_s0_reen_logit"] = float(vis_s0_rn_b[j])
                win_feats[gi]["wf_aigc_logit"] = float(wf_s0_b[j])
                win_feats[gi]["aud_s0_logit"] = float(aud_s0_b[j]) if not win_feats[gi]["is_muted"] else -10.0
                raw_probs.append(float(p0_list[j]))
                raw_embs.append(w_emb_b[j : j + 1])
                raw_spatial_embs.append(sp_emb_b[j : j + 1])
                raw_audio_embs.append(au_emb_b[j : j + 1])
                raw_spk_embs.append(sk_emb_b[j : j + 1])

        def _cat_dict(dicts):
            out_d = {}
            for k in dicts[0]:
                if isinstance(dicts[0][k], dict):
                    out_d[k] = _cat_dict([d[k] for d in dicts])
                else:
                    out_d[k] = torch.cat([d[k] for d in dicts], dim=0)
            return out_d

        enc_all = _cat_dict(enc_chunks)

        # Auto-bootstrap Person-Relative Baseline from earliest clean voiced window(s)
        clean_vis_indices = [
            i for i, p in enumerate(raw_probs)
            if p < 0.55 and win_feats[i]["valid_ratio"] >= 0.55
        ]
        clean_voiced_indices = [
            i for i in clean_vis_indices
            if (not win_feats[i]["is_muted"]) and win_feats[i]["active_speech_frac"] >= 0.30
        ]
        baseline_emb = None
        baseline_spatial_emb = None
        baseline_audio_emb = None
        baseline_spk_emb = None
        baseline_sv_emb = None
        if len(clean_voiced_indices) >= 1 and n_win >= 2:
            n_pick = 2 if n_win >= 8 else 1
            pick = clean_voiced_indices[:n_pick]
            baseline_emb = torch.stack([raw_embs[i] for i in pick], dim=0).mean(dim=0)
            baseline_spatial_emb = torch.nn.functional.normalize(
                torch.stack([raw_spatial_embs[i] for i in pick], dim=0).mean(dim=0), dim=-1
            )
            baseline_audio_emb = torch.stack([raw_audio_embs[i] for i in pick], dim=0).mean(dim=0)
            baseline_spk_emb = torch.nn.functional.normalize(
                torch.stack([raw_spk_embs[i] for i in pick], dim=0).mean(dim=0), dim=-1
            )
            sv_picks = [raw_sv_embs[i] for i in pick if raw_sv_embs[i] is not None]
            if sv_picks:
                baseline_sv_emb = torch.nn.functional.normalize(torch.stack(sv_picks, dim=0).mean(dim=0), dim=-1)
        elif len(clean_vis_indices) >= 1 and n_win >= 2:
            pick = clean_vis_indices[:1]
            baseline_spatial_emb = torch.nn.functional.normalize(
                torch.stack([raw_spatial_embs[i] for i in pick], dim=0).mean(dim=0), dim=-1
            )
        elif len(raw_spatial_embs) >= 1:
            baseline_spatial_emb = raw_spatial_embs[0]

        # Pass 2: Vectorized Person-Relative Baseline Contrast across all N windows
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            if baseline_emb is not None:
                out_all = self.model.score_encoded(
                    enc_all,
                    baseline_emb=baseline_emb.expand(n_win, -1),
                    has_baseline=torch.ones(n_win, device=self.device),
                    baseline_spatial_emb=baseline_spatial_emb.expand(n_win, -1) if baseline_spatial_emb is not None else None,
                    baseline_audio_emb=baseline_audio_emb.expand(n_win, -1) if baseline_audio_emb is not None else None,
                    baseline_spk_emb=baseline_spk_emb.expand(n_win, -1) if baseline_spk_emb is not None else None,
                )
            else:
                out_all = self.model.score_encoded(enc_all)

        raw_ov_arr = out_all["raw_overall_logit"].float().cpu().numpy()
        r_loop_arr = out_all["replay_loop_score"].float().cpu().numpy()
        unc_arr = out_all["uncertainty"].float().cpu().numpy()
        ch_logits_all = out_all["channel_logits"].float().cpu().numpy()
        ch_probs_all = 1.0 / (1.0 + np.exp(-np.clip((ch_logits_all - 0.55) * 1.45, -15.0, 15.0)))
        av_off_arr = out_all["est_av_offset_ms"].float().cpu().numpy()
        av_coh_arr = (
            enc_all["sync_out"]["zero_lag_coherence"].float().cpu().numpy()
            if "zero_lag_coherence" in enc_all["sync_out"] else np.full((n_win,), 0.50, dtype=np.float32)
        )
        vj_res_arr = out_all["vjepa_residual_score"].float().cpu().numpy()
        spk_sim_arr = (
            out_all["speaker_mfcc_sim"].float().cpu().numpy()
            if "speaker_mfcc_sim" in out_all else np.full((n_win,), 0.90, dtype=np.float32)
        )

        voiced_av_offs = [
            float(av_off_arr[i]) for i in clean_voiced_indices
            if abs(float(av_off_arr[i])) <= 220.0
        ]
        base_av_off = float(np.median(voiced_av_offs[:4])) if voiced_av_offs else 0.0

        results: List[WindowForensicResult] = []
        for idx, wf in enumerate(win_feats):
            raw_ov_l = float(raw_ov_arr[idx])
            r_loop_val = float(r_loop_arr[idx])
            p_neural = float(1.0 / (1.0 + np.exp(-np.clip((raw_ov_l - 0.65) * 1.15, -15, 15))))
            p_replay = float(1.0 / (1.0 + np.exp(-np.clip((r_loop_val - 0.24) * 20.0, -15, 15))))
            unc = float(unc_arr[idx])
            ch_arr = ch_probs_all[idx]
            full_ch = {name: round(float(ch_arr[i]), 4) for i, name in enumerate(THREAT_CHANNELS)}
            ch_dict = {name: full_ch[name] for name in DEEPFAKE_CHANNELS}
            av_off = float(av_off_arr[idx])
            av_coh = float(av_coh_arr[idx])
            vj_res = float(vj_res_arr[idx])
            spk_sim = float(spk_sim_arr[idx])
            rel_av_drift = abs(av_off - base_av_off)

            sv_sim = 0.90
            p_sv = 0.0
            if (not wf["is_muted"]) and wf["active_speech_frac"] >= 0.40 and baseline_sv_emb is not None and raw_sv_embs[idx] is not None:
                sv_sim = float(torch.clamp((raw_sv_embs[idx] * baseline_sv_emb).sum(), -1.0, 1.0).item())
                sv_corroborated = (spk_sim < 0.78) or (raw_ov_l >= 0.0) or (rel_av_drift >= 140.0)
                if sv_sim < 0.32:
                    p_sv = float(1.0 / (1.0 + np.exp(-np.clip((0.38 - sv_sim) * 14.0, -15, 15))))
                elif sv_sim < 0.48 and sv_corroborated:
                    p_sv = float(1.0 / (1.0 + np.exp(-np.clip((0.44 - sv_sim) * 14.0, -15, 15))))
            if (not wf["is_muted"]) and wf["active_speech_frac"] >= 0.40 and baseline_spk_emb is not None and spk_sim < 0.40 and sv_sim < 0.62:
                p_mfcc = float(1.0 / (1.0 + np.exp(-np.clip((0.36 - spk_sim) * 16.0, -15, 15))))
                p_sv = max(p_sv, p_mfcc)

            if p_replay > 0.05:
                ch_dict["face_reenact_lipsync"] = round(1.0 - (1.0 - ch_dict["face_reenact_lipsync"]) * (1.0 - p_replay), 4)
            elif wf["vis_s0_logit"] < -0.50 and raw_ov_l < 0.20:
                ch_dict["face_reenact_lipsync"] = round(ch_dict["face_reenact_lipsync"] * 0.35, 4)

            if p_sv > 0.05:
                ch_dict["av_proxy_desync"] = round(1.0 - (1.0 - ch_dict["av_proxy_desync"]) * (1.0 - p_sv), 4)
            elif (not wf["is_muted"]) and sv_sim >= 0.65 and spk_sim >= 0.70 and rel_av_drift < 135.0:
                ch_dict["av_proxy_desync"] = round(ch_dict["av_proxy_desync"] * 0.20, 4)
            elif (not wf["is_muted"]) and spk_sim >= 0.80 and raw_ov_l < 0.0 and rel_av_drift < 135.0:
                ch_dict["av_proxy_desync"] = round(ch_dict["av_proxy_desync"] * 0.25, 4)
            elif (not wf["is_muted"]) and abs(av_off) < 95.0 and av_coh >= 0.18 and sv_sim >= 0.52 and spk_sim >= 0.55:
                ch_dict["av_proxy_desync"] = round(ch_dict["av_proxy_desync"] * 0.28, 4)

            ov_prob = 1.0 - (1.0 - p_neural) * (1.0 - p_replay) * (1.0 - p_sv)

            # Zero-Drift Frozen Stage-0 Visual Guard (Sherlock-Visual-X v2)
            nb_idxs = [j for j in (idx - 1, idx + 1) if 0 <= j < n_win]
            if self.visual_s0_is_v2:
                v_fk = wf["vis_s0_logit"]
                v_sw = wf["vis_s0_swap_logit"]
                v_rn = wf["vis_s0_reen_logit"]
                nb_fk = max((win_feats[j]["vis_s0_logit"] for j in nb_idxs), default=v_fk)
                nb_sw = max((win_feats[j]["vis_s0_swap_logit"] for j in nb_idxs), default=v_sw)
                nb_rn = max((win_feats[j]["vis_s0_reen_logit"] for j in nb_idxs), default=v_rn)
                sw_persist = (n_win < 4) or (v_sw >= self.vis_s0_v2_swap_thr + 0.55) or (nb_sw >= self.vis_s0_v2_swap_thr - 0.45)
                rn_persist = (n_win < 4) or (v_rn >= self.vis_s0_v2_reen_thr + 0.55) or (nb_rn >= self.vis_s0_v2_reen_thr - 0.45)
                fk_persist = (n_win < 4) or (v_fk >= self.vis_s0_v2_fake_thr + 0.55) or (nb_fk >= self.vis_s0_v2_fake_thr - 0.45)

                p_v2_sw = 0.0
                p_v2_rn = 0.0
                if sw_persist and v_sw > self.vis_s0_v2_swap_thr and v_fk > (self.vis_s0_v2_fake_thr - 0.85):
                    p_v2_sw = float(1.0 / (1.0 + np.exp(-np.clip(1.80 * (v_sw - self.vis_s0_v2_swap_thr), -15, 15))))
                    ch_dict["face_swap"] = round(max(ch_dict["face_swap"], p_v2_sw), 4)
                    ov_prob = 1.0 - (1.0 - ov_prob) * (1.0 - p_v2_sw)
                if rn_persist and v_rn > self.vis_s0_v2_reen_thr and v_fk > (self.vis_s0_v2_fake_thr - 0.65):
                    p_v2_rn = float(1.0 / (1.0 + np.exp(-np.clip(1.80 * (v_rn - self.vis_s0_v2_reen_thr), -15, 15))))
                    ch_dict["face_reenact_lipsync"] = round(max(ch_dict["face_reenact_lipsync"], p_v2_rn), 4)
                    ov_prob = 1.0 - (1.0 - ov_prob) * (1.0 - p_v2_rn)
                # Dual-Paradigm Whole-Frame Generative Guard (catches whole-frame Video-DiTs where no swap seam exists)
                v_wf = wf["wf_aigc_logit"]
                nb_wf = max((win_feats[j]["wf_aigc_logit"] for j in nb_idxs), default=v_wf)
                wf_persist = (n_win < 3) or (v_wf >= self.wf_aigc_thr + 1.5) or (nb_wf >= self.wf_aigc_thr - 0.60)
                dual_margin = 0.55 * ((v_fk - self.vis_s0_v2_fake_thr) / 2.2) + 0.45 * ((v_wf - self.wf_aigc_thr) / 2.8)
                p_wf_gen = 0.0
                if self.wf_aigc is not None and wf_persist and v_wf > self.wf_aigc_thr and (dual_margin > -0.10 or v_wf >= self.wf_aigc_thr + 1.4):
                    p_wf_gen = float(1.0 / (1.0 + np.exp(-np.clip(1.35 * (v_wf - self.wf_aigc_thr), -15, 15))))
                    ch_dict["face_reenact_lipsync"] = round(max(ch_dict["face_reenact_lipsync"], p_wf_gen), 4)
                    ov_prob = 1.0 - (1.0 - ov_prob) * (1.0 - p_wf_gen)

                if fk_persist and v_fk > self.vis_s0_v2_fake_thr and max(p_v2_sw, p_v2_rn, p_wf_gen) < 0.60:
                    p_v2_fk = float(1.0 / (1.0 + np.exp(-np.clip(1.80 * (v_fk - self.vis_s0_v2_fake_thr), -15, 15))))
                    target_ch = "face_swap" if v_sw >= v_rn else "face_reenact_lipsync"
                    ch_dict[target_ch] = round(max(ch_dict[target_ch], p_v2_fk), 4)
                    ov_prob = 1.0 - (1.0 - ov_prob) * (1.0 - p_v2_fk)
                elif p_wf_gen < 0.05 and v_fk < self.vis_s0_v2_fake_thr - 0.55 and v_sw < self.vis_s0_v2_swap_thr - 0.55 and v_rn < self.vis_s0_v2_reen_thr - 0.55 and p_replay < 0.05 and raw_ov_l < 0.25:
                    ch_dict["face_swap"] = round(ch_dict["face_swap"] * 0.35, 4)
                    ch_dict["face_reenact_lipsync"] = round(ch_dict["face_reenact_lipsync"] * 0.35, 4)

            # Zero-Drift Frozen Stage-0 Audio Guard (XLS-R-300M + Nes2Net)
            # v1: single threshold (2.05, slope 1.2); v2: two-tier (2.05 single-window / 1.35 sustained, slope 1.4)
            nb_aud = max((win_feats[j]["aud_s0_logit"] for j in nb_idxs if not win_feats[j]["is_muted"]), default=-10.0)
            aud_eff_thr = self.aud_s0_sustained_thr if nb_aud >= self.aud_s0_sustained_thr else self.aud_s0_thr
            if (not wf["is_muted"]) and wf["aud_s0_logit"] > aud_eff_thr:
                p_as0 = float(1.0 / (1.0 + np.exp(-np.clip(self.aud_s0_slope * (wf["aud_s0_logit"] - aud_eff_thr), -15, 15))))
                ch_dict["voice_clone_vc"] = round(max(ch_dict["voice_clone_vc"], p_as0), 4)
                ov_prob = 1.0 - (1.0 - ov_prob) * (1.0 - p_as0)

            if wf["is_muted"]:
                ch_dict["voice_clone_vc"] = 0.0
                ch_dict["av_proxy_desync"] = 0.0
                ov_prob = max(ch_dict["face_swap"], ch_dict["face_reenact_lipsync"])
            else:
                ch_max = max(ch_dict.values())
                if ch_max < 0.45 and p_replay < 0.10 and p_sv < 0.10:
                    ov_prob = min(ov_prob, ch_max)
                else:
                    ov_prob = max(ov_prob, ch_max)

            face_sim = 1.0
            if baseline_spatial_emb is not None:
                face_sim = float(torch.clamp((raw_spatial_embs[idx] * baseline_spatial_emb).sum(dim=-1), -1.0, 1.0).item())

            flags = _build_deepfake_flags(
                valid_ratio=wf["valid_ratio"],
                channel_probs=ch_dict,
                av_offset_ms=av_off,
                vjepa_res=vj_res,
                face_consistency=face_sim,
            )

            wf["debug"] = {
                "raw_ov_logit": round(raw_ov_l, 3),
                "vis_s0_logit": round(wf["vis_s0_logit"], 3),
                "vis_s0_swap_logit": round(wf["vis_s0_swap_logit"], 3),
                "vis_s0_reen_logit": round(wf["vis_s0_reen_logit"], 3),
                "wf_aigc_logit": round(wf["wf_aigc_logit"], 3),
                "aud_s0_logit": round(wf["aud_s0_logit"], 3),
                "replay_loop_score": round(r_loop_val, 4),
                "speaker_mfcc_sim": round(spk_sim, 3),
                "speaker_sv_sim": round(sv_sim, 3),
                "active_speech_frac": round(wf["active_speech_frac"], 3),
                "is_muted": wf["is_muted"],
            }

            results.append(WindowForensicResult(
                start_sec=round(wf["start_sec"], 2),
                end_sec=round(wf["end_sec"], 2),
                overall_fraud_prob=round(ov_prob, 4),
                uncertainty=round(unc, 4),
                channel_probs=ch_dict,
                estimated_av_offset_ms=round(av_off, 1),
                vjepa_residual_zscore=round(vj_res, 4),
                face_consistency_score=round(face_sim, 4),
                flags=flags,
            ))

        # Temporal consistency check for borderline single-window neural outliers
        if len(results) >= 4:
            for ch_k in ("face_swap", "face_reenact_lipsync"):
                high_idxs = [i for i, w in enumerate(results) if w.channel_probs[ch_k] >= 0.42]
                if len(high_idxs) == 1:
                    hi = high_idxs[0]
                    w_hi = results[hi]
                    dbg = win_feats[hi].get("debug", {})
                    is_strong_ood = (
                        (dbg.get("vis_s0_logit", -10.0) > self.vis_s0_v2_fake_thr)
                        or (dbg.get("vis_s0_swap_logit", -10.0) > self.vis_s0_v2_swap_thr)
                        or (dbg.get("vis_s0_reen_logit", -10.0) > self.vis_s0_v2_reen_thr)
                        or (dbg.get("wf_aigc_logit", -10.0) > self.wf_aigc_thr)
                        or (dbg.get("replay_loop_score", 0.0) >= 0.25)
                    )
                    if (not is_strong_ood) and w_hi.channel_probs[ch_k] < 0.82:
                        w_hi.channel_probs[ch_k] = round(w_hi.channel_probs[ch_k] * 0.42, 4)
                        w_hi.overall_fraud_prob = round(max(w_hi.channel_probs.values()), 4)
            if use_asd_gate:
                for i, w in enumerate(results):
                    dbg = win_feats[i].get("debug", {})
                    if w.channel_probs["av_proxy_desync"] >= 0.40 and dbg.get("speaker_sv_sim", 0.9) >= 0.52 and dbg.get("speaker_mfcc_sim", 0.9) >= 0.52:
                        w.channel_probs["av_proxy_desync"] = round(w.channel_probs["av_proxy_desync"] * 0.30, 4)
                        w.overall_fraud_prob = round(max(w.channel_probs.values()), 4)

        return self._aggregate_report(video_path=video_path, duration_sec=duration_sec, results=results, win_feats=win_feats)

    @torch.inference_mode()
    def analyze_audio(
        self,
        audio_path: str,
        window_sec: float = 4.0,
        stride_sec: float = 2.0,
        max_duration_sec: float = 1800.0,
    ) -> InterviewIntegrityReport:
        """Standalone audio deepfake detection (TTS / voice cloning / real-time VC) via Stage-0 XLS-R + Nes2Net."""
        if self.audio_s0 is None:
            raise RuntimeError("Stage-0 audio specialist (`audio_specialist_xlsr`) is not loaded.")

        sr = 16000
        wav_16k, duration_sec = _load_audio_mono_16k(audio_path, target_sr=sr, max_duration_sec=max_duration_sec)
        win_a = int(window_sec * sr)
        eff_stride = max(stride_sec, 4.0) if duration_sec > 20.0 else stride_sec
        stride_a = max(1, int(eff_stride * sr))

        if len(wav_16k) < win_a:
            wav_16k = np.pad(wav_16k, (0, win_a - len(wav_16k)))
        starts = list(range(0, max(1, len(wav_16k) - win_a + 1), stride_a))
        if starts[-1] + win_a < len(wav_16k):
            starts.append(len(wav_16k) - win_a)
        if len(starts) > 32:
            keep_idx = np.linspace(0, len(starts) - 1, 32).round().astype(int).tolist()
            starts = [starts[k] for k in sorted(set(keep_idx))]

        clips = []
        meta = []
        for s_a in starts:
            seg = wav_16k[s_a : s_a + win_a]
            if len(seg) < win_a:
                seg = np.pad(seg, (0, win_a - len(seg)))
            rms = float(np.sqrt(np.mean(seg ** 2))) if len(seg) else 0.0
            active_wav, active_frac = self._extract_active_speech_clip(seg, target_len=win_a, use_asd_gate=False)
            is_silent = (rms < 0.004) or (active_frac < 0.15)
            clips.append(torch.from_numpy(active_wav.astype(np.float32)))
            meta.append({
                "start_sec": s_a / sr,
                "end_sec": (s_a + win_a) / sr,
                "is_silent": is_silent,
                "active_frac": active_frac,
            })

        all_wav = torch.stack(clips, dim=0)
        logits: List[float] = []
        bs = 16
        for b0 in range(0, len(all_wav), bs):
            wb = all_wav[b0 : b0 + bs].to(self.device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
                out = self.audio_s0(wb)["specialist_spoof_logit"].float().cpu().tolist()
            logits.extend(out)

        results: List[WindowForensicResult] = []
        win_feats = []
        for m, logit in zip(meta, logits):
            if m["is_silent"]:
                p_vc = 0.0
            else:
                p_vc = float(1.0 / (1.0 + np.exp(-np.clip(self.aud_s0_slope * (float(logit) - self.aud_s0_sustained_thr), -15, 15))))
            ch_dict = {
                "face_swap": 0.0,
                "face_reenact_lipsync": 0.0,
                "voice_clone_vc": round(p_vc, 4),
                "av_proxy_desync": 0.0,
            }
            flags = [f"Synthetic voice / live VC spectral anomaly ({p_vc * 100:.0f}%)"] if p_vc >= 0.50 else []
            win_feats.append({"debug": {"aud_s0_logit": round(float(logit), 3), "is_muted": m["is_silent"], "active_speech_frac": round(m["active_frac"], 3)}})
            results.append(WindowForensicResult(
                start_sec=round(m["start_sec"], 2),
                end_sec=round(m["end_sec"], 2),
                overall_fraud_prob=round(p_vc, 4),
                uncertainty=0.05,
                channel_probs=ch_dict,
                estimated_av_offset_ms=0.0,
                vjepa_residual_zscore=0.0,
                face_consistency_score=1.0,
                flags=flags,
            ))

        return self._aggregate_report(video_path=audio_path, duration_sec=duration_sec, results=results, win_feats=win_feats)

    @torch.inference_mode()
    def analyze_image(self, image_path: str) -> InterviewIntegrityReport:
        """Standalone single-image deepfake detection via SCRFD 1.45x 384x384 crop + Sherlock-Visual-X v2."""
        if self.visual_s0 is None or not self.visual_s0_is_v2:
            raise RuntimeError("Sherlock-Visual-X v2 (`visual_specialist_v2`) is not loaded.")

        bgr = cv2.imread(str(image_path))
        if bgr is None:
            raise ValueError(f"Could not read image: {image_path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        frames_rgb = rgb[None, ...]  # [1, H, W, 3]

        face_boxes, kps = (None, None)
        if self.neural_frontends is not None:
            face_boxes, kps = self.neural_frontends.track_face_and_keypoints(frames_rgb, fps=1.0, detect_hz=1.0)

        crop_t, valid_m = _extract_window_384_crops_tensor(
            frames_rgb=frames_rgb,
            face_boxes=face_boxes,
            s_f=0,
            e_f=1,
            fallback_vjepa_crops=frames_rgb,
            n_frames=1,
            face_kps=kps,
        )
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            v2_out = self.visual_s0(crop_t.to(self.device))
        v_fk = float(v2_out["is_fake_logit"].float().item())
        v_sw = float(v2_out["face_swap_logit"].float().item())
        v_rn = float(v2_out["reenact_logit"].float().item())
        if self.wf_aigc is not None:
            full_t = _extract_window_fullframe_384_tensor(frames_rgb, s_f=0, e_f=1, n_frames=1)
            v_wf = float(self.wf_aigc.score_normalized_crops(full_t)[0])
        else:
            v_wf = -10.0

        p_sw = float(1.0 / (1.0 + np.exp(-np.clip(1.80 * (v_sw - self.vis_s0_v2_swap_thr), -15, 15))))
        p_rn = float(1.0 / (1.0 + np.exp(-np.clip(1.80 * (v_rn - self.vis_s0_v2_reen_thr), -15, 15))))
        p_fk = float(1.0 / (1.0 + np.exp(-np.clip(1.80 * (v_fk - self.vis_s0_v2_fake_thr), -15, 15))))

        if v_fk <= self.vis_s0_v2_fake_thr - 0.85:
            p_sw *= 0.35
        if v_fk <= self.vis_s0_v2_fake_thr - 0.65:
            p_rn *= 0.35
        dual_margin = 0.55 * ((v_fk - self.vis_s0_v2_fake_thr) / 2.2) + 0.45 * ((v_wf - self.wf_aigc_thr) / 2.8)
        if self.wf_aigc is not None and v_wf > self.wf_aigc_thr and (dual_margin > -0.10 or v_wf >= self.wf_aigc_thr + 1.4):
            p_wf = float(1.0 / (1.0 + np.exp(-np.clip(1.35 * (v_wf - self.wf_aigc_thr), -15, 15))))
            p_rn = max(p_rn, p_wf)
        if v_fk > self.vis_s0_v2_fake_thr and max(p_sw, p_rn) < 0.60:
            if v_sw >= v_rn:
                p_sw = max(p_sw, p_fk)
            else:
                p_rn = max(p_rn, p_fk)

        ov_prob = max(p_sw, p_rn, p_fk if v_fk > self.vis_s0_v2_fake_thr else 0.0)
        ch_dict = {
            "face_swap": round(p_sw, 4),
            "face_reenact_lipsync": round(p_rn, 4),
            "voice_clone_vc": 0.0,
            "av_proxy_desync": 0.0,
        }
        flags = []
        if p_sw >= 0.50:
            flags.append(f"Real-time face-swap signature ({p_sw * 100:.0f}%)")
        if p_rn >= 0.50:
            flags.append(f"Neural reenactment / synthetic face artifact ({p_rn * 100:.0f}%)")

        win = WindowForensicResult(
            start_sec=0.0,
            end_sec=0.0,
            overall_fraud_prob=round(ov_prob, 4),
            uncertainty=0.05 if bool(valid_m[0].item()) else 0.25,
            channel_probs=ch_dict,
            estimated_av_offset_ms=0.0,
            vjepa_residual_zscore=0.0,
            face_consistency_score=1.0,
            flags=flags,
        )
        win_feats = [{"debug": {"vis_s0_logit": round(v_fk, 3), "vis_s0_swap_logit": round(v_sw, 3), "vis_s0_reen_logit": round(v_rn, 3), "wf_aigc_logit": round(v_wf, 3), "face_valid": bool(valid_m[0].item())}}]
        return self._aggregate_report(video_path=image_path, duration_sec=0.0, results=[win], win_feats=win_feats)

    def _aggregate_report(
        self,
        video_path: str,
        duration_sec: float,
        results: List[WindowForensicResult],
        win_feats: List[Dict[str, object]],
    ) -> InterviewIntegrityReport:
        probs_np = np.array([w.overall_fraud_prob for w in results], dtype=np.float32)
        peak_p = float(probs_np.max()) if len(probs_np) else 0.0
        top_k = max(1, min(3, (len(probs_np) + 1) // 2))
        sustained_p = float(np.sort(probs_np)[-top_k:].mean()) if len(probs_np) else 0.0
        overall_risk = 0.60 * sustained_p + 0.40 * peak_p
        if peak_p >= 0.80:
            overall_risk = max(overall_risk, 0.78 * peak_p)
        overall_risk = round(float(overall_risk), 4)

        if overall_risk >= 0.80:
            tier = "CRITICAL"
        elif overall_risk >= self.threshold_alert:
            tier = "HIGH"
        elif overall_risk >= 0.42:
            tier = "MODERATE"
        else:
            tier = "LOW"

        ch_peaks = {
            c: round(max(w.channel_probs.get(c, 0.0) for w in results), 4) for c in DEEPFAKE_CHANNELS
        }
        ch_means = {
            c: round(float(np.mean([w.channel_probs.get(c, 0.0) for w in results])), 4) for c in DEEPFAKE_CHANNELS
        }

        segments: List[Dict[str, object]] = []
        cur = None
        for w in results:
            if w.overall_fraud_prob >= self.threshold_alert:
                top_ch = max(w.channel_probs.items(), key=lambda kv: kv[1])
                if cur is None or w.start_sec > cur["end_sec"] + 2.5 or top_ch[0] != cur["primary_threat"]:
                    if cur is not None:
                        segments.append(cur)
                    cur = {
                        "start_sec": w.start_sec,
                        "end_sec": w.end_sec,
                        "peak_prob": w.overall_fraud_prob,
                        "primary_threat": top_ch[0],
                        "primary_threat_desc": THREAT_DESCRIPTIONS.get(top_ch[0], top_ch[0]),
                        "max_av_offset_ms": w.estimated_av_offset_ms,
                        "flags": list(set(w.flags)),
                    }
                else:
                    cur["end_sec"] = max(cur["end_sec"], w.end_sec)
                    if w.overall_fraud_prob > cur["peak_prob"]:
                        cur["peak_prob"] = w.overall_fraud_prob
                    if abs(w.estimated_av_offset_ms) > abs(cur["max_av_offset_ms"]):
                        cur["max_av_offset_ms"] = w.estimated_av_offset_ms
                    cur["flags"] = sorted(set(cur["flags"] + w.flags))
        if cur is not None:
            segments.append(cur)

        label_map = {
            "face_swap": "Synthetic Face Swap",
            "face_reenact_lipsync": "Lip-Sync / Avatar / Replay Loop",
            "voice_clone_vc": "Voice Clone / Synthetic Speech",
            "av_proxy_desync": "Proxy Speaker / AV Desync",
        }
        hits = [
            f"{lbl} ({int(round(ch_peaks[ch] * 100))}%)"
            for ch, lbl in label_map.items()
            if ch_peaks.get(ch, 0.0) >= self.threshold_alert
        ]
        if hits:
            forensic_summary = f"Deepfake Forensics flagged {', '.join(hits)} via sub-pixel, acoustic, or temporal physics analysis."
        elif tier == "LOW":
            forensic_summary = "No visual face manipulation, synthetic speech, or audio-visual desync anomalies detected."
        else:
            forensic_summary = "Borderline visual or acoustic signal anomalies detected across media windows."

        self.last_window_debug = [wf.get("debug", {}) for wf in win_feats]
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

        return InterviewIntegrityReport(
            video_path=str(video_path),
            duration_sec=round(duration_sec, 2),
            overall_risk_score=overall_risk,
            risk_tier=tier,
            peak_fraud_prob=round(peak_p, 4),
            channel_peak_probs=ch_peaks,
            channel_mean_probs=ch_means,
            suspicious_segments=segments,
            windows=results,
            forensic_summary=forensic_summary,
        )

    def to_dict(self, report: InterviewIntegrityReport) -> Dict[str, object]:
        return dataclasses.asdict(report)
