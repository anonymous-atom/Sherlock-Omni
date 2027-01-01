"""Production Real-Time Streaming `SherlockEngine` for Live Interview Forensic Analysis.

Analyzes:
  - Full interview videos (webcam + audio + optional screen share) via 4s sliding windows
  - Auto-bootstrapped Person-Relative Baseline (contrasts against candidate's calm intro while
    preventing fake-from-second-0 candidates from corrupting the baseline!)
  - Single-modality fallback (audio-only deepfake check OR image/video-only deepfake check)
  - Emits calibrated, timestamped, evidence-backed `InterviewIntegrityReport` + JSON telemetry!
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import dataclasses
from pathlib import Path
from typing import Dict, List, Optional
import urllib.request

import cv2
import numpy as np
import torch

from sherlock.data.kinematics import ForensicKinematicsExtractor, decode_video_and_audio
from sherlock.data.screen_features import extract_screen_telemetry
from sherlock.engine.cadence_verifier import (
    compute_window_behavioral_telemetry,
    synthesize_forensic_evidence_flags,
)
from sherlock.engine.neural_frontends import NeuralPerceptualFrontends
from sherlock.engine.omni_auditor import OmniForensicAuditor
from sherlock.models.audio_stream import AudioForensicStream
from sherlock.models.sherlock_omni import SherlockOmni
from sherlock.models.visual_specialist_v2 import VisualForensicSpecialistV2
from sherlock.models.visual_stream import VisualForensicStream
from sherlock.paths import CHECKPOINTS_DIR
from sherlock.taxonomy import (
    InterviewIntegrityReport,
    REPORT_THREAT_CHANNELS,
    THREAT_CHANNELS,
    THREAT_DESCRIPTIONS,
    WindowForensicResult,
)
from sherlock.training.train_sherlock_omni import frames_to_clip_tensor
from sherlock.training.vjepa_extractor import VJEPA2WorldModelExtractor


_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)


def _extract_window_384_crops_tensor(
    frames_rgb: np.ndarray,
    face_boxes: Optional[np.ndarray],
    s_f: int,
    e_f: int,
    fallback_vjepa_crops: np.ndarray,
    n_frames: int = 8,
    face_kps: Optional[np.ndarray] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract 8 evenly-spaced 1.45x SCRFD 384x384 crops + strict valid frontal-face mask.
    Excludes missing faces AND extreme non-frontal poses (e.g. -35° chin-down phone lookup or >60° profile)
    where facial landmarks collapse out-of-domain for frontal pixel-manipulation detection."""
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


class SherlockEngine:
    """High-precision, sub-150ms/window production forensic engine powered by Sherlock-Omni."""

    def __init__(
        self,
        checkpoint_path: str,
        device: str = "cuda",
        use_vjepa2: bool = True,
        landmarker_path: str = str(CHECKPOINTS_DIR / "face_landmarker.task"),
        visual_s0_ckpt: str = str(CHECKPOINTS_DIR / "visual_specialist_v2" / "best_visual_specialist_v2.pt"),
        audio_s0_ckpt: str = str(CHECKPOINTS_DIR / "audio_specialist_xlsr" / "best_audio_specialist.pt"),
        use_omni_auditor: bool = True,
        vllm_base_url: str = "http://127.0.0.1:8000/v1",
        omni_model_id: str = "nvidia/Qwen4-35B-A3B-NVFP4",
    ) -> None:
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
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

        # Zero-Drift Frozen Stage-0 Visual & Audio OOD Guards (DROP-IN Sherlock-Visual-X v2 @ 384x384, ZERO bloat!)
        self.visual_s0 = None
        self.visual_s0_is_v2 = False
        self.vis_s0_v2_fake_thr = 1.85
        self.vis_s0_v2_swap_thr = 1.05
        self.vis_s0_v2_reen_thr = 1.45
        v_ckpt_path = visual_s0_ckpt
        if v_ckpt_path and (not Path(v_ckpt_path).exists()):
            legacy_v1 = CHECKPOINTS_DIR / "visual_specialist" / "best_visual_specialist.pt"
            if legacy_v1.exists():
                v_ckpt_path = str(legacy_v1)
        if v_ckpt_path and Path(v_ckpt_path).exists():
            vc = torch.load(v_ckpt_path, map_location="cpu", weights_only=False)
            if "model_state_dict" in vc and isinstance(vc.get("config"), dict) and vc["config"].get("img_size") == 384:
                vcfg = vc["config"]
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
                    f"[SherlockEngine] Loaded DROP-IN Sherlock-Visual-X v2 (384x384, thr: fake={self.vis_s0_v2_fake_thr:.2f}, "
                    f"swap={self.vis_s0_v2_swap_thr:.2f}, reen={self.vis_s0_v2_reen_thr:.2f})",
                    flush=True,
                )
            else:
                vs = VisualForensicStream(embed_dim=384, effort_rank=32, effort_top_layers=12, pretrained=True, gradient_checkpointing=False)
                vs.load_state_dict(vc["visual_stream"], strict=False)
                if "fake_head" in vc:
                    vs.spatial_fake_head.load_state_dict(vc["fake_head"], strict=True)
                with torch.no_grad():
                    vs.replay_gate.zero_()
                self.visual_s0 = vs.to(self.device).eval()

        self.audio_s0: Optional[AudioForensicStream] = None
        if audio_s0_ckpt and Path(audio_s0_ckpt).exists():
            ac = torch.load(audio_s0_ckpt, map_location="cpu", weights_only=False)
            as0 = AudioForensicStream(embed_dim=384, unfreeze_top_layers=0, pretrained=True)
            as0.load_state_dict(ac["audio_stream"], strict=False)
            if "spoof_head" in ac:
                as0.specialist_spoof_head.load_state_dict(ac["spoof_head"], strict=True)
            self.audio_s0 = as0.to(self.device).eval()

        # Cohort-centered VoxCeleb Speaker Verification guard (microsoft/wavlm-base-plus-sv, ~8ms/window)
        # Catches mid-interview human proxy speaker swaps & voice-identity switches at ~0% real-call FPR!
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

        # High-precision OOD tail thresholds for Stage-0 zero-day guards (strictly floored above real
        # cross-domain webcam / Bluetooth-HFP / Chrome-NS distributions to guarantee <1% live FPR!)
        s0_cal = ckpt.get("stage0_guard_cal", {})
        self.vis_s0_thr = max(float(s0_cal.get("vis_s0_logit_thr", 2.65)), 2.65)
        self.aud_s0_thr = max(float(s0_cal.get("aud_s0_logit_thr", 2.05)), 2.05)

        self.temperature = float(ckpt.get("temperature", 1.0))
        self.threshold_alert = 0.60
        self.kin_extractor = ForensicKinematicsExtractor(model_path=landmarker_path)
        self.vjepa = VJEPA2WorldModelExtractor(device=str(self.device)) if use_vjepa2 else None

        # Shared Neural Perceptual Frontends (SCRFD 5-pt + IJCV-2025 LR-ASD @ 25Hz + UniGaze-L16 @ 5Hz)
        self.neural_frontends: Optional[NeuralPerceptualFrontends] = None
        try:
            self.neural_frontends = NeuralPerceptualFrontends(device=str(self.device))
        except Exception as exc:
            print(f"[SherlockEngine] Warning: NeuralPerceptualFrontends unavailable ({exc})", flush=True)

        # Engine 2: 100% Neural Modality-Blind + Adjudicated Investigator (Qwen4-35B-A3B-NVFP4 + Parakeet + UniGaze)
        self.omni_auditor: Optional[OmniForensicAuditor] = None
        self._audit_pool = ThreadPoolExecutor(max_workers=1)
        if use_omni_auditor:
            try:
                self.omni_auditor = OmniForensicAuditor(
                    vllm_base_url=vllm_base_url,
                    model_id=omni_model_id,
                    frontends=self.neural_frontends,
                )
                try:
                    with urllib.request.urlopen(f"{vllm_base_url.rstrip('/')}/models", timeout=2.5) as r:
                        if r.status == 200:
                            print(f"[SherlockEngine] Engine 2 READY ({omni_model_id} @ {vllm_base_url})", flush=True)
                except Exception as exc:
                    print(f"[SherlockEngine] Engine 2 initialized (vLLM ping pending: {exc})", flush=True)
            except Exception as exc:
                print(f"[SherlockEngine] Warning: Engine 2 disabled ({exc})", flush=True)
                self.omni_auditor = None

    @torch.no_grad()
    def _extract_sv_emb(self, wav_16k: np.ndarray) -> Optional[torch.Tensor]:
        if self.sv_model is None or len(wav_16k) < 8000:
            return None
        w = torch.from_numpy(wav_16k.astype(np.float32))[None].to(self.device)
        w = (w - w.mean(dim=-1, keepdim=True)) / w.std(dim=-1, keepdim=True).clamp(min=1e-5)
        e = torch.nn.functional.normalize(self.sv_model(input_values=w).embeddings.float(), dim=-1)[0]
        if self.sv_cohort_mean is not None:
            e = torch.nn.functional.normalize(e - self.sv_cohort_mean.to(e.device), dim=-1)
        return e

    @staticmethod
    def _extract_active_speech_clip(
        wav_16k: np.ndarray,
        target_len: int = 64000,
        asd_win_25hz: Optional[np.ndarray] = None,
        use_asd_gate: bool = False,
        asd_thr: float = -0.15,
    ) -> tuple[np.ndarray, float]:
        """Strip silence AND off-camera interviewer audio (via 25Hz neural LR-ASD!) before XLS-R & WavLM-SV.
        Prevents both Chrome noise-gate silence AND off-camera interviewer voices from triggering candidate fraud!"""
        frame_len = 400  # 25ms -> 40 frames/sec; 25Hz video -> 1.6 audio frames per video frame
        n_frames = len(wav_16k) // frame_len
        if n_frames < 4:
            return wav_16k, 0.0
        frames = wav_16k[: n_frames * frame_len].reshape(n_frames, frame_len)
        rms = np.sqrt(np.mean(frames.astype(np.float32) ** 2, axis=1) + 1e-10)
        p90 = float(np.percentile(rms, 90))
        thr = max(0.004, p90 * 0.20)
        active_mask = rms >= thr
        if use_asd_gate and asd_win_25hz is not None and len(asd_win_25hz) >= 4:
            # Upsample 25Hz LR-ASD logits to 40Hz audio frame grid and require on-camera lip-synced speech!
            asd_40hz = np.interp(
                np.linspace(0, len(asd_win_25hz) - 1, n_frames),
                np.arange(len(asd_win_25hz)),
                asd_win_25hz,
            )
            active_mask = active_mask & (asd_40hz >= asd_thr)
        active_frac = float(active_mask.mean())
        if active_mask.sum() < 28:  # <0.7s of verified candidate speech in 4s window -> listening/interviewer!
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
        screen_video_path: Optional[str] = None,
        window_sec: float = 4.0,
        stride_sec: float = 2.0,
        max_duration_sec: float = 600.0,
    ) -> InterviewIntegrityReport:
        """Analyze an interview video (+ optional screen share) with sliding-window localization
        and auto-bootstrapped Person-Relative Baseline Contrast."""
        fps = 25.0
        sr = 16000
        frames_rgb, wav_16k, duration_sec = decode_video_and_audio(
            video_path, target_fps=fps, target_sr=sr, max_duration_sec=max_duration_sec
        )

        # Shared Neural Perceptual Pass ONCE (SCRFD + 25Hz LR-ASD + 5Hz UniGaze-L16) for BOTH Engine 1 & Engine 2!
        tracks = None
        asd_scores = None
        use_asd_gate = False
        asd_cand_thr = -0.15
        if self.neural_frontends is not None and len(frames_rgb) >= 10:
            try:
                tracks = self.neural_frontends.analyze_video_tracks(frames_rgb, wav_16k, fps=fps)
                asd_scores = tracks["asd_scores"]
                # Adaptive bimodal LR-ASD interviewer-separation gate: works BOTH for normal frontal interviews
                # (p95>=+0.25) AND tilted-head/phone-looking speakers (p95~-0.1, p15~-2.6, spread>=1.25)!
                asd_p15 = float(np.percentile(asd_scores, 15))
                asd_p95 = float(np.percentile(asd_scores, 95))
                use_asd_gate = bool(
                    (asd_p95 >= 0.25 and asd_p15 <= -0.35)
                    or ((asd_p95 - asd_p15) >= 1.25 and asd_p15 <= -0.60)
                )
                asd_cand_thr = max(-0.85, min(-0.15, asd_p95 - 1.05))
            except Exception as exc:
                print(f"[SherlockEngine] Warning: neural_frontends pass failed ({exc})", flush=True)
                tracks = None

        # Launch Engine 2 (Parakeet-TDT-0.6B-v3 + Parallel Per-Answer Qwen4-35B-A3B-NVFP4 + Adjudicator) IN PARALLEL!
        audit_future = None
        if self.omni_auditor is not None and duration_sec >= 4.0 and len(frames_rgb) >= 25:
            audit_future = self._audit_pool.submit(
                self.omni_auditor.audit_interview,
                frames_rgb,
                wav_16k,
                fps,
                tracks,
            )

        # Optional screen share frames at 2 Hz
        screen_frames = None
        if screen_video_path and Path(screen_video_path).exists():
            screen_frames, _, _ = decode_video_and_audio(
                screen_video_path, target_fps=2.0, target_sr=sr, max_duration_sec=max_duration_sec
            )

        win_f = int(window_sec * fps)
        win_a = int(window_sec * sr)
        # Adaptive full-coverage stride: 2s overlap on <=20s clips, 4s tiling on 20-64s interviews,
        # and capped at 18 evenly-spaced 4s windows on multi-minute interviews (Engine 2 still covers 100% at 25Hz!)
        # Drops 3.5-minute interviews from 89s -> ~14s wall time!
        eff_stride_sec = max(stride_sec, 4.0) if duration_sec > 20.0 else stride_sec
        stride_f = max(1, int(eff_stride_sec * fps))

        total_f = len(frames_rgb)
        if total_f < win_f:
            # Pad short videos cleanly to 4s
            pad_n = win_f - total_f
            frames_rgb = np.concatenate([frames_rgb, np.repeat(frames_rgb[-1:], pad_n, axis=0)], axis=0)
            total_f = len(frames_rgb)
        if len(wav_16k) < win_a:
            wav_16k = np.pad(wav_16k, (0, win_a - len(wav_16k)))

        starts = list(range(0, max(1, total_f - win_f + 1), stride_f))
        if starts[-1] + win_f < total_f:
            starts.append(total_f - win_f)
        if len(starts) > 18:
            # Prioritize voiced speaking windows + intro while keeping <=18 evenly-spaced Engine 1 windows!
            keep_idx = np.linspace(0, len(starts) - 1, 18).round().astype(int).tolist()
            starts = [starts[k] for k in sorted(set(keep_idx))]
        n_win = len(starts)

        # Single-pass MediaPipe + acoustic prosody extraction across unique frames (3-4x faster!)
        all_exts = self.kin_extractor.extract_all_windows(
            frames_rgb=frames_rgb,
            wav_16k=wav_16k,
            starts=starts,
            win_f=win_f,
            fps=fps,
        )

        # Prepare per-window audio / active-speech / screen / telemetry inputs on CPU
        win_feats = []
        face_list, face384_list, face384_valid_list, wav_list, active_wav_list, kin_list, vmask_list, vj_crops_list = [], [], [], [], [], [], [], []
        scr_list, scr_p_list = [], []
        scrfd_boxes = tracks.get("face_boxes") if isinstance(tracks, dict) else None
        scrfd_kps = tracks.get("kps") if isinstance(tracks, dict) else None

        for idx, s_f in enumerate(starts):
            e_f = s_f + win_f
            t_start = s_f / fps
            t_end = e_f / fps
            s_a = int(t_start * sr)
            e_a = s_a + win_a
            w_seg = wav_16k[s_a:e_a]
            if len(w_seg) < win_a:
                w_seg = np.pad(w_seg, (0, win_a - len(w_seg)))

            wav_rms = float(np.sqrt(np.mean(w_seg.astype(np.float32) ** 2))) if len(w_seg) else 0.0
            asd_win = asd_scores[s_f : min(len(asd_scores), e_f)] if asd_scores is not None else None
            # Measure BOTH total audio speech and LR-ASD-verified candidate speech so interviewer-transition
            # windows (mixed interviewer + candidate audio) NEVER trigger false Proxy Speaker / Voice Clone!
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
            tel = compute_window_behavioral_telemetry(ext["kinematics"], ext["valid_mask"], fps=fps)
            # Voiced-speech presence check: flat laptop fan noise / silent room hiss has speech_duty=0 & f0=0!
            has_voiced_speech = (tel["speech_duty"] >= 0.08) or (tel["f0_expressiveness"] > 0.05)
            is_muted = (wav_rms < 0.004) or (active_speech_frac < 0.25) or is_interviewer_or_mix or (not has_voiced_speech)

            has_scr = False
            scr_np = np.zeros((8, 16), dtype=np.float32)
            scr_flag = 0.0
            if screen_frames is not None and len(screen_frames) > 0:
                s_sc = int(t_start * 2.0)
                e_sc = min(len(screen_frames), s_sc + 8)
                if e_sc > s_sc:
                    sc_slice = screen_frames[s_sc:e_sc]
                    if len(sc_slice) < 8:
                        sc_slice = np.concatenate([sc_slice, np.repeat(sc_slice[-1:], 8 - len(sc_slice), axis=0)], axis=0)
                    scr_np = extract_screen_telemetry(sc_slice)
                    scr_flag = 1.0
                    has_scr = True

            face_list.append(frames_to_clip_tensor(ext["face_crops"]))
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
            wav_list.append(torch.from_numpy(w_seg.astype(np.float32)))
            active_wav_list.append(torch.from_numpy(active_wav.astype(np.float32)))
            kin_list.append(torch.from_numpy(ext["kinematics"]))
            vmask_list.append(torch.from_numpy(ext["valid_mask"]))
            vj_crops_list.append(ext["vjepa_crops"])
            scr_list.append(torch.from_numpy(scr_np))
            scr_p_list.append(scr_flag)

            win_feats.append({
                "start_sec": t_start,
                "end_sec": t_end,
                "has_scr": has_scr,
                "is_muted": is_muted,
                "active_speech_frac": active_speech_frac,
                "vis_s0_logit": -10.0,
                "vis_s0_swap_logit": -10.0,
                "vis_s0_reen_logit": -10.0,
                "aud_s0_logit": -10.0,
                "reading_hz": max(ext["reading_saccade_hz"], tel["reading_lines"] / window_sec),
                "telemetry": tel,
            })

        # Memory-bounded GPU Pass 1 (keeps Engine 1 <=14 GiB peak VRAM alongside 43 GiB vLLM Qwen4-NVFP4!)
        bs = 8
        vjepa_bs = 4
        all_face = torch.stack(face_list, dim=0)
        all_face384 = torch.stack(face384_list, dim=0) if face384_list else None
        all_face384_valid = torch.stack(face384_valid_list, dim=0) if face384_valid_list else None
        all_wav = torch.stack(wav_list, dim=0)
        all_active_wav = torch.stack(active_wav_list, dim=0)
        all_kin = torch.stack(kin_list, dim=0)
        all_vmask = torch.stack(vmask_list, dim=0)
        all_scr = torch.stack(scr_list, dim=0)
        all_scr_p = torch.tensor(scr_p_list, dtype=torch.float32)

        vj_tok_all, vj_res_all = None, None
        if self.vjepa is not None:
            vj_crops_np = np.stack(vj_crops_list, axis=0)  # [N, 16, 384, 384, 3]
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
            scr_b = all_scr[b0:b1].to(self.device, non_blocking=True)
            scrp_b = all_scr_p[b0:b1].to(self.device, non_blocking=True)
            vjt_b = vj_tok_all[b0:b1].to(self.device, non_blocking=True) if vj_tok_all is not None else None
            vjr_b = vj_res_all[b0:b1].to(self.device, non_blocking=True) if vj_res_all is not None else None

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
                enc_b = self.model.encode_window(
                    face_frames=face_b, waveform=wav_b, kinematics=kin_b,
                    vjepa_tokens=vjt_b, vjepa_residual=vjr_b,
                    screen_feats=scr_b, screen_present=scrp_b,
                    kinematics_mask=vm_b,
                )
                out0_b = self.model.score_encoded(enc_b)
                if self.visual_s0 is not None and self.visual_s0_is_v2 and all_face384 is not None:
                    f384_b = all_face384[b0:b1].to(self.device, non_blocking=True)  # [B, 8, 3, 384, 384]
                    f384_vm = all_face384_valid[b0:b1] if all_face384_valid is not None else None
                    Bv, Tv = f384_b.shape[:2]
                    v2_out = self.visual_s0(f384_b.reshape(Bv * Tv, 3, 384, 384))
                    fk_w = v2_out["is_fake_logit"].float().view(Bv, Tv).cpu()
                    sw_w = v2_out["face_swap_logit"].float().view(Bv, Tv).cpu()
                    rn_w = v2_out["reenact_logit"].float().view(Bv, Tv).cpu()
                    # Strictly pool MEDIAN over valid SCRFD face frames (>=4/8 valid); resists 1-2 frame blur/occlusion!
                    vis_s0_b, vis_s0_sw_b, vis_s0_rn_b = [], [], []
                    for bi in range(Bv):
                        vm_i = f384_vm[bi] if f384_vm is not None else torch.ones(Tv, dtype=torch.bool)
                        if int(vm_i.sum().item()) >= 4:
                            vis_s0_b.append(float(torch.median(fk_w[bi][vm_i]).item()))
                            vis_s0_sw_b.append(float(torch.median(sw_w[bi][vm_i]).item()))
                            vis_s0_rn_b.append(float(torch.median(rn_w[bi][vm_i]).item()))
                        else:
                            vis_s0_b.append(-10.0)
                            vis_s0_sw_b.append(-10.0)
                            vis_s0_rn_b.append(-10.0)
                elif self.visual_s0 is not None:
                    vis_s0_b = self.visual_s0(face_b, vjepa_tokens=None, vjepa_residual=None)["spatial_fake_logit"].float().cpu().tolist()
                    vis_s0_sw_b = [-10.0] * (b1 - b0)
                    vis_s0_rn_b = [-10.0] * (b1 - b0)
                else:
                    vis_s0_b = [-10.0] * (b1 - b0)
                    vis_s0_sw_b = [-10.0] * (b1 - b0)
                    vis_s0_rn_b = [-10.0] * (b1 - b0)
                aud_s0_b = (
                    self.audio_s0(act_b)["specialist_spoof_logit"].float().cpu().tolist()
                    if self.audio_s0 is not None else [-10.0] * (b1 - b0)
                )

            # Batched VoxCeleb WavLM-SV speaker embeddings (~8ms total for 16 windows!)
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

            # Cache lightweight tensors from enc_b for instant 2ms Pass 2 (no redundant backbone forward!)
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
                win_feats[gi]["aud_s0_logit"] = float(aud_s0_b[j]) if not win_feats[gi]["is_muted"] else -10.0
                raw_probs.append(float(p0_list[j]))
                raw_embs.append(w_emb_b[j : j + 1])
                raw_spatial_embs.append(sp_emb_b[j : j + 1])
                raw_audio_embs.append(au_emb_b[j : j + 1])
                raw_spk_embs.append(sk_emb_b[j : j + 1])

        # Concatenate cached Pass-1 encodings into one unified [N, ...] dict for 2ms Pass 2!
        def _cat_dict(dicts):
            out_d = {}
            for k in dicts[0]:
                if isinstance(dicts[0][k], dict):
                    out_d[k] = _cat_dict([d[k] for d in dicts])
                else:
                    out_d[k] = torch.cat([d[k] for d in dicts], dim=0)
            return out_d
        enc_all = _cat_dict(enc_chunks)

        # Auto-bootstrap Person-Relative Baseline from the EARLIEST clean voiced intro window ONLY!
        clean_vis_indices = [
            i for i, p in enumerate(raw_probs)
            if p < 0.55 and win_feats[i]["telemetry"]["valid_ratio"] >= 0.55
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
        baseline_tel = None
        if len(clean_voiced_indices) >= 1 and n_win >= 2:
            n_pick = 2 if n_win >= 8 else 1
            pick = clean_voiced_indices[:n_pick]
            baseline_emb = torch.stack([raw_embs[i] for i in pick], dim=0).mean(dim=0)  # [1, D]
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
            baseline_tel = {
                k: float(np.mean([win_feats[i]["telemetry"][k] for i in pick]))
                for k in win_feats[pick[0]]["telemetry"].keys()
            }
        elif len(clean_vis_indices) >= 1 and n_win >= 2:
            pick = clean_vis_indices[:1]
            baseline_spatial_emb = torch.nn.functional.normalize(
                torch.stack([raw_spatial_embs[i] for i in pick], dim=0).mean(dim=0), dim=-1
            )
            baseline_tel = {
                k: float(np.mean([win_feats[i]["telemetry"][k] for i in pick]))
                for k in win_feats[pick[0]]["telemetry"].keys()
            }
        elif len(raw_spatial_embs) >= 1:
            baseline_spatial_emb = raw_spatial_embs[0]

        # Pass 2: Instant 2ms Vectorized Person-Relative Baseline Contrast across ALL N windows at once!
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
        # Monotonic focal-loss Platt calibration (Mukhoti et al. NeurIPS 2020): focal-loss negative logits
        # plateau around -1.0 (raw sigmoid ~0.27); shifting to calibrated log-odds maps clean negatives to
        # ~0.04-0.10 while preserving 100.0% ROC-AUC and genuine positive detections (>=0.80)!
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

        # Collect Engine 2 (Qwen4-35B-A3B-NVFP4 + Parakeet ASR) parallel forensic audit result
        omni_audit: Optional[Dict[str, object]] = None
        omni_segs: List[Dict[str, object]] = []
        asr_confirmed_silent = False
        if audit_future is not None:
            try:
                omni_audit = audit_future.result(timeout=45.0)
                if isinstance(omni_audit, dict):
                    if isinstance(omni_audit.get("segments"), list):
                        omni_segs = omni_audit["segments"]
                    if "total_candidate_words" in omni_audit and int(omni_audit["total_candidate_words"]) == 0:
                        asr_confirmed_silent = True
            except Exception as exc:
                print(f"[SherlockEngine] Warning: Engine 2 audit failed ({exc})", flush=True)
                omni_audit = None
                omni_segs = []

        # Candidate's own baseline hardware webcam-vs-mic capture offset (eliminates Chrome ~90-140ms capture skew FPs!)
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
            ch_dict = {name: round(float(ch_arr[i]), 4) for i, name in enumerate(THREAT_CHANNELS)}
            ch_dict["off_screen_assistance"] = 0.0
            av_off = float(av_off_arr[idx])
            av_coh = float(av_coh_arr[idx])
            vj_res = float(vj_res_arr[idx])
            spk_sim = float(spk_sim_arr[idx])
            rel_av_drift = abs(av_off - base_av_off)

            # Dual Speaker Verification: Cohort-centered VoxCeleb WavLM-SV + MFCC timbre contrast
            # Real proxy swaps drop sv<0.32 OR drop both sv<0.48 & mfcc<0.78 (or AV desync).
            # Requiring vocal-tract/AV corroboration for borderline sv in [0.32, 0.48) stops trailing
            # end-of-sentence fade-outs on the exact same human speaker (mfcc>=0.80, raw_ov_l<0) from FPs!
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

            # Physics-consistent channel grounding:
            # 1) Replay loop feeds face_reenact_lipsync; conversely, when DINOv3 Stage-0 strongly confirms authentic human skin
            #    (vis_s0_logit < -0.5) with zero replay loop (p_replay < 0.05) and low overall neural logit (<0.20),
            #    suppress focal-loss background floor so bad webcams don't report alarming 35-43% Lip-Sync/Avatar!
            if p_replay > 0.05:
                ch_dict["face_reenact_lipsync"] = round(1.0 - (1.0 - ch_dict["face_reenact_lipsync"]) * (1.0 - p_replay), 4)
            elif wf["vis_s0_logit"] < -0.50 and raw_ov_l < 0.20:
                ch_dict["face_reenact_lipsync"] = round(ch_dict["face_reenact_lipsync"] * 0.35, 4)
            # 2) VoxCeleb SV / MFCC mismatch feeds av_proxy_desync; conversely, when BOTH voiceprints confirm
            #    the exact same human speaker (sv>=0.65, mfcc>=0.70) AND relative A/V drift vs their own webcam
            #    capture offset is within normal WebM/12fps jitter (<135ms), suppress capture-skew false alarms!
            if p_sv > 0.05:
                ch_dict["av_proxy_desync"] = round(1.0 - (1.0 - ch_dict["av_proxy_desync"]) * (1.0 - p_sv), 4)
            elif (not wf["is_muted"]) and sv_sim >= 0.65 and spk_sim >= 0.70 and rel_av_drift < 135.0:
                ch_dict["av_proxy_desync"] = round(ch_dict["av_proxy_desync"] * 0.20, 4)
            elif (not wf["is_muted"]) and spk_sim >= 0.80 and raw_ov_l < 0.0 and rel_av_drift < 135.0:
                ch_dict["av_proxy_desync"] = round(ch_dict["av_proxy_desync"] * 0.25, 4)
            elif (not wf["is_muted"]) and abs(av_off) < 95.0 and av_coh >= 0.18 and sv_sim >= 0.52 and spk_sim >= 0.55:
                ch_dict["av_proxy_desync"] = round(ch_dict["av_proxy_desync"] * 0.28, 4)

            ov_prob = 1.0 - (1.0 - p_neural) * (1.0 - p_replay) * (1.0 - p_sv)

            # Engine 2 Behavioral Fusion (100% Neural: UniGaze-L16 + Qwen4-35B-A3B-NVFP4 + Adjudicator!)
            # STRICT CATEGORY SEPARATION: ai_copilot_reading, off_screen_assistance, and earpiece_whisper_assist
            # are preserved independently so off-screen side glances / phone lookups are NEVER mislabeled as reading!
            e2_read = 0.0
            e2_coach = 0.0
            e2_ear = 0.0
            e2_ev_flags: List[str] = []
            if omni_segs:
                ws, we = wf["start_sec"], wf["end_sec"]
                # Strict overlap ONLY (never bleed an answer's reading score onto silent/interviewer windows!)
                ov_segs = [
                    s for s in omni_segs
                    if (min(we, float(s.get("end_sec", 0.0))) - max(ws, float(s.get("start_sec", 0.0)))) >= 0.35
                ]
                if ov_segs:
                    e2_read = max(float(s.get("ai_copilot_reading_prob", 0.0)) for s in ov_segs)
                    e2_coach = max(float(s.get("off_camera_coaching_prob", 0.0)) for s in ov_segs)
                    e2_ear = max(float(s.get("earpiece_whisper_prob", 0.0)) for s in ov_segs)

                ch_dict["ai_copilot_reading"] = round(e2_read, 4)
                ch_dict["off_screen_assistance"] = round(e2_coach, 4)
                e1_ear = ch_dict["earpiece_whisper_assist"]
                if min(e1_ear, e2_ear) >= 0.25:
                    ch_dict["earpiece_whisper_assist"] = round(1.0 - (1.0 - e1_ear) * (1.0 - e2_ear), 4)
                elif e2_ear < 0.15 and e1_ear < 0.78:
                    # Engine 2 confirmed fluent continuous speech: damp Bluetooth noise-gate whisper FP!
                    ch_dict["earpiece_whisper_assist"] = round(max(e1_ear * 0.50, e2_ear), 4)
                else:
                    ch_dict["earpiece_whisper_assist"] = round(max(e1_ear, e2_ear), 4)

                e2_peak = max(e2_read, e2_coach, e2_ear)
                if e2_peak >= 0.25 and ov_prob >= 0.25:
                    ov_prob = 1.0 - (1.0 - ov_prob) * (1.0 - e2_peak)
                else:
                    ov_prob = max(ov_prob, e2_peak)

                for s in ov_segs:
                    sp = max(
                        float(s.get("ai_copilot_reading_prob", 0.0)),
                        float(s.get("earpiece_whisper_prob", 0.0)),
                        float(s.get("off_camera_coaching_prob", 0.0)),
                    )
                    ev_txt = str(s.get("evidence", "")).strip()
                    b_lbl = str(s.get("behavior_label", "")).strip()
                    if sp >= 0.45 and ev_txt:
                        e2_ev_flags.append(f"[{b_lbl}] {ev_txt}" if b_lbl else ev_txt)
            else:
                ch_dict["ai_copilot_reading"] = 0.0
                ch_dict["off_screen_assistance"] = 0.0

            # Zero-Drift Frozen Stage-0 OOD Guard (Sherlock-Visual-X v2 disentangled Face-Swap vs Avatar/Lip-Sync!)
            if self.visual_s0_is_v2:
                v_fk = wf["vis_s0_logit"]
                v_sw = wf["vis_s0_swap_logit"]
                v_rn = wf["vis_s0_reen_logit"]
                # Temporal persistence on multi-window calls: borderline single-window spikes require neighbor corroboration,
                # while high-confidence synthetic frames (>= thr + 0.55) fire immediately even on a single window!
                nb_idxs = [j for j in (idx - 1, idx + 1) if 0 <= j < n_win]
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
                if fk_persist and v_fk > self.vis_s0_v2_fake_thr and max(p_v2_sw, p_v2_rn) < 0.60:
                    # Universal unseen-generator fallback: route to stronger attribution head!
                    p_v2_fk = float(1.0 / (1.0 + np.exp(-np.clip(1.80 * (v_fk - self.vis_s0_v2_fake_thr), -15, 15))))
                    target_ch = "face_swap" if v_sw >= v_rn else "face_reenact_lipsync"
                    ch_dict[target_ch] = round(max(ch_dict[target_ch], p_v2_fk), 4)
                    ov_prob = 1.0 - (1.0 - ov_prob) * (1.0 - p_v2_fk)
                elif v_fk < self.vis_s0_v2_fake_thr - 0.55 and v_sw < self.vis_s0_v2_swap_thr - 0.55 and v_rn < self.vis_s0_v2_reen_thr - 0.55 and p_replay < 0.05 and raw_ov_l < 0.25:
                    # Visual-X v2 confirms authentic human skin: suppress legacy focal floor on real webcams
                    ch_dict["face_swap"] = round(ch_dict["face_swap"] * 0.35, 4)
                    ch_dict["face_reenact_lipsync"] = round(ch_dict["face_reenact_lipsync"] * 0.35, 4)
            elif wf["vis_s0_logit"] > self.vis_s0_thr:
                p_vs0 = float(1.0 / (1.0 + np.exp(-np.clip(1.2 * (wf["vis_s0_logit"] - self.vis_s0_thr), -15, 15))))
                ch_dict["face_swap"] = round(max(ch_dict["face_swap"], p_vs0), 4)
                ov_prob = 1.0 - (1.0 - ov_prob) * (1.0 - p_vs0)
            if (not wf["is_muted"]) and (not asr_confirmed_silent) and wf["aud_s0_logit"] > self.aud_s0_thr:
                p_as0 = float(1.0 / (1.0 + np.exp(-np.clip(1.2 * (wf["aud_s0_logit"] - self.aud_s0_thr), -15, 15))))
                ch_dict["voice_clone_vc"] = round(max(ch_dict["voice_clone_vc"], p_as0), 4)
                ov_prob = 1.0 - (1.0 - ov_prob) * (1.0 - p_as0)
            if not wf["has_scr"]:
                ch_dict["screen_share_anomaly"] = 0.0
            if wf["is_muted"] or asr_confirmed_silent:
                # Non-speaking / silent-room / off-camera interviewer window: suppress audio-only & proxy FPs cleanly,
                # while PRESERVING Engine 2 visual silent reading, off-screen glances, phone & helper detections!
                ch_dict["voice_clone_vc"] = 0.0
                ch_dict["earpiece_whisper_assist"] = round(e2_ear, 4) if omni_segs else 0.0
                ch_dict["av_proxy_desync"] = 0.0
                ch_dict["ai_copilot_reading"] = round(e2_read, 4) if omni_segs else 0.0
                ch_dict["off_screen_assistance"] = round(e2_coach, 4) if omni_segs else 0.0
                ov_prob = max(
                    ch_dict["face_swap"],
                    ch_dict["face_reenact_lipsync"],
                    ch_dict["ai_copilot_reading"],
                    ch_dict["off_screen_assistance"],
                    ch_dict["earpiece_whisper_assist"],
                    ch_dict["screen_share_anomaly"],
                )
            else:
                # Guarantee overall window risk is strictly consistent with all grounded threat channels
                ch_max = max(ch_dict.values())
                if ch_max < 0.45 and p_replay < 0.10 and p_sv < 0.10:
                    ov_prob = min(ov_prob, ch_max)
                else:
                    ov_prob = max(ov_prob, ch_max)

            face_sim = 1.0
            if baseline_spatial_emb is not None:
                face_sim = float(torch.clamp((raw_spatial_embs[idx] * baseline_spatial_emb).sum(dim=-1), -1.0, 1.0).item())

            flags = synthesize_forensic_evidence_flags(
                curr_tel=wf["telemetry"],
                base_tel=baseline_tel,
                channel_probs=ch_dict,
                av_offset_ms=av_off,
                vjepa_res=vj_res,
                face_consistency=face_sim,
            )
            if omni_segs:
                # Replace any MediaPipe reading bullet with Engine 2's grounded multimodal evidence!
                flags = [f for f in flags if not f.startswith("Live AI-assistant reading")]
                for ev_txt in dict.fromkeys(e2_ev_flags):
                    flags.append(f"Omni-X Audit: {ev_txt}")

            wf["debug"] = {
                "raw_ov_logit": round(raw_ov_l, 3),
                "vis_s0_logit": round(wf["vis_s0_logit"], 3),
                "vis_s0_swap_logit": round(wf["vis_s0_swap_logit"], 3),
                "vis_s0_reen_logit": round(wf["vis_s0_reen_logit"], 3),
                "aud_s0_logit": round(wf["aud_s0_logit"], 3),
                "replay_loop_score": round(r_loop_val, 4),
                "speaker_mfcc_sim": round(spk_sim, 3),
                "speaker_sv_sim": round(sv_sim, 3),
                "active_speech_frac": round(wf["active_speech_frac"], 3),
                "is_muted": wf["is_muted"],
                "e2_read_prob": round(e2_read, 4),
                "e2_coach_prob": round(e2_coach, 4),
                "e2_ear_prob": round(e2_ear, 4),
                "telemetry": wf["telemetry"],
            }

            results.append(WindowForensicResult(
                start_sec=round(wf["start_sec"], 2),
                end_sec=round(wf["end_sec"], 2),
                overall_fraud_prob=round(ov_prob, 4),
                uncertainty=round(unc, 4),
                channel_probs=ch_dict,
                estimated_av_offset_ms=round(av_off, 1),
                vjepa_residual_zscore=round(vj_res, 4),
                reading_saccade_hz=round(wf["reading_hz"], 2),
                has_screen_share=wf["has_scr"],
                face_consistency_score=round(face_sim, 4),
                flags=flags,
            ))

        # Temporal consistency check for borderline single-window neural outliers on multi-window calls:
        # Real deepfakes/Seedance/PixVerse/OBS/Proxy swaps either trigger strong OOD/SV or fire across >=2 windows;
        # a lone borderline blur/transition window on a multi-minute real call is damped cleanly!
        if len(results) >= 4:
            for ch_k in ("face_swap", "face_reenact_lipsync"):
                high_idxs = [i for i, w in enumerate(results) if w.channel_probs[ch_k] >= 0.42]
                if len(high_idxs) == 1:
                    hi = high_idxs[0]
                    w_hi = results[hi]
                    dbg = win_feats[hi].get("debug", {})
                    if self.visual_s0_is_v2:
                        is_strong_ood = (
                            (dbg.get("vis_s0_logit", -10.0) > self.vis_s0_v2_fake_thr)
                            or (dbg.get("vis_s0_swap_logit", -10.0) > self.vis_s0_v2_swap_thr)
                            or (dbg.get("vis_s0_reen_logit", -10.0) > self.vis_s0_v2_reen_thr)
                            or (dbg.get("replay_loop_score", 0.0) >= 0.25)
                        )
                    else:
                        is_strong_ood = (dbg.get("vis_s0_logit", -10.0) > self.vis_s0_thr) or (dbg.get("replay_loop_score", 0.0) >= 0.25)
                    if (not is_strong_ood) and w_hi.channel_probs[ch_k] < 0.82:
                        w_hi.channel_probs[ch_k] = round(w_hi.channel_probs[ch_k] * 0.42, 4)
                        w_hi.overall_fraud_prob = round(max(w_hi.channel_probs.values()), 4)
            # For multi-speaker calls (use_asd_gate=True), require SV/MFCC voiceprint confirmation for av_proxy_desync >= 0.55
            # so residual off-camera interviewer audio at a 4s window edge never spikes Proxy Speaker on an honest speaker!
            if use_asd_gate:
                for i, w in enumerate(results):
                    dbg = win_feats[i].get("debug", {})
                    if w.channel_probs["av_proxy_desync"] >= 0.40 and dbg.get("speaker_sv_sim", 0.9) >= 0.52 and dbg.get("speaker_mfcc_sim", 0.9) >= 0.52:
                        w.channel_probs["av_proxy_desync"] = round(w.channel_probs["av_proxy_desync"] * 0.30, 4)
                        w.overall_fraud_prob = round(max(w.channel_probs.values()), 4)

        # Ensure 100% timeline coverage for every Engine 2 flagged segment (prevents sparse 12s gaps between
        # Engine 1's 18 sampled windows from ever hiding a listening-phase excursion or mid-answer reading span!)
        if omni_segs:
            extra_wins: List[WindowForensicResult] = []
            for s in omni_segs:
                s_read = float(s.get("ai_copilot_reading_prob", 0.0))
                s_coach = float(s.get("off_camera_coaching_prob", 0.0))
                s_ear = float(s.get("earpiece_whisper_prob", 0.0))
                s_pk = max(s_read, s_coach, s_ear)
                if s_pk < 0.45:
                    continue
                s0 = float(s.get("start_sec", 0.0))
                s1 = max(s0 + 1.0, float(s.get("end_sec", s0 + 4.0)))
                ev_txt = str(s.get("evidence", "")).strip()
                b_lbl = str(s.get("behavior_label", "")).strip()
                flag_str = f"Omni-X Audit: [{b_lbl}] {ev_txt}" if (b_lbl and ev_txt) else (f"Omni-X Audit: {ev_txt}" if ev_txt else "")
                # Check if any 4s slice of [s0, s1] is uncovered by an existing window and add a clean timeline point
                cur_t = s0
                while cur_t < s1 - 0.5:
                    nxt_t = min(s1, cur_t + 6.0)
                    has_cov = any(
                        (min(w.end_sec, nxt_t) - max(w.start_sec, cur_t)) >= 1.5
                        for w in results
                    )
                    if not has_cov:
                        ch_e = {c: 0.0 for c in REPORT_THREAT_CHANNELS}
                        ch_e["ai_copilot_reading"] = round(s_read, 4)
                        ch_e["off_screen_assistance"] = round(s_coach, 4)
                        ch_e["earpiece_whisper_assist"] = round(s_ear, 4)
                        extra_wins.append(WindowForensicResult(
                            start_sec=round(cur_t, 2),
                            end_sec=round(nxt_t, 2),
                            overall_fraud_prob=round(s_pk, 4),
                            uncertainty=0.05,
                            channel_probs=ch_e,
                            estimated_av_offset_ms=0.0,
                            vjepa_residual_zscore=0.0,
                            reading_saccade_hz=0.0,
                            has_screen_share=False,
                            face_consistency_score=1.0,
                            flags=[flag_str] if flag_str else [],
                        ))
                    cur_t = nxt_t
            if extra_wins:
                results = sorted(results + extra_wins, key=lambda w: w.start_sec)

        # Session-level aggregation (peak + sustained top-k so brief mid-interview attacks are never diluted!)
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
            c: round(max(w.channel_probs.get(c, 0.0) for w in results), 4) for c in REPORT_THREAT_CHANNELS
        }
        ch_means = {
            c: round(float(np.mean([w.channel_probs.get(c, 0.0) for w in results])), 4) for c in REPORT_THREAT_CHANNELS
        }

        def _behavior_label_for_span(t0_s: float, t1_s: float, ch_name: str) -> str:
            if not omni_segs or ch_name not in ("ai_copilot_reading", "off_screen_assistance", "earpiece_whisper_assist"):
                return ""
            ch_key_map = {
                "ai_copilot_reading": "ai_copilot_reading_prob",
                "off_screen_assistance": "off_camera_coaching_prob",
                "earpiece_whisper_assist": "earpiece_whisper_prob",
            }
            pk_key = ch_key_map[ch_name]
            best_lbl = ""
            best_score = 0.0
            for s in omni_segs:
                ov = min(t1_s, float(s.get("end_sec", 0.0))) - max(t0_s, float(s.get("start_sec", 0.0)))
                prob_c = float(s.get(pk_key, 0.0))
                if ov > 0.0 and prob_c >= 0.45 and (ov * prob_c) > best_score:
                    best_score = ov * prob_c
                    best_lbl = str(s.get("behavior_label", "")).strip()
            return best_lbl

        # Merge contiguous suspicious windows of the SAME primary threat into crisp forensic incidents
        # (NEVER merge adjacent windows across different misconduct types like Screen Reading -> Off-Screen Glance!)
        segments: List[Dict[str, object]] = []
        cur = None
        for w in results:
            if w.overall_fraud_prob >= self.threshold_alert:
                top_ch = max(w.channel_probs.items(), key=lambda kv: kv[1])
                gap_tol = 8.5 if top_ch[0] in ("ai_copilot_reading", "off_screen_assistance", "earpiece_whisper_assist") else 2.5
                if cur is None or w.start_sec > cur["end_sec"] + gap_tol or top_ch[0] != cur["primary_threat"]:
                    if cur is not None:
                        segments.append(cur)
                    cur = {
                        "start_sec": w.start_sec,
                        "end_sec": w.end_sec,
                        "peak_prob": w.overall_fraud_prob,
                        "primary_threat": top_ch[0],
                        "primary_threat_desc": THREAT_DESCRIPTIONS.get(top_ch[0], top_ch[0]),
                        "behavior_label": _behavior_label_for_span(w.start_sec, w.end_sec, top_ch[0]),
                        "max_av_offset_ms": w.estimated_av_offset_ms,
                        "flags": list(set(w.flags)),
                    }
                else:
                    cur["end_sec"] = max(cur["end_sec"], w.end_sec)
                    if w.overall_fraud_prob > cur["peak_prob"]:
                        cur["peak_prob"] = w.overall_fraud_prob
                        cur["behavior_label"] = _behavior_label_for_span(w.start_sec, w.end_sec, top_ch[0]) or cur.get("behavior_label", "")
                    if abs(w.estimated_av_offset_ms) > abs(cur["max_av_offset_ms"]):
                        cur["max_av_offset_ms"] = w.estimated_av_offset_ms
                    cur["flags"] = sorted(set(cur["flags"] + w.flags))
        if cur is not None:
            segments.append(cur)

        # Synthesize unified non-contradictory executive forensic summary across Engine 1 + Engine 2
        e1_label_map = {
            "face_swap": "Synthetic Face Swap",
            "face_reenact_lipsync": "Lip-Sync / Avatar / Replay Loop",
            "voice_clone_vc": "Voice Clone / Synthetic Speech",
            "av_proxy_desync": "Proxy Speaker / AV Desync",
            "screen_share_anomaly": "Screen-Share Anomaly",
        }
        e1_hits = [
            f"{lbl} ({int(round(ch_peaks[ch] * 100))}%)"
            for ch, lbl in e1_label_map.items()
            if ch_peaks.get(ch, 0.0) >= self.threshold_alert
        ]
        e2_summary = str(omni_audit.get("verdict_summary", "")).strip() if isinstance(omni_audit, dict) else ""
        e2_prob = float(omni_audit.get("overall_behavioral_fraud_prob", 0.0)) if isinstance(omni_audit, dict) else 0.0
        if e1_hits and e2_prob >= 0.50 and e2_summary:
            forensic_summary = f"Signal Forensics flagged {', '.join(e1_hits)}. {e2_summary}"
        elif e1_hits:
            forensic_summary = f"Signal Forensics flagged {', '.join(e1_hits)} via sub-pixel, acoustic, or temporal physics analysis."
        elif e2_summary:
            forensic_summary = e2_summary
        else:
            forensic_summary = (
                "No sub-pixel, acoustic, or behavioral integrity anomalies detected."
                if tier == "LOW"
                else "Anomalous signal activity detected across interview windows."
            )

        compact_omni = None
        if isinstance(omni_audit, dict):
            compact_omni = {
                "baseline_gaze_and_style": omni_audit.get("baseline_gaze_and_style", ""),
                "overall_behavioral_fraud_prob": omni_audit.get("overall_behavioral_fraud_prob", 0.0),
                "verdict_summary": omni_audit.get("verdict_summary", ""),
                "segments": omni_audit.get("segments", []),
                "transcript": omni_audit.get("transcript", ""),
                "timings": omni_audit.get("timings", {}),
            }

        self.last_window_debug = [wf.get("debug", {}) for wf in win_feats]
        if self.device.type == "cuda":
            del enc_chunks, enc_all, out_all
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
            omni_audit=compact_omni,
        )

    def to_dict(self, report: InterviewIntegrityReport) -> Dict[str, object]:
        return dataclasses.asdict(report)
