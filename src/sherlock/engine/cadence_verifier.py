"""Layer-2 Session-Level Forensic Spy Cadence & Person-Drift Verifier.

Complements Layer-1 `SherlockOmni` neural inference with interpretable, domain-agnostic
cross-window forensic checks designed to catch skilled human actors who try to read live
AI assistants casually (without obvious off-screen glances) or loop virtual cameras:
  1. Person-Relative Intro vs. Answer Behavioral Drift (blink suppression, eye-head rigidity,
     horizontal reading-saccade spike, prosodic pitch flattening relative to candidate's own intro)
  2. LLM-Latency Stall -> Hyper-Fluent Delivery Burst detector
  3. Cross-Window Intermittent Cheating Burst Localization (catches 6-10s cheats in 30m interviews)
  4. Human-readable Forensic Spy Evidence Dossier for every flagged segment.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np


def compute_window_behavioral_telemetry(kin: np.ndarray, valid_mask: np.ndarray, fps: float = 25.0) -> Dict[str, float]:
    """Extract interpretable physical, oculomotor-reading & prosodic invariants from a [T, 48] 25Hz window."""
    if valid_mask.sum() < 15:
        return {
            "valid_ratio": float(valid_mask.mean()),
            "blink_rate_hz": 0.0,
            "gaze_x_mean": 0.0,
            "gaze_x_std": 0.0,
            "gaze_x_span": 0.0,
            "gaze_y_mean": 0.0,
            "gaze_y_std": 0.0,
            "horiz_vert_ratio": 0.0,
            "reading_lines": 0.0,
            "reading_asym": 0.0,
            "staircase_max": 0.0,
            "eye_head_decouple": 0.0,
            "head_motion_rms": 0.0,
            "head_yaw_std": 0.0,
            "f0_expressiveness": 0.0,
            "max_stall_sec": 0.0,
            "speech_duty": 0.0,
            "rppg_energy": 0.0,
        }

    k = kin[valid_mask]
    dur_sec = max(len(k) / fps, 0.4)

    # Blink count via rising edges on blink indicator [14]
    blink_sig = (k[:, 14] > 0.5).astype(np.int32)
    blink_edges = int(np.sum((blink_sig[1:] == 1) & (blink_sig[:-1] == 0)))
    blink_rate_hz = blink_edges / dur_sec

    # Interpolate full timeline for clean multi-frame (80-240ms) oculomotor sweep detection
    T = len(kin)
    idx_all = np.arange(T)
    v_idx = np.where(valid_mask)[0]
    gx_full = np.interp(idx_all, v_idx, 0.5 * (kin[v_idx, 0] + kin[v_idx, 2])).astype(np.float32)
    gy_raw = np.interp(idx_all, v_idx, 0.5 * (kin[v_idx, 1] + kin[v_idx, 3])).astype(np.float32)
    ear_full = np.interp(idx_all, v_idx, 0.5 * (kin[v_idx, 12] + kin[v_idx, 13])).astype(np.float32)
    yaw_full = np.interp(idx_all, v_idx, kin[v_idx, 17]).astype(np.float32)

    # CRITICAL BIOPHYSICAL SCALE FIX:
    # kinematics.py normalizes l_gx by (0.5 * eye_width) but l_gy by (0.5 * eye_height),
    # which is ~4x smaller (open EAR ~0.25), amplifying vertical eyelid jitter by 4x!
    # Multiply gy by median open-eye EAR and interpolate over blink frames (EAR < 0.20)
    # so gy_iso is in exact isotropic eye-width units matching gx!
    open_ear = float(np.median(ear_full[ear_full > 0.19])) if np.any(ear_full > 0.19) else 0.25
    open_ear = float(np.clip(open_ear, 0.16, 0.38))
    gy_iso_raw = gy_raw * open_ear
    open_mask = (ear_full >= 0.20) & valid_mask
    if open_mask.sum() >= 15:
        o_idx = np.where(open_mask)[0]
        gx_clean = np.interp(idx_all, o_idx, gx_full[o_idx]).astype(np.float32)
        gy_iso_clean = np.interp(idx_all, o_idx, gy_iso_raw[o_idx]).astype(np.float32)
    else:
        gx_clean, gy_iso_clean = gx_full, gy_iso_raw

    # 4-frame smoothing suppresses 1px webcam jitter while preserving 100-240ms reading sweeps
    kern = np.array([0.20, 0.30, 0.30, 0.20], dtype=np.float32)
    gx_s = np.convolve(gx_clean, kern, mode="same")
    gy_s = np.convolve(gy_iso_clean, kern, mode="same")
    yaw_s = np.convolve(yaw_full, kern, mode="same")

    gx_v = gx_s[valid_mask]
    gy_v = gy_s[valid_mask]
    gaze_x_mean = float(np.mean(gx_v))
    gaze_x_std = float(np.std(gx_v))
    gaze_x_span = float(np.percentile(gx_v, 95) - np.percentile(gx_v, 5))
    gaze_y_mean = float(np.mean(gy_v))
    gaze_y_std = float(np.std(gy_v))  # isotropic eye-width units!
    horiz_vert_ratio = gaze_x_std / (gaze_y_std + 0.005)

    # 1. Hysteresis horizontal reading-sweep leg counter (catches real laptop reading of 0.035-0.18 span,
    #    both mirrored and non-mirrored webcams, with or without natural blinks!)
    extrema = []
    cur_min, cur_max = float(gx_s[0]), float(gx_s[0])
    min_i, max_i, mode = 0, 0, 0
    delta = 0.034
    for t in range(1, T):
        v = float(gx_s[t])
        if mode == 0:
            if v > cur_min + delta:
                extrema.append((min_i, cur_min)); mode = 1; cur_max = v; max_i = t
            elif v < cur_max - delta:
                extrema.append((max_i, cur_max)); mode = -1; cur_min = v; min_i = t
            else:
                if v < cur_min: cur_min = v; min_i = t
                if v > cur_max: cur_max = v; max_i = t
        elif mode == 1:
            if v > cur_max: cur_max = v; max_i = t
            elif v < cur_max - delta:
                extrema.append((max_i, cur_max)); mode = -1; cur_min = v; min_i = t
        else:
            if v < cur_min: cur_min = v; min_i = t
            elif v > cur_min + delta:
                extrema.append((min_i, cur_min)); mode = 1; cur_max = v; max_i = t
    h_legs = 0
    for k_i in range(len(extrema) - 1):
        t0, v0 = extrema[k_i]
        t1, v1 = extrema[k_i + 1]
        dx = abs(v1 - v0)
        dy_iso = float(np.ptp(gy_s[t0 : t1 + 1]))
        dyaw = float(np.ptp(yaw_s[t0 : t1 + 1]))
        if dx >= 0.034 and dx >= dy_iso * 1.65 and dyaw < 0.095:
            h_legs += 1

    # 2. Multi-frame (120-280ms) asymmetric horizontal reading-line return-sweep detector (LTR and RTL!)
    d3 = gx_s[3:] - gx_s[:-3]
    d6 = gx_s[6:] - gx_s[:-6] if T > 6 else d3
    dyaw3 = yaw_s[3:] - yaw_s[:-3]
    best_lines = 0
    best_asym = 0.0
    if T >= 30:
        for s in (1.0, -1.0):
            ret_sig = np.maximum(-s * np.pad(d3, (3, 0)), -s * np.pad(d6, (6, 0)) if T > 6 else -s * np.pad(d3, (3, 0)))
            eye_vs_head = np.abs(np.pad(d3, (3, 0))) / (np.abs(np.pad(dyaw3, (3, 0))) * 0.8 + 0.025)
            peaks = 0
            t = 8
            while t < T - 2:
                if ret_sig[t] >= 0.044 and eye_vs_head[t] >= 0.75:
                    pk = t + int(np.argmax(ret_sig[t : min(T, t + 5)]))
                    pre_lo = max(0, pk - 38)
                    pre_hi = max(pre_lo + 4, pk - 3)
                    pre_seg = s * gx_s[pre_lo : pre_hi + 1]
                    fwd_gain = float(pre_seg[-1] - np.min(pre_seg))
                    dx_abs = float(np.mean(np.abs(np.diff(gx_s[pre_lo : pre_hi + 1]))))
                    dy_abs = float(np.mean(np.abs(np.diff(gy_s[pre_lo : pre_hi + 1]))))
                    if fwd_gain >= 0.034 and dx_abs >= dy_abs * 1.45:
                        peaks += 1
                        t = pk + 10
                        continue
                t += 1
            v1 = np.diff(gx_s)
            pos_frac = float(np.mean((s * v1) > 0.0012))
            fast_ret = float(np.percentile(-s * d3, 95))
            fast_fwd = float(np.percentile(s * d3, 95))
            asym = (fast_ret / (fast_fwd + 0.012)) * (1.0 if pos_frac >= 0.42 else 0.55)
            if peaks > best_lines or (peaks == best_lines and asym > best_asym):
                best_lines = peaks
                best_asym = asym

    staircase_max = float(np.max(k[:, 46]))
    eye_head_decouple = float(np.mean(np.abs(k[:, 22]) + np.abs(k[:, 23])))
    head_motion_rms = float(np.sqrt(np.mean(k[:, 19:22] ** 2)))
    head_yaw_std = float(np.std(yaw_s[valid_mask]))

    # Prosody: f0_delta std & rolling f0_var on voiced speech [41]
    voiced = kin[:, 41] > 0.5
    speech_duty = float(voiced.mean())
    f0_expressiveness = float(np.std(kin[voiced, 40])) if voiced.sum() >= 5 else 0.0
    max_stall_sec = float(np.max(kin[:, 45]) * 3.0)  # normalized by /3.0 in kinematics.py
    rppg_energy = float(np.sqrt(np.mean(k[:, 35:38] ** 2)))

    return {
        "valid_ratio": round(float(valid_mask.mean()), 4),
        "blink_rate_hz": round(blink_rate_hz, 3),
        "gaze_x_mean": round(gaze_x_mean, 4),
        "gaze_x_std": round(gaze_x_std, 4),
        "gaze_x_span": round(gaze_x_span, 4),
        "gaze_y_mean": round(gaze_y_mean, 4),
        "gaze_y_std": round(gaze_y_std, 4),
        "horiz_vert_ratio": round(horiz_vert_ratio, 3),
        "reading_legs": float(h_legs),
        "reading_lines": float(best_lines),
        "reading_asym": round(best_asym, 3),
        "staircase_max": round(staircase_max, 4),
        "eye_head_decouple": round(eye_head_decouple, 4),
        "head_motion_rms": round(head_motion_rms, 4),
        "head_yaw_std": round(head_yaw_std, 4),
        "f0_expressiveness": round(f0_expressiveness, 4),
        "max_stall_sec": round(max_stall_sec, 3),
        "speech_duty": round(speech_duty, 3),
        "rppg_energy": round(rppg_energy, 4),
    }


def synthesize_forensic_evidence_flags(
    curr_tel: Dict[str, float],
    base_tel: Optional[Dict[str, float]],
    channel_probs: Dict[str, float],
    av_offset_ms: float,
    vjepa_res: float,
    face_consistency: float = 1.0,
) -> List[str]:
    """Produce concise, investigator-grade forensic evidence bullets grounded in measured signals."""
    flags: List[str] = []

    if curr_tel["valid_ratio"] < 0.45:
        flags.append(f"Low face visibility ({curr_tel['valid_ratio']*100:.0f}%) — high uncertainty")
    if face_consistency < 0.72 and curr_tel["valid_ratio"] >= 0.50:
        flags.append(f"Intra-interview face continuity drop (sim={face_consistency:.2f} vs intro)")

    if channel_probs.get("face_swap", 0.0) >= 0.50:
        flags.append(f"Real-time face-swap signature ({channel_probs['face_swap']*100:.0f}%)")
    if channel_probs.get("face_reenact_lipsync", 0.0) >= 0.50:
        flags.append(f"Neural reenactment / lip-sync / replay artifact ({channel_probs['face_reenact_lipsync']*100:.0f}%)")
    if channel_probs.get("voice_clone_vc", 0.0) >= 0.50:
        flags.append(f"Synthetic voice / live VC spectral anomaly ({channel_probs['voice_clone_vc']*100:.0f}%)")
    if channel_probs.get("av_proxy_desync", 0.0) >= 0.45:
        flags.append(f"Audio-visual desync / proxy lag ({av_offset_ms:+.0f} ms)")
    if channel_probs.get("ai_copilot_reading", 0.0) >= 0.45:
        details = []
        if curr_tel.get("reading_lines", 0) >= 2:
            details.append(f"{int(curr_tel['reading_lines'])} horizontal reading sweeps")
        elif curr_tel["staircase_max"] >= 0.35:
            details.append("horizontal reading saccades")
        if base_tel and abs(curr_tel.get("gaze_x_mean", 0.0) - base_tel.get("gaze_x_mean", 0.0)) >= 0.14:
            details.append("off-center gaze lock vs intro")
        if base_tel and (curr_tel.get("gaze_y_mean", 0.0) - base_tel.get("gaze_y_mean", 0.0)) >= 0.16:
            details.append("downward screen gaze vs intro")
        if base_tel and base_tel["f0_expressiveness"] > 0.04 and curr_tel["f0_expressiveness"] < base_tel["f0_expressiveness"] * 0.72:
            details.append("flattened reading prosody vs intro")
        if base_tel and base_tel["head_motion_rms"] > 0.04 and curr_tel["head_motion_rms"] < base_tel["head_motion_rms"] * 0.65:
            details.append("rigid head-lock vs intro")
        if curr_tel["max_stall_sec"] >= 0.75 and curr_tel["speech_duty"] >= 0.35:
            details.append(f"{curr_tel['max_stall_sec']:.1f}s LLM-style stall->burst")
        suffix = f" ({', '.join(details)})" if details else ""
        flags.append(f"Live AI-assistant reading ({channel_probs['ai_copilot_reading']*100:.0f}%){suffix}")
    if channel_probs.get("earpiece_whisper_assist", 0.0) >= 0.45:
        flags.append(f"Earpiece whisper / silent shadowing cue ({channel_probs['earpiece_whisper_assist']*100:.0f}%)")
    if channel_probs.get("screen_share_anomaly", 0.0) >= 0.50:
        flags.append(f"Screen-share burst/switch anomaly ({channel_probs['screen_share_anomaly']*100:.0f}%)")
    if vjepa_res >= 0.55 and (channel_probs.get("face_swap", 0.0) >= 0.35 or channel_probs.get("face_reenact_lipsync", 0.0) >= 0.35):
        flags.append(f"V-JEPA 2.1 temporal physics residual ({vjepa_res:.2f})")

    return flags
