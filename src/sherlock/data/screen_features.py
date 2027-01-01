"""Screen-Share Forensic Telemetry Extractor & Realistic Coding-Interview Episode Generator.

Optional modality (seamlessly dropped out with [NO_SCREEN] token when screen share is absent).
When screen share is present, detects:
  - Sudden multi-line AI-copilot code paste / zero-backtrack burst injection
  - Rapid hidden overlay / tab-switch flickers
  - Frozen or looped screen feeds
  - Mismatch between audio speaking/pause rhythm and screen editing bursts
"""

from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np


def extract_screen_telemetry(
    screen_frames_rgb: np.ndarray,
    audio_rms_2hz: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Extract [T_s, 16] forensic screen-share features from 2Hz RGB screen frames."""
    T = len(screen_frames_rgb)
    feats = np.zeros((max(T, 1), 16), dtype=np.float32)
    if T == 0:
        return feats

    gray_frames = [
        cv2.resize(cv2.cvtColor(f, cv2.COLOR_RGB2GRAY), (320, 180), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        for f in screen_frames_rgb
    ]

    freeze_run = 0
    prev_edge_density = 0.0
    prev_hist = None

    for t in range(T):
        g = gray_frames[t]
        edges = cv2.Canny((g * 255).astype(np.uint8), 60, 150)
        edge_density = float(edges.mean() / 255.0)
        hist = cv2.calcHist([(g * 255).astype(np.uint8)], [0], None, [16], [0, 256]).flatten()
        hist = hist / (hist.sum() + 1e-6)

        if t == 0:
            diff_mean = diff_max = diff_p95 = changed_ratio = burst_flag = 0.0
            edge_delta = hist_shift = layout_switch = 0.0
        else:
            diff = np.abs(g - gray_frames[t - 1])
            diff_mean = float(diff.mean())
            diff_max = float(diff.max())
            diff_p95 = float(np.percentile(diff, 95))
            changed_ratio = float((diff > 0.08).mean())
            edge_delta = edge_density - prev_edge_density
            hist_shift = float(np.abs(hist - prev_hist).sum()) if prev_hist is not None else 0.0

            # Sudden code/text paste burst: localized big jump in edge/text density without full window switch
            burst_flag = float((edge_delta > 0.015) and (0.01 < changed_ratio < 0.35))
            # Full tab / window switch
            layout_switch = float((changed_ratio > 0.40) or (hist_shift > 0.35))

            if diff_mean < 1e-4:
                freeze_run += 1
            else:
                freeze_run = 0

        # Active region spatial entropy (focused typing vs whole-screen shift)
        patch_activity = cv2.resize(
            np.abs(g - gray_frames[max(0, t - 1)]), (8, 8), interpolation=cv2.INTER_AREA
        ).flatten()
        p_norm = patch_activity / (patch_activity.sum() + 1e-6)
        spatial_entropy = float(-(p_norm * np.log(p_norm + 1e-8)).sum() / np.log(64.0))

        # Audio-to-screen coupling (coding silently right after an AI burst vs talking while coding)
        aud_e = float(audio_rms_2hz[min(t, len(audio_rms_2hz) - 1)]) if audio_rms_2hz is not None and len(audio_rms_2hz) > 0 else 0.0

        feats[t] = np.array([
            diff_mean * 10.0,
            diff_max,
            diff_p95 * 5.0,
            changed_ratio * 5.0,
            burst_flag,
            min(freeze_run / 8.0, 2.0),
            spatial_entropy,
            hist_shift * 3.0,
            edge_density * 5.0,
            edge_delta * 20.0,
            layout_switch,
            float(g.mean()),
            float(g.std()),
            aud_e,
            burst_flag * (1.0 - min(aud_e * 3.0, 1.0)),  # silent burst paste indicator
            1.0,  # screen_valid flag
        ], dtype=np.float32)

        prev_edge_density = edge_density
        prev_hist = hist

    return feats


def synthesize_screen_telemetry_episode(
    is_cheating: bool,
    num_steps: int = 8,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Generate physically grounded 2Hz screen-share telemetry episodes for training.

    Authentic episodes: steady incremental typing, scrolling, occasional tab switch to docs/terminal,
    gradual edge-density growth with backtracking.
    Cheating episodes: sudden multi-line AI code paste bursts, rapid hidden-window switches,
    unnatural zero-backtrack code floods during silent intervals, or frozen/looped screen shares.
    """
    if rng is None:
        rng = np.random.default_rng()

    feats = np.zeros((num_steps, 16), dtype=np.float32)
    base_edge = float(rng.uniform(0.08, 0.22))
    base_bright = float(rng.uniform(0.12, 0.85))  # dark-mode or light-mode IDE

    if not is_cheating:
        # Authentic coding or slide/doc viewing
        mode = rng.choice(["typing", "reading_docs", "scrolling"])
        for t in range(num_steps):
            if mode == "typing":
                diff_m = float(rng.uniform(0.002, 0.025))
                changed = float(rng.uniform(0.002, 0.03))
                edge_d = float(rng.normal(0.002, 0.004))  # small incremental + backspaces
                burst = 0.0
                switch = float(rng.random() < 0.05)
                freeze = 0.0 if rng.random() > 0.2 else 0.125
                ent = float(rng.uniform(0.15, 0.45))
            elif mode == "reading_docs":
                diff_m = float(rng.uniform(0.0, 0.006))
                changed = float(rng.uniform(0.0, 0.01))
                edge_d = float(rng.normal(0.0, 0.001))
                burst = 0.0
                switch = 0.0
                freeze = float(min(t / 8.0, 0.75))
                ent = float(rng.uniform(0.05, 0.25))
            else:
                diff_m = float(rng.uniform(0.02, 0.09))
                changed = float(rng.uniform(0.08, 0.35))
                edge_d = float(rng.normal(0.0, 0.005))
                burst = 0.0
                switch = float(rng.random() < 0.08)
                freeze = 0.0
                ent = float(rng.uniform(0.55, 0.90))

            base_edge = float(np.clip(base_edge + edge_d, 0.04, 0.40))
            aud_e = float(rng.uniform(0.05, 0.55))
            feats[t] = np.array([
                diff_m * 10.0,
                min(1.0, diff_m * 8.0 + float(rng.uniform(0.05, 0.3))),
                min(1.0, diff_m * 4.0) * 5.0,
                changed * 5.0,
                burst,
                freeze,
                ent,
                float(rng.uniform(0.01, 0.08)) * 3.0 if switch < 0.5 else float(rng.uniform(0.35, 0.8)) * 3.0,
                base_edge * 5.0,
                edge_d * 20.0,
                switch,
                base_bright,
                float(rng.uniform(0.15, 0.35)),
                aud_e,
                0.0,
                1.0,
            ], dtype=np.float32)
    else:
        attack = rng.choice(["ai_code_paste_burst", "rapid_hidden_switch", "frozen_spoof_feed"])
        burst_steps = set(rng.choice(range(1, num_steps), size=max(1, num_steps // 4), replace=False).tolist())
        for t in range(num_steps):
            if attack == "ai_code_paste_burst":
                is_b = t in burst_steps
                diff_m = float(rng.uniform(0.06, 0.18)) if is_b else float(rng.uniform(0.001, 0.01))
                changed = float(rng.uniform(0.08, 0.28)) if is_b else float(rng.uniform(0.001, 0.01))
                edge_d = float(rng.uniform(0.025, 0.075)) if is_b else float(rng.uniform(0.0, 0.003))
                burst = 1.0 if is_b else 0.0
                switch = float(is_b and rng.random() < 0.4)
                freeze = 0.0 if is_b else 0.25
                ent = float(rng.uniform(0.30, 0.65)) if is_b else 0.12
                aud_e = float(rng.uniform(0.01, 0.10)) if is_b else float(rng.uniform(0.05, 0.30))
            elif attack == "rapid_hidden_switch":
                is_sw = (t % 2 == 1) or (t in burst_steps)
                diff_m = float(rng.uniform(0.18, 0.45)) if is_sw else float(rng.uniform(0.005, 0.02))
                changed = float(rng.uniform(0.45, 0.90)) if is_sw else float(rng.uniform(0.01, 0.05))
                edge_d = float(rng.uniform(-0.04, 0.06)) if is_sw else 0.0
                burst = float(is_sw and rng.random() < 0.5)
                switch = 1.0 if is_sw else 0.0
                freeze = 0.0
                ent = float(rng.uniform(0.75, 0.98)) if is_sw else 0.20
                aud_e = float(rng.uniform(0.02, 0.18))
            else:  # frozen_spoof_feed (screen frozen while candidate claims to be typing/coding)
                diff_m = 0.0
                changed = 0.0
                edge_d = 0.0
                burst = 0.0
                switch = 0.0
                freeze = float(min((t + 4) / 8.0, 2.0))
                ent = 0.0
                aud_e = float(rng.uniform(0.25, 0.70))

            base_edge = float(np.clip(base_edge + edge_d, 0.04, 0.50))
            feats[t] = np.array([
                diff_m * 10.0,
                min(1.0, diff_m * 5.0 + (0.6 if burst > 0.5 else 0.05)),
                min(1.0, diff_m * 3.5) * 5.0,
                changed * 5.0,
                burst,
                freeze,
                ent,
                float(rng.uniform(0.40, 0.95)) * 3.0 if switch > 0.5 else float(rng.uniform(0.0, 0.05)) * 3.0,
                base_edge * 5.0,
                edge_d * 20.0,
                switch,
                base_bright,
                float(rng.uniform(0.15, 0.35)),
                aud_e,
                burst * (1.0 - min(aud_e * 3.0, 1.0)),
                1.0,
            ], dtype=np.float32)

    return feats
