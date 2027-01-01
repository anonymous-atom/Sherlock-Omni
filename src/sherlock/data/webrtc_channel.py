"""WebRTC Conferencing Channel Simulator (Zoom / Google Meet / MS Teams).

Fast in-memory visual and audio degradation for paired Clean <-> WebRTC-Twin training,
powering our Codec-Invariance Consistency Loss so Sherlock-Omni never confuses low-bitrate
Wi-Fi, cheap webcams, or video-call compression with manipulation.
"""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np
import scipy.signal as spsig


def augment_frames_webrtc_np(
    frames_rgb: np.ndarray,
    rng: Optional[np.random.Generator] = None,
    severity: float = 1.0,
) -> np.ndarray:
    """Fast in-memory WebRTC visual degradation on [T, H, W, 3] uint8 RGB frames."""
    if rng is None:
        rng = np.random.default_rng()

    out = frames_rgb.copy()
    T, H, W, _ = out.shape

    # 1. Downscale -> upscale (simulates 240p-480p WebRTC adaptive resolution)
    if rng.random() < 0.75 * severity:
        scale = float(rng.uniform(0.35, 0.78))
        nh, nw = max(48, int(H * scale)), max(48, int(W * scale))
        for t in range(T):
            small = cv2.resize(out[t], (nw, nh), interpolation=cv2.INTER_AREA)
            out[t] = cv2.resize(small, (W, H), interpolation=cv2.INTER_LINEAR)

    # 2. JPEG / block-DCT compression artifacts (fast proxy for H.264/VP8 macroblock ringing)
    if rng.random() < 0.85 * severity:
        quality = int(rng.integers(22, 68))
        for t in range(T):
            ok, buf = cv2.imencode(".jpg", out[t], [int(cv2.IMWRITE_JPEG_QUALITY), quality])
            if ok:
                dec = cv2.imdecode(buf, cv2.IMREAD_COLOR)
                if dec is not None:
                    out[t] = dec

    # 3. Webcam lens defocus / slight motion blur OR OBS beauty-filter skin smoothing (red-team laundering!)
    if rng.random() < 0.45 * severity:
        if rng.random() < 0.40:
            # Bilateral beauty filter (preserves edges while laundering fine skin/GAN texture)
            d = int(rng.choice([5, 7]))
            sc = float(rng.uniform(25.0, 65.0))
            for t in range(T):
                out[t] = cv2.bilateralFilter(out[t], d, sc, sc)
        else:
            k = int(rng.choice([3, 5]))
            sigma = float(rng.uniform(0.4, 1.3))
            for t in range(T):
                out[t] = cv2.GaussianBlur(out[t], (k, k), sigma)

    # 4. Exposure, white-balance & sensor noise drift
    if rng.random() < 0.6 * severity:
        alpha = float(rng.uniform(0.84, 1.18))
        beta = float(rng.uniform(-16.0, 16.0))
        color_gain = rng.uniform(0.92, 1.08, size=(1, 1, 1, 3)).astype(np.float32)
        f = out.astype(np.float32) * alpha * color_gain + beta
        if rng.random() < 0.5:
            noise = rng.normal(0.0, float(rng.uniform(1.5, 6.5)), size=f.shape).astype(np.float32)
            f = f + noise
        out = np.clip(f, 0, 255).astype(np.uint8)

    # 5. Simulated WebRTC packet-drop frame freeze (duplicate 1-2 frames)
    if T >= 4 and rng.random() < 0.30 * severity:
        idx = int(rng.integers(1, T))
        out[idx] = out[idx - 1]

    return out


def augment_audio_webrtc_np(
    wav: np.ndarray,
    sr: int = 16000,
    rng: Optional[np.random.Generator] = None,
    severity: float = 1.0,
) -> np.ndarray:
    """Fast in-memory WebRTC audio degradation (Opus bandlimiting, RIR echo, RNNoise rolloff, mic hum)."""
    if rng is None:
        rng = np.random.default_rng()

    x = wav.astype(np.float32).copy()
    if x.size == 0:
        return x

    # 1. Bandpass / narrowband telephone or Opus low-bitrate high-frequency cutoff
    if rng.random() < 0.80 * severity:
        low_hz = float(rng.uniform(60.0, 220.0))
        high_hz = float(rng.uniform(3200.0, 7200.0))
        sos = spsig.butter(4, [low_hz, min(high_hz, sr * 0.48)], btype="bandpass", fs=sr, output="sos")
        x = spsig.sosfiltfilt(sos, x).astype(np.float32)

    # 2. Synthetic Room Impulse Response (exponentially decaying early + late reflections)
    if rng.random() < 0.55 * severity:
        rt60 = float(rng.uniform(0.08, 0.38))
        ir_len = int(sr * min(0.25, rt60))
        t = np.arange(ir_len, dtype=np.float32) / sr
        ir = rng.normal(0.0, 1.0, size=ir_len).astype(np.float32) * np.exp(-6.9 * t / rt60)
        ir[0] = 1.0
        ir = ir / (np.linalg.norm(ir) + 1e-6)
        wet = float(rng.uniform(0.12, 0.45))
        conv = spsig.fftconvolve(x, ir, mode="full")[: len(x)].astype(np.float32)
        x = (1.0 - wet) * x + wet * conv

    # 3. Ambient laptop fan / pink noise + occasional keyboard-click transient
    if rng.random() < 0.70 * severity:
        snr_db = float(rng.uniform(12.0, 32.0))
        sig_rms = float(np.sqrt(np.mean(x ** 2)) + 1e-6)
        noise = rng.normal(0.0, 1.0, size=len(x)).astype(np.float32)
        # Color noise slightly (fan hum)
        b_n, a_n = spsig.butter(2, 1200.0 / (sr / 2.0), btype="low")
        noise = spsig.lfilter(b_n, a_n, noise).astype(np.float32)
        noise_rms = float(np.sqrt(np.mean(noise ** 2)) + 1e-6)
        target_noise_rms = sig_rms / (10.0 ** (snr_db / 20.0))
        x = x + noise * (target_noise_rms / noise_rms)

    # 4. Mild quantization / μ-law codec distortion (simulates low-bitrate Opus / VoIP)
    if rng.random() < 0.45 * severity:
        mu = float(rng.choice([63.0, 127.0, 255.0]))
        peak = float(np.max(np.abs(x)) + 1e-6)
        xn = np.clip(x / peak, -1.0, 1.0)
        comp = np.sign(xn) * np.log1p(mu * np.abs(xn)) / np.log1p(mu)
        levels = float(rng.choice([64.0, 128.0, 256.0]))
        q = np.round(comp * levels) / levels
        x = (np.sign(q) * ((1.0 + mu) ** np.abs(q) - 1.0) / mu * peak).astype(np.float32)

    # 5. Gain & soft mic clipping
    gain = float(rng.uniform(0.65, 1.35))
    x = np.tanh(x * gain * 1.1) / 1.1
    return x.astype(np.float32)
