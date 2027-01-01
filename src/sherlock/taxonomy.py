"""Forensic threat taxonomy and structured output schema for Sherlock-Omni."""

from dataclasses import dataclass, field
from typing import Dict, List, Optional

THREAT_CHANNELS: List[str] = [
    "face_swap",              # 0: Real-time face-swap / identity replacement (InSwapper, FaceFusion, Deep-Live-Cam)
    "face_reenact_lipsync",   # 1: Portrait puppetry / avatar / diffusion lip-sync (LivePortrait, MuseTalk, LatentSync, HeyGen)
    "voice_clone_vc",         # 2: Zero-shot TTS / real-time voice conversion (Chatterbox, F5-TTS, Seed-VC, RVC, ElevenLabs)
    "av_proxy_desync",        # 3: Proxy candidate / off-camera speaker / lip-syncing human / AV pipeline lag
    "ai_copilot_reading",     # 4: Hidden overlay / second-screen AI reading (horizontal saccade staircases, latency, flat prosody)
    "earpiece_whisper_assist",# 5: Off-camera coaching / earpiece shadowing / whisper bleed / chunked repetition
    "screen_share_anomaly",   # 6: Screen-share anomalies (burst code injection, zero-backtrack paste, frozen/looped feed)
]

NUM_THREAT_CHANNELS: int = len(THREAT_CHANNELS)
THREAT_TO_IDX: Dict[str, int] = {name: i for i, name in enumerate(THREAT_CHANNELS)}

# Full report channels: Engine 1's 7 trained neural channels + Engine 2's dedicated off-screen/coach/device channel
# (kept strictly separate from ai_copilot_reading so lateral glances / phone lookups are never mislabeled as screen reading!)
REPORT_THREAT_CHANNELS: List[str] = list(THREAT_CHANNELS) + ["off_screen_assistance"]

THREAT_DESCRIPTIONS: Dict[str, str] = {
    "face_swap": "Real-time facial identity replacement / face-swap artifacts in visual subspace & world-model dynamics.",
    "face_reenact_lipsync": "Synthetic portrait driving, avatar puppetry, or audio-driven lip inpainting.",
    "voice_clone_vc": "Neural TTS voice cloning or real-time voice conversion spectral/phase anomalies.",
    "av_proxy_desync": "Audio-visual phoneme-viseme desynchronization, proxy speaker, or lip-mouthing lag.",
    "ai_copilot_reading": "Active or silent screen text reading (horizontal line-scanning, rigid text-box lock, sight-reading disfluencies).",
    "off_screen_assistance": "Off-camera lateral glances, side-screen/second-device checks, phone-in-lap lookup, or off-camera helper consultation.",
    "earpiece_whisper_assist": "Secondary off-camera earpiece shadowing, whisper bleed, or chunked audio-repetition prosody.",
    "screen_share_anomaly": "Suspicious screen-share burst code injection, copy-paste, or feed manipulation.",
}

# Grouping for fine-grained evaluation & interpretability
MEDIA_DEEPFAKE_INDICES: List[int] = [0, 1, 2]
CROSS_MODAL_PROXY_INDICES: List[int] = [3, 5]
BEHAVIORAL_CHEATING_INDICES: List[int] = [4, 6]


@dataclass
class WindowForensicResult:
    """Per-window forensic output emitted by SherlockEngine."""

    start_sec: float
    end_sec: float
    overall_fraud_prob: float
    uncertainty: float
    channel_probs: Dict[str, float]
    estimated_av_offset_ms: float
    vjepa_residual_zscore: float
    reading_saccade_hz: float
    has_screen_share: bool
    face_consistency_score: float = 1.0
    flags: List[str] = field(default_factory=list)


@dataclass
class InterviewIntegrityReport:
    """Full-session evidence-backed integrity report."""

    video_path: str
    duration_sec: float
    overall_risk_score: float
    risk_tier: str  # "LOW", "MODERATE", "HIGH", "CRITICAL"
    peak_fraud_prob: float
    channel_peak_probs: Dict[str, float]
    channel_mean_probs: Dict[str, float]
    suspicious_segments: List[Dict[str, object]]
    windows: List[WindowForensicResult]
    forensic_summary: Optional[str] = None
    omni_audit: Optional[Dict[str, object]] = None
