"""Forensic threat taxonomy and structured output schema for Sherlock-Omni."""

from dataclasses import dataclass, field
from typing import Dict, List, Optional

# Full 7-channel head layout for Stage-2 multimodal model checkpoints.
THREAT_CHANNELS: List[str] = [
    "face_swap",              # 0: Real-time face-swap / identity replacement (InSwapper, FaceFusion, Deep-Live-Cam)
    "face_reenact_lipsync",   # 1: Portrait puppetry / avatar / diffusion lip-sync (LivePortrait, MuseTalk, LatentSync, HeyGen)
    "voice_clone_vc",         # 2: Zero-shot TTS / real-time voice conversion (Chatterbox, F5-TTS, Seed-VC, RVC, ElevenLabs)
    "av_proxy_desync",        # 3: Proxy speaker / off-camera voice swap / lip-mouthing / AV pipeline desync
    "ai_copilot_reading",     # 4: Auxiliary oculomotor/prosody head
    "earpiece_whisper_assist",# 5: Auxiliary acoustic shadowing head
    "screen_share_anomaly",   # 6: Auxiliary screen-feed anomaly head
]

NUM_THREAT_CHANNELS: int = len(THREAT_CHANNELS)
THREAT_TO_IDX: Dict[str, int] = {name: i for i, name in enumerate(THREAT_CHANNELS)}

# Active deepfake report channels (Video + Audio + Cross-Modal A/V Sync)
DEEPFAKE_CHANNELS: List[str] = [
    "face_swap",
    "face_reenact_lipsync",
    "voice_clone_vc",
    "av_proxy_desync",
]
REPORT_THREAT_CHANNELS: List[str] = list(DEEPFAKE_CHANNELS)

THREAT_DESCRIPTIONS: Dict[str, str] = {
    "face_swap": "Facial identity replacement / face-swap artifacts in visual subspace, inner-vs-outer boundary SRM/FFT & world-model dynamics.",
    "face_reenact_lipsync": "Synthetic portrait driving, avatar puppetry, diffusion video generation, or audio-driven lip inpainting.",
    "voice_clone_vc": "Neural TTS voice cloning or real-time voice conversion spectral/phase anomalies.",
    "av_proxy_desync": "Audio-visual phoneme-viseme desynchronization, proxy speaker voice switch, or lip-mouthing lag.",
    "ai_copilot_reading": "Auxiliary oculomotor/prosody channel.",
    "earpiece_whisper_assist": "Auxiliary acoustic shadowing channel.",
    "screen_share_anomaly": "Auxiliary screen-feed channel.",
}

MEDIA_DEEPFAKE_INDICES: List[int] = [0, 1, 2]
CROSS_MODAL_PROXY_INDICES: List[int] = [3]
BEHAVIORAL_CHEATING_INDICES: List[int] = [4, 6]


@dataclass
class WindowForensicResult:
    """Per-window video/audio deepfake detection output emitted by SherlockEngine."""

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
    """Full-media evidence-backed video & audio deepfake forensic report."""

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
