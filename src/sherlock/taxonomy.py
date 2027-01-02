"""Deepfake threat taxonomy and structured output schema for Sherlock-Omni."""

from dataclasses import dataclass, field
from typing import Dict, List, Optional

# Active deepfake report channels (Video + Audio + Cross-Modal A/V Sync).
DEEPFAKE_CHANNELS: List[str] = [
    "face_swap",              # 0: Face swap / identity replacement
    "face_reenact_lipsync",   # 1: Portrait reenactment / lip-sync / AI video / replay loop
    "voice_clone_vc",         # 2: Neural TTS / voice cloning / real-time voice conversion
    "av_proxy_desync",        # 3: Proxy speaker / dubbed voice / A/V desynchronization
]
REPORT_THREAT_CHANNELS: List[str] = list(DEEPFAKE_CHANNELS)

# Full 7-slot checkpoint head layout for Stage-2 SherlockOmni weight compatibility
# (indices 0..3 are active deepfake channels; 4..6 are inactive legacy checkpoint heads).
THREAT_CHANNELS: List[str] = [
    *DEEPFAKE_CHANNELS,
    "aux_head_4",
    "aux_head_5",
    "aux_head_6",
]
NUM_THREAT_CHANNELS: int = len(THREAT_CHANNELS)
THREAT_TO_IDX: Dict[str, int] = {name: i for i, name in enumerate(THREAT_CHANNELS)}

THREAT_DESCRIPTIONS: Dict[str, str] = {
    "face_swap": "Facial identity replacement / face-swap artifacts in visual subspace, inner-vs-outer boundary SRM/FFT & world-model dynamics.",
    "face_reenact_lipsync": "Synthetic portrait driving, avatar puppetry, whole-frame AI video generation, lip inpainting, or replay loop.",
    "voice_clone_vc": "Neural TTS voice cloning or real-time voice conversion spectral/phase anomalies.",
    "av_proxy_desync": "Audio-visual phoneme-viseme desynchronization, proxy speaker voice switch, or lip-mouthing lag.",
}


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
    face_consistency_score: float = 1.0
    flags: List[str] = field(default_factory=list)


@dataclass
class InterviewIntegrityReport:
    """Full-media evidence-backed video, audio & image deepfake forensic report."""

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


DeepfakeReport = InterviewIntegrityReport
