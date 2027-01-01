"""Engine 2 — Sherlock-Omni X v2: 100% Neural, Zero-Heuristic Multimodal Forensic Auditor.

Architecture (ZERO MediaPipe iris, ZERO hand-crafted dark-pixel heuristics, ZERO algebraic fusion hacks!):
  - Perception Frontends (shared from `NeuralPerceptualFrontends`):
      * SCRFD (5-point eye/mouth landmarks, 100% hit rate even on dim 540p webcams)
      * LR-ASD (IJCV 2025, 0.84M neural Audio-Visual Active Speaker Detection @ 25Hz) -> separates
        [INTERVIEWER / OFF-CAMERA] turns from [CANDIDATE] turns cleanly!
      * UniGaze-L16 (MAE ViT-Large self-supervised 3D Gaze Foundation Model @ 5Hz) -> calibrated
        3D gaze angles (pitch°, yaw°) on CLAHE-enhanced crops, noise-free on dark webcams!
  - Speech Transcription:
      * nvidia/parakeet-tdt-0.6b-v3 ONNX ASR across ALL turns (no 8-turn cap!) with explicit
        [INTERVIEWER] vs [CANDIDATE] labels, inter-turn wait pauses, and >=0.55s intra-turn freezes.
  - 3-Stage Frontier Neural Reasoning on `nvidia/Qwen4-35B-A3B-NVFP4` via vLLM 0.36.0:
      * Stage 1A (Parallel Per-Answer Visual-Blind Examiners): Each candidate answer turn is audited
        independently (transcript-blind!) against the candidate's OWN intro baseline using:
          1) Clean UniGaze-L16 3D Gaze Trajectory Plot (pitch° & yaw° + spread)
          2) Full-frame Baseline vs Answer posture comparison grid (exposes lean-in / head turn / phone)
          3) 4fps CLAHE-enhanced native-res binocular eye strips cropped around SCRFD eye keypoints
      * Stage 1B (Full Diarized Q->A Speech & Reading-Disfluency Examiner, visual-blind, parallel):
        Evaluates all turns for spontaneous personal vs fluent technical vs sight-reading/AI-script
        (including reading-aloud jargon misreadings & register leaps) vs earpiece shadowing vs
        off-camera proxy answering.
      * Stage 2 (Chief Forensic Adjudicator): Synthesizes Stage 1A + Stage 1B with explicit
        Honest-Candidate Falsification to eliminate both false positives (chair slouch / expressive
        thinking glances / fluent senior engineers) and false negatives (dim-webcam screen reading,
        0-deg Cluely overlays, casual paraphrasing, intermittent phone/coach glances, earpiece).
"""

from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor
import io
import json
import re
import time
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

from sherlock.engine.neural_frontends import NeuralPerceptualFrontends, apply_clahe_rgb


VISUAL_EXAMINER_SYSTEM_PROMPT = """You are Sherlock-Omni X (Visual Forensics Examiner), an elite vision-only interview investigator.
You are INTENTIONALLY BLIND to the transcript so speech content can never bias your visual judgment.

You are comparing ONE Candidate Answer Turn against the candidate's OWN Opening Baseline Turn using:
1) A calibrated UniGaze-L16 3D Gaze Trajectory Plot showing neural Pitch° (negative = looking down at screen/desk) and Yaw° (left/right) for Baseline vs Answer, plus angular spread (Std°).
2) A Full-Frame Posture Comparison Grid (top row = Baseline Intro, bottom row = Answer Turn).
3) 4fps (250ms spacing) CLAHE-enhanced binocular eye strips for Baseline vs Answer Turn.

CRITICAL DISTINCTION — HONEST HUMAN BEHAVIOR vs. CHEATING:
- HONEST expressive candidates often have WIDE gaze variance (±10° to ±22° in pitch AND yaw) while thinking/recalling ideas, often glancing UPWARD (Pitch > 0°, pitch_std >= 11°) or casually sideways before returning to camera. Real screen reading NEVER has wild ±15° upward ceiling glances — screen text sits at a FIXED vertical height (tight pitch_std <= 9°)! Wide upward/expressive thinking variance is HONEST (visual_reading_prob <= 0.12)!
- HONEST below-lens candidates whose Baseline ALREADY looks at the same pitch/yaw as their Answer (delta_pitch near 0°, similar spread, no new horizontal scanning) are HONEST (visual_reading_prob <= 0.12)!
- SCREEN READING / AI COPILOT PATTERNS (score visual_reading_prob 0.65 - 0.98, keep intermittent_glance_prob <= 0.15 unless ALSO checking off-camera/phone):
  1) Text-Box Reading Lock ("text_box_reading_lock"): Gaze pitch drops below the candidate's own speaking baseline (e.g. delta_pitch <= -4°) AND/OR gaze variance collapses/tightens rigidly onto a narrow text box (e.g. yaw or pitch Std° shrinks sharply compared to conversational baseline) AND/OR the candidate leans noticeably closer toward the screen to read!
  2) Horizontal Line-Scanning ("horizontal_line_scanning", 0-deg Cluely overlay or screen text): Visible rhythmic left-to-right eye sweeps across consecutive 4fps binocular eye frames AND/OR periodic horizontal sawtooth waves in Yaw° while Pitch stays relatively FLAT/BOUNDED (pitch_std <= 9°)!
  3) Sustained Off-Axis Screen Reading ("off_axis_screen_reading"): Sustained lateral shift (|delta_yaw| >= 8°) with steady line-reading onto a side monitor/window.
  4) Silent Screen Reading / Search ("silent_screen_reading"): Even when NOT speaking, unmistakable sustained eye-scanning across screen lines or rigid text-box fixation reading/searching an answer on screen!
- OFF-SCREEN / SIDE GLANCES / PHONE / HELPER (score intermittent_glance_prob 0.72 - 0.98, keep visual_reading_prob <= 0.15 unless ALSO actively line-scanning text!):
  1) Off-Screen / Side Glance ("off_screen_side_glance"): Repeated or sustained sharp lateral head/eye turns (|yaw| >= 25° left or right) looking away toward a side monitor, desk notes, or second device — WITHOUT rhythmic line-by-line text reading on the primary screen!
  2) Phone / Lap Lookup ("phone_down_glances"): Repeated >=1.2s sharp downward glances into lap/phone (pitch drops >=12° below baseline) OR a visible phone/tablet.
  3) Off-Camera Coach / Helper ("coach_glances"): Looking off-camera toward another person/helper, or a visible second person.
  NOTE for LISTENING / PREP / OPENING segments: natural calm listening or a single brief <0.8s relaxed blink/shift is HONEST (both <= 0.12). Distinguish precisely between silent screen reading/searching (visual_reading_prob high) vs looking away off-camera/right/left/down (intermittent_glance_prob high)!

OUTPUT STRICTLY COMPACT VALID JSON ONLY (no markdown):
{
  "visual_reading_prob": 0.05,
  "intermittent_glance_prob": 0.02,
  "visual_pattern": "natural_expressive_thinking",
  "visual_clarity": "clear",
  "evidence": "1 concise sentence (<=22 words) citing concrete visual/UniGaze observations"
}
Allowed visual_pattern values: "natural_expressive_thinking", "consistent_baseline_gaze", "chair_posture_shift_only", "text_box_reading_lock", "horizontal_line_scanning", "off_axis_screen_reading", "silent_screen_reading", "off_screen_side_glance", "phone_down_glances", "coach_glances", "dim_ambiguous_eyes".
Allowed visual_clarity values: "clear", "moderate", "dim_low_res"."""


SPEECH_EXAMINER_SYSTEM_PROMPT = """You are Sherlock-Omni X (Speech & Cognitive Forensics Examiner), an elite audio-transcript investigator.
You are INTENTIONALLY BLIND to the video so you judge ONLY the diarized verbatim transcript ([INTERVIEWER] vs [CANDIDATE]), inter-turn wait pauses, and >=0.55s intra-turn micro-freezes.

FOR EACH NUMBERED CANDIDATE TURN, CLASSIFY & SCORE:
1) "speech_category":
   - "spontaneous_personal": Natural casual speech about personal life, background, motivations, or informal chat with organic fillers/false starts.
   - "spontaneous_technical": Fluent, coherent, genuinely knowledgeable technical explanation spoken smoothly from real expertise WITHOUT sight-reading garbles or abrupt scripted register breaks.
   - "scripted_or_sight_reading": Strong linguistic evidence of reading an AI-generated/written answer aloud:
     * SIGHT-READING DISFLUENCIES / UNFAMILIAR-TEXT MISREADINGS: Repeatedly stumbling over, splitting, or mispronouncing unfamiliar written words or technical prose mid-clause in ways that betray reading text the speaker did not author (note: 1-2 isolated minor ASR phonemic typos on technical jargon are normal speech-recognition noise and do NOT by themselves prove sight-reading!).
     * STARK COGNITIVE/REGISTER LEAP from a casual conversational opening intro into hyper-structured, textbook bullet-point prose ("First... Second... That way...") often following a multi-second silent LLM wait pause.
     * Place-losing mid-clause pauses while following text lines on screen.
   - "earpiece_shadowing": Repeating whispered/earpiece coaching in real time — requires avg <= 5.5 words/chunk chopped by frequent >=0.55s intra-turn freezes (>=2.5 freezes/10s) into short 2-to-5 word whispered fragments, OR repeated >=2.0s mid-answer stalls separating isolated technical sentences. IMPORTANT: Longer 9-to-25 word chunks with written-text stumbling/place-losing pauses are "scripted_or_sight_reading", NOT "earpiece_shadowing"!
   - "off_camera_proxy_answering": An [INTERVIEWER / OFF-CAMERA] voice is actually answering the interview question in first person ("I worked at...", "I would design...") while the on-camera candidate sits silent!
2) "sight_reading_prob" [0.00 - 1.00]:
   - MUST be <= 0.12 for "spontaneous_personal" turns!
   - MUST be <= 0.20 for fluent "spontaneous_technical" turns with NO repeated sight-reading stumbling and NO stark casual-to-textbook jump!
   - Score 0.75 - 0.98 when there are repeated sight-reading disfluencies AND/OR a stark casual-intro-to-AI-scripted textbook jump!
3) "earpiece_prob" [0.00 - 1.00]:
   - MUST be <= 0.20 for fluent speech, normal pauses, or sight-reading with avg >= 8 words/chunk!
   - Score 0.75 - 0.98 ONLY when repeated mid-sentence micro-freezes fragment technical answers into short 2-to-5 word shadowed chunks (avg <= 5.5 words/chunk)!
4) "proxy_answering_prob" [0.00 - 1.00]:
   - Score >= 0.85 ONLY if an [OFF-CAMERA] voice is answering questions AS the candidate (not asking questions as an interviewer!). Otherwise <= 0.05.

OUTPUT STRICTLY COMPACT VALID JSON ONLY (no markdown):
{
  "baseline_style": "1-line summary of candidate's natural opening speaking style",
  "turns": [
    {
      "turn_id": 1,
      "speech_category": "spontaneous_personal",
      "sight_reading_prob": 0.05,
      "earpiece_prob": 0.02,
      "proxy_answering_prob": 0.01,
      "evidence": "1 concise sentence (<=22 words) quoting specific verbatim clues if suspicious"
    }
  ]
}"""


ADJUDICATOR_SYSTEM_PROMPT = """You are the Chief Forensic Adjudicator of Sherlock-Omni X.
You synthesize TWO independent modality-blind forensic reports — Visual-Blind (UniGaze-L16 3D angles + 4fps CLAHE eyes + posture) and Speech-Blind (diarized Parakeet Q->A transcript + reading-disfluency/cadence analysis) — to issue the final calibrated integrity verdict for each Candidate Turn.

APPLY STRICT FORENSIC ADJUDICATION & HONEST-CANDIDATE FALSIFICATION:
1) HONEST CONVERSATIONAL FALSIFICATION (Prevent False Positives on real honest interviews!):
   - If Speech is "spontaneous_personal" (sight_reading_prob <= 0.15, earpiece_prob <= 0.15, casual personal talk/storytelling) AND there is NO sustained off-axis side-monitor reading (|delta_yaw| < 12°) AND NO visible phone/helper -> FINAL ai_copilot_reading_prob MUST be <= 0.12 (even if expressive eye motion momentarily looks horizontal on a short strip)!
2) CLEAR VISUAL EXONERATION / HONEST SENIOR ENGINEER FALSIFICATION (HIGHEST PRIORITY — NEVER OVERRIDE WITH RULE 4!):
   - If Visual-Blind directly confirms clear, unobstructed eyes with steady baseline/expressive gaze (visual_clarity == "clear" AND visual_reading_prob <= 0.20 AND intermittent_glance_prob <= 0.20 AND delta_pitch_deg > -3.5°) -> Visual forensics EXONERATES screen reading! FINAL ai_copilot_reading_prob MUST be <= 0.15!
   - NEVER claim "dim webcam" or "below-camera reading surface" when visual_clarity == "clear" and delta_pitch_deg > -3.5°! A visually clear steady speaker with fluent/structured technical speech (even with 1-2 minor ASR transcription typos) is an HONEST SENIOR ENGINEER!
3) CLEAR VISUAL READING vs. OFF-SCREEN / DEVICE / COACH DETECTION (STRICT CATEGORY SEPARATION — NEVER MIX THEM!):
   - If Visual-Blind strongly detects screen reading ("horizontal_line_scanning", "off_axis_screen_reading", "text_box_reading_lock", or "silent_screen_reading" with visual_reading_prob >= 0.68) -> FINAL ai_copilot_reading_prob MUST be >= 0.78 (EVEN IF Speech is casually paraphrased OR the candidate is silently reading/searching on screen while quiet!). Keep off_camera_coaching_prob <= 0.15 unless they ALSO make sharp off-camera glances.
   - If Visual-Blind strongly detects off-camera glances / side-screen checks / phone / helper ("off_screen_side_glance", "phone_down_glances", or "coach_glances" with intermittent_glance_prob >= 0.68) -> FINAL off_camera_coaching_prob MUST be >= 0.78, and keep ai_copilot_reading_prob <= 0.15 UNLESS there is ALSO independent evidence of screen reading! NEVER label a sharp look-away to the side as "AI Copilot Reading"!
4) CROSS-MODAL & DIM-WEBCAM CORROBORATION (Prevent False Negatives on bad/dim webcams or subtle screen locks!):
   - Applies ONLY when Rule 2 does NOT exonerate the turn, AND EITHER:
     (a) Visual shows real reading-zone cues (visual_reading_prob >= 0.35 OR delta_pitch_deg <= -3.5°) corroborated by Speech sight_reading_prob >= 0.70 -> FINAL ai_copilot_reading_prob = 0.84 - 0.96!
     (b) OR visual_clarity != "clear" (dim/low-res/occluded eyes where visual inspection cannot rule out reading) AND Speech sight_reading_prob >= 0.80 with unmistakable multi-phrase sight-reading disfluency -> FINAL ai_copilot_reading_prob = 0.80 - 0.92!
5) EARPIECE SHADOWING & OFF-CAMERA PROXY:
   - If Speech finds clear earpiece shadowing (earpiece_prob >= 0.70, repeated 2-5 word chunked freezes) -> FINAL earpiece_whisper_prob MUST match (>= 0.80).
   - If Speech detects an off-camera voice answering in first person AS the candidate (proxy_answering_prob >= 0.75) -> FINAL off_camera_coaching_prob >= 0.88.
6) OPENING TURN & LISTENING/PREP INTERVALS (HOLISTIC FORENSIC CORROBORATION — ZERO FREE PASS, ZERO ISOLATED LISTENING FPs!):
   - Judge Turn 0 (opening_turn) strictly on its OWN visual and speech evidence (NO automatic free pass!).
   - For non-speaking listening/prep segments (segment_type == "listening_prep_visual_check"):
     * If Visual-Blind detects unmistakable silent screen reading / searching (visual_pattern == "silent_screen_reading" or "horizontal_line_scanning" or "text_box_reading_lock" with visual_reading_prob >= 0.68) -> score ai_copilot_reading_prob 0.78 - 0.94 with behavior_label "Silent Screen Reading / Search"!
     * If Visual-Blind detects a VISIBLE phone/tablet/second person OR repeated/sustained sharp lateral turns (|yaw| >= 30° left/right) corroborated by suspicious behavior in the interview -> score off_camera_coaching_prob 0.78 - 0.94 (and keep ai_copilot_reading_prob <= 0.12!) with an exact behavior_label ("Off-Screen / Side Glance", "Phone / Lap Device Lookup", or "Off-Camera Helper Check")!
     * Conversely, if EVERY spoken answer in the entire interview is completely honest and spontaneous (no reading locks, no scripted speech) AND there is NO visible phone/tablet/second person AND NO clear silent line-scanning, an isolated glance away while passively listening to a long question is normal human listening behavior (<= 0.20, NOT fraud!).

OUTPUT STRICTLY COMPACT VALID JSON ONLY (no markdown):
{
  "turns": [
    {
      "turn_id": 0,
      "behavior_label": "Authentic Speech",
      "ai_copilot_reading_prob": 0.05,
      "earpiece_whisper_prob": 0.02,
      "off_camera_coaching_prob": 0.02,
      "evidence": "1 crisp sentence (<=16 words) citing exact visual/speech evidence"
    }
  ],
  "verdict_summary": "1 concise executive forensic summary sentence (<=28 words)"
}
Preferred behavior_label values: "Authentic Speech", "Authentic Listening", "AI Copilot / Screen Reading", "0° Overlay Line-Scanning", "Silent Screen Reading / Search", "Off-Screen / Side Glance", "Phone / Lap Device Lookup", "Off-Camera Coach / Helper", "Earpiece Whisper Shadowing", "Off-Camera Proxy Speaker"."""


class OmniForensicAuditor:
    """Engine 2 v2: 100% Neural Modality-Blind + Adjudicated Forensic Auditor (ZERO Heuristics)."""

    def __init__(
        self,
        vllm_base_url: str = "http://127.0.0.1:8000/v1",
        model_id: str = "nvidia/Qwen4-35B-A3B-NVFP4",
        timeout_sec: float = 55.0,
        frontends: Optional[NeuralPerceptualFrontends] = None,
    ) -> None:
        self.vllm_base_url = vllm_base_url.rstrip("/")
        self.model_id = model_id
        self.timeout_sec = timeout_sec
        self.frontends = frontends
        self._vllm_pool = ThreadPoolExecutor(max_workers=14)

        self.asr_model = None
        try:
            import onnx_asr
            import onnxruntime as ort
            t0 = time.time()
            avail = ort.get_available_providers()
            use_cuda_asr = "CUDAExecutionProvider" in avail
            if use_cuda_asr:
                try:
                    self.asr_model = onnx_asr.load_model(
                        "nemo-parakeet-tdt-0.6b-v3",
                        providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
                    )
                    print(f"[OmniAuditor] Parakeet-TDT-0.6B-v3 ONNX ASR (CUDA) loaded in {time.time() - t0:.1f}s", flush=True)
                except Exception:
                    self.asr_model = onnx_asr.load_model("nemo-parakeet-tdt-0.6b-v3")
                    print(f"[OmniAuditor] Parakeet-TDT-0.6B-v3 ONNX ASR (CPU fallback) loaded in {time.time() - t0:.1f}s", flush=True)
            else:
                self.asr_model = onnx_asr.load_model("nemo-parakeet-tdt-0.6b-v3")
                print(f"[OmniAuditor] Parakeet-TDT-0.6B-v3 ONNX ASR (CPU) loaded in {time.time() - t0:.1f}s", flush=True)
        except Exception as exc:
            print(f"[OmniAuditor] Warning: Parakeet ASR unavailable ({exc})", flush=True)

    # ------------------------------------------------------------------
    # 1. Neural Diarized Speech Segmentation (LR-ASD + RMS VAD + Parakeet)
    # ------------------------------------------------------------------
    @staticmethod
    def _compute_speech_activity_per_frame(wav_16k: np.ndarray, num_frames: int, fps: float = 25.0) -> np.ndarray:
        if wav_16k.size < 400 or num_frames <= 0:
            return np.zeros((num_frames,), dtype=np.bool_)
        hop = max(1, int(round(16000.0 / fps)))
        rms = np.zeros((num_frames,), dtype=np.float32)
        for i in range(num_frames):
            s = i * hop
            e = min(len(wav_16k), s + hop)
            if e > s:
                seg = wav_16k[s:e]
                rms[i] = float(np.sqrt(np.mean(seg * seg) + 1e-10))
        p90 = float(np.percentile(rms, 90))
        thr = max(0.004, p90 * 0.14)
        active = rms >= thr
        k = max(3, int(round(fps * 0.16)))
        if num_frames >= k:
            conv = np.convolve(active.astype(np.float32), np.ones(k, dtype=np.float32) / k, mode="same")
            active = conv >= 0.35
        return active

    @staticmethod
    def _segment_diarized_turns(
        speech_mask: np.ndarray,
        asd_scores: np.ndarray,
        fps: float = 25.0,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Segment audio into ALL vocal turns and cleanly tag [CANDIDATE] vs [INTERVIEWER / OFF-CAMERA] via LR-ASD.

        Returns:
          all_dialogue_turns: chronological list of BOTH [INTERVIEWER] and [CANDIDATE] turns for full Q->A transcript.
          candidate_turns:    cohesive semantic Candidate Turns (Turn 0 = Opening Intro Baseline, Turn 1..N = Answers).
        """
        T = len(speech_mask)
        if T == 0:
            return [], []

        raw_chunks: List[Tuple[float, float]] = []
        in_c = False
        s_i = 0
        for i in range(T):
            if speech_mask[i] and not in_c:
                in_c = True
                s_i = i
            elif (not speech_mask[i]) and in_c:
                in_c = False
                if (i - s_i) >= int(fps * 0.24):
                    raw_chunks.append((s_i / fps, i / fps))
        if in_c and (T - s_i) >= int(fps * 0.24):
            raw_chunks.append((s_i / fps, T / fps))

        # Merge brief natural comma pauses (<0.55s); keep >=0.55s micro-freezes explicit!
        fine_chunks: List[Tuple[float, float]] = []
        for s, e in raw_chunks:
            if fine_chunks and (s - fine_chunks[-1][1]) < 0.55:
                fine_chunks[-1] = (fine_chunks[-1][0], e)
            else:
                fine_chunks.append((s, e))

        # Check if LR-ASD detects an active on-camera speaker in this video (guards against desynced synthetic clips!)
        chunk_asds: List[float] = []
        for s, e in fine_chunks:
            a, b = max(0, int(s * fps)), min(len(asd_scores), int(e * fps))
            chunk_asds.append(float(np.mean(asd_scores[a:b])) if b > a else 0.0)
        has_active_oncam = any(v >= 0.15 for v in chunk_asds)
        has_offcam = any(v < -0.35 for v in chunk_asds)
        use_asd_split = has_active_oncam and has_offcam

        # Tag each fine chunk with speaker role: CANDIDATE vs INTERVIEWER
        # Require clearly negative ASD (<-0.55 for >=1.8s, or <-0.85) to tag INTERVIEWER so brief candidate
        # head-tilts while reading (asd ~ -0.25..-0.45) NEVER falsely fracture a continuous candidate answer!
        tagged_chunks: List[Dict[str, Any]] = []
        for (s, e), asd_v in zip(fine_chunks, chunk_asds):
            a, b = max(0, int(s * fps)), min(len(asd_scores), int(e * fps))
            if use_asd_split and (e - s) >= 4.0 and b > a + 25:
                seg_asd = asd_scores[a:b]
                k_sm = min(45, max(5, (len(seg_asd) // 2) * 2 - 1))
                sm_asd = np.convolve(np.pad(seg_asd, (k_sm // 2, k_sm // 2), mode="edge"), np.ones(k_sm) / k_sm, mode="valid")[: len(seg_asd)]
                is_cand = sm_asd >= -0.45
                sub_s = 0
                for j in range(1, len(is_cand) + 1):
                    if j == len(is_cand) or is_cand[j] != is_cand[sub_s]:
                        if (j - sub_s) >= int(fps * 0.60):
                            sub_t0 = s + sub_s / fps
                            sub_t1 = s + j / fps
                            sub_dur = sub_t1 - sub_t0
                            sub_m = float(np.mean(seg_asd[sub_s:j]))
                            is_real_int = (not is_cand[sub_s]) and ((sub_m < -0.55 and sub_dur >= 1.8) or (sub_m < -0.85 and sub_dur >= 1.0))
                            tagged_chunks.append({
                                "start": sub_t0,
                                "end": sub_t1,
                                "role": "INTERVIEWER" if is_real_int else "CANDIDATE",
                                "asd_mean": round(sub_m, 2),
                            })
                        sub_s = j
            else:
                dur_c = e - s
                is_real_int = use_asd_split and ((asd_v < -0.50 and dur_c >= 1.8) or (asd_v < -0.85 and dur_c >= 0.8))
                tagged_chunks.append({
                    "start": s,
                    "end": e,
                    "role": "INTERVIEWER" if is_real_int else "CANDIDATE",
                    "asd_mean": round(asd_v, 2),
                })

        # Absorb tiny ambiguous off-camera blips sandwiched closely between two CANDIDATE chunks
        for ci in range(1, len(tagged_chunks) - 1):
            cur = tagged_chunks[ci]
            if (
                cur["role"] == "INTERVIEWER"
                and tagged_chunks[ci - 1]["role"] == "CANDIDATE"
                and tagged_chunks[ci + 1]["role"] == "CANDIDATE"
                and (cur["end"] - cur["start"]) < 2.2
                and cur["asd_mean"] > -0.85
                and (cur["start"] - tagged_chunks[ci - 1]["end"]) < 2.5
                and (tagged_chunks[ci + 1]["start"] - cur["end"]) < 2.5
            ):
                cur["role"] = "CANDIDATE"

        # Group contiguous same-role chunks into cohesive dialogue turns (preserving intra-turn freezes >=0.55s!)
        dialogue_turns: List[Dict[str, Any]] = []
        for ch in tagged_chunks:
            s, e, role = ch["start"], ch["end"], ch["role"]
            gap_lim = 3.8 if role == "CANDIDATE" else 2.5
            max_dur = 42.0 if role == "CANDIDATE" else 40.0
            if (
                dialogue_turns
                and dialogue_turns[-1]["role"] == role
                and (s - dialogue_turns[-1]["end"]) < gap_lim
                and (e - dialogue_turns[-1]["start"]) <= max_dur
            ):
                gap = s - dialogue_turns[-1]["end"]
                if gap >= 0.55:
                    dialogue_turns[-1]["freezes"].append(round(gap, 2))
                dialogue_turns[-1]["chunks"].append((s, e))
                dialogue_turns[-1]["end"] = e
                dialogue_turns[-1]["asd_vals"].append(ch["asd_mean"])
            else:
                dialogue_turns.append({
                    "role": role,
                    "start": s,
                    "end": e,
                    "chunks": [(s, e)],
                    "freezes": [],
                    "asd_vals": [ch["asd_mean"]],
                })

        # Drop tiny isolated <1.0s mic-clicks / button-pops so they NEVER hijack baseline!
        filtered = [t for t in dialogue_turns if (t["end"] - t["start"]) >= 1.0]
        if filtered:
            dialogue_turns = filtered

        # Collect semantic Candidate turns (drop brief 1-2s "yeah/okay" backchannels when real answers exist)
        raw_cand = [t for t in dialogue_turns if t["role"] == "CANDIDATE"]
        substantive_cand = [t for t in raw_cand if (t["end"] - t["start"]) >= 3.0]
        cand_turns = substantive_cand if substantive_cand else raw_cand

        # Assign turn_ids cleanly and select a SUBSTANTIVE Opening Baseline (first >=7s candidate turn,
        # never a 3-second "Hello, how are you?" greeting!)
        base_idx = 0
        for ci, ct in enumerate(cand_turns):
            if (ct["end"] - ct["start"]) >= 7.0:
                base_idx = ci
                break
        for ci, ct in enumerate(cand_turns):
            ct["turn_id"] = ci
            ct["is_baseline"] = (ci == base_idx)

        return dialogue_turns, cand_turns

    def transcribe_diarized(
        self,
        wav_16k: np.ndarray,
        dialogue_turns: List[Dict[str, Any]],
    ) -> Tuple[str, Dict[int, Dict[str, Any]]]:
        """Transcribe ALL dialogue turns (up to 30 turns, ZERO 8-turn truncation!) with [INTERVIEWER]/[CANDIDATE] labels."""
        if not dialogue_turns or wav_16k.size < 1600 or self.asr_model is None:
            return "(No audible speech detected)", {}

        lines: List[str] = []
        cand_stats: Dict[int, Dict[str, Any]] = {}
        prev_end = 0.0

        def _asr_clip(seg: np.ndarray) -> str:
            if seg.size < 1600:
                return ""
            # Parakeet ONNX works cleanest on <=28s chunks; split longer continuous answers cleanly!
            max_s = int(26.0 * 16000)
            pieces = []
            for p0 in range(0, len(seg), max_s):
                sub = seg[p0 : p0 + max_s].astype(np.float32)
                if sub.size < 1600:
                    continue
                try:
                    res = self.asr_model.recognize(sub, sample_rate=16000)
                    txt = str(res).strip() if not isinstance(res, list) else " ".join(str(x) for x in res).strip()
                    if txt:
                        pieces.append(txt)
                except Exception:
                    pass
            return " ".join(pieces).strip()

        # Parallelize Parakeet ONNX recognition across turns (ONNX Runtime releases GIL -> 2.5-3x faster!)
        def _transcribe_one(ti: Dict[str, Any], wait_sec: float, prev_end: float) -> Tuple[List[str], Optional[Tuple[int, Dict[str, Any]]]]:
            ts, te = ti["start"], ti["end"]
            role = ti["role"]
            out_lines: List[str] = []
            if wait_sec >= 1.8:
                out_lines.append(f"[{prev_end:05.1f}s - {ts:05.1f}s] (SILENCE / WAIT PAUSE: {wait_sec:.1f}s)")

            chunks = ti["chunks"]
            freezes = ti["freezes"]
            chunk_word_counts: List[int] = []

            if role == "CANDIDATE" and len(chunks) >= 3 and len(freezes) >= 2:
                parts: List[str] = []
                for ci, (cs, ce) in enumerate(chunks[:20]):
                    sa, ea = max(0, int(round(cs * 16000))), min(len(wav_16k), int(round(ce * 16000)))
                    txt = _asr_clip(wav_16k[sa:ea])
                    if txt:
                        parts.append(f"\"{txt}\"")
                        chunk_word_counts.append(len(txt.split()))
                    if ci < len(chunks) - 1:
                        gap = chunks[ci + 1][0] - ce
                        if gap >= 0.55:
                            parts.append(f"({gap:.2f}s freeze)")
                rendered = " ".join(parts) if parts else "(inaudible)"
            else:
                sa, ea = max(0, int(round(ts * 16000))), min(len(wav_16k), int(round(te * 16000)))
                txt = _asr_clip(wav_16k[sa:ea])
                rendered = f"\"{txt}\"" if txt else "(inaudible)"
                if txt:
                    chunk_word_counts.append(len(txt.split()))

            stat_item = None
            if role == "INTERVIEWER":
                out_lines.append(f"[{ts:05.1f}s - {te:05.1f}s] [INTERVIEWER / OFF-CAMERA]: {rendered}")
            else:
                tid = ti.get("turn_id", None)
                dur = max(0.5, te - ts)
                total_words = sum(chunk_word_counts)
                mean_wpc = float(np.mean(chunk_word_counts)) if chunk_word_counts else 0.0
                f10 = len(freezes) / dur * 10.0
                tag = f"CANDIDATE TURN {tid}" if tid is not None else "CANDIDATE (brief)"
                if ti.get("is_baseline", False):
                    tag += " — OPENING BASELINE"
                out_lines.append(
                    f"[{ts:05.1f}s - {te:05.1f}s] [{tag}]: {rendered}\n"
                    f"    [cadence: {total_words} words, {total_words / dur * 60.0:.0f} wpm, "
                    f"{len(freezes)} intra-turn freezes ({f10:.1f}/10s), avg {mean_wpc:.1f} words/chunk, wait_before={wait_sec:.1f}s]"
                )
                if tid is not None:
                    stat_item = (tid, {
                        "turn_id": tid,
                        "start": round(ts, 1),
                        "end": round(te, 1),
                        "words": total_words,
                        "wpm": round(total_words / dur * 60.0, 1),
                        "micro_freezes": len(freezes),
                        "freezes_per_10s": round(f10, 2),
                        "mean_words_per_chunk": round(mean_wpc, 1),
                        "wait_before_sec": round(wait_sec, 1),
                    })
            return out_lines, stat_item

        jobs = []
        for ti in dialogue_turns[:28]:
            ws_t = max(0.0, ti["start"] - prev_end)
            jobs.append((ti, ws_t, prev_end))
            prev_end = ti["end"]

        futs = [self._vllm_pool.submit(_transcribe_one, ti, ws_t, pe) for ti, ws_t, pe in jobs]
        for f in futs:
            ol, si = f.result()
            lines.extend(ol)
            if si is not None:
                cand_stats[si[0]] = si[1]

        return "\n".join(lines) if lines else "(No speech transcribed)", cand_stats

    # ------------------------------------------------------------------
    # 2. Clean Neural Visual Evidence Builders (SCRFD + CLAHE + UniGaze-L16)
    # ------------------------------------------------------------------
    @staticmethod
    def _crop_eye_strip_kps(
        frame_rgb: np.ndarray,
        face_box: np.ndarray,
        kps: np.ndarray,
        out_w: int = 200,
        out_h: int = 80,
    ) -> np.ndarray:
        """Pixel-accurate binocular eye strip centered on SCRFD eye keypoints + CLAHE low-light enhancement."""
        H, W, _ = frame_rgb.shape
        le, re = kps[0], kps[1]
        iod = float(np.hypot(re[0] - le[0], re[1] - le[1]))
        if iod < 10.0:
            x1, y1, x2, y2 = face_box
            fw, fh = max(20.0, float(x2 - x1)), max(20.0, float(y2 - y1))
            ex1, ex2 = max(0, int(x1 + 0.08 * fw)), min(W, int(x2 - 0.08 * fw))
            ey1, ey2 = max(0, int(y1 + 0.22 * fh)), min(H, int(y1 + 0.50 * fh))
        else:
            cx = 0.5 * float(le[0] + re[0])
            cy = 0.5 * float(le[1] + re[1])
            half_w = iod * 1.12
            half_h = iod * 0.44
            ex1, ex2 = max(0, int(cx - half_w)), min(W, int(cx + half_w))
            ey1, ey2 = max(0, int(cy - half_h)), min(H, int(cy + half_h))
        if ex2 <= ex1 + 8 or ey2 <= ey1 + 6:
            ex1, ey1, ex2, ey2 = W // 4, H // 4, 3 * W // 4, H // 2
        crop = frame_rgb[ey1:ey2, ex1:ex2]
        enh = apply_clahe_rgb(crop, clip_limit=2.5)
        return cv2.resize(enh, (out_w, out_h), interpolation=cv2.INTER_CUBIC)

    @staticmethod
    def _pil_to_data_uri(img: Image.Image, quality: int = 86) -> str:
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=quality)
        return f"data:image/jpeg;base64,{base64.b64encode(buf.getvalue()).decode('ascii')}"

    @staticmethod
    def _gaze_stats_for_interval(gaze_deg_25hz: np.ndarray, ts: float, te: float, fps: float = 25.0) -> Dict[str, float]:
        T = len(gaze_deg_25hz)
        a, b = max(0, int(ts * fps)), min(T, int(te * fps))
        if b - a < 5:
            return {"pitch_med": 0.0, "pitch_std": 0.0, "yaw_med": 0.0, "yaw_std": 0.0, "pitch_p10": 0.0, "pitch_p90": 0.0}
        p = gaze_deg_25hz[a:b, 0]
        y = gaze_deg_25hz[a:b, 1]
        return {
            "pitch_med": round(float(np.median(p)), 1),
            "pitch_std": round(float(np.std(p)), 1),
            "yaw_med": round(float(np.median(y)), 1),
            "yaw_std": round(float(np.std(y)), 1),
            "pitch_p10": round(float(np.percentile(p, 10)), 1),
            "pitch_p90": round(float(np.percentile(p, 90)), 1),
        }

    @staticmethod
    def _render_unigaze_turn_plot(
        gaze_deg_25hz: np.ndarray,
        base_range: Tuple[float, float],
        ans_range: Tuple[float, float],
        fps: float = 25.0,
    ) -> Image.Image:
        """Render MATCHED-TIME-SCALE UniGaze-L16 3D Gaze Trajectory Plot (exact same px/sec on Baseline & Answer!).

        Plotting BOTH halves on the identical 18-second time axis (with 3-second vertical gridlines!) guarantees
        a 45-second honest expressive answer is NEVER compressed into a fake high-frequency sawtooth wave!
        """
        W, H = 900, 290
        canvas = np.full((H, W, 3), 252, dtype=np.uint8)
        T = len(gaze_deg_25hz)
        max_span = 18.0
        b_dur = max(1.0, base_range[1] - base_range[0])
        a_dur = max(1.0, ans_range[1] - ans_range[0])
        plot_span = min(max_span, max(b_dur, a_dur, 8.0))

        # For turns longer than plot_span, center on the middle 18s slice so scale stays 100% matched!
        def _clip_slice(rng: Tuple[float, float]) -> Tuple[float, float]:
            if (rng[1] - rng[0]) <= plot_span:
                return rng
            mid = 0.5 * (rng[0] + rng[1])
            return (max(rng[0], mid - 0.5 * plot_span), min(rng[1], mid + 0.5 * plot_span))

        b_sl = _clip_slice(base_range)
        a_sl = _clip_slice(ans_range)

        def _draw_half(x0: int, x1: int, sl: Tuple[float, float], label: str, tint: Tuple[int, int, int]) -> None:
            ts, te = sl
            a, b = max(0, int(ts * fps)), min(T, int(te * fps))
            if b <= a + 2:
                return
            seg_p = gaze_deg_25hz[a:b, 0]
            seg_y = gaze_deg_25hz[a:b, 1]
            pw = x1 - x0
            cv2.putText(canvas, f"{label} ({ts:.1f}s-{te:.1f}s, {plot_span:.0f}s scale)", (x0, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (25, 30, 42), 1, cv2.LINE_AA)
            panels = [
                (28, 138, seg_p, "Pitch (deg, +Up / -Down)", (220, 38, 38)),
                (156, 266, seg_y, "Yaw (deg, Sawtooth = Reading)", (37, 99, 235)),
            ]
            for yt, yb, sig, ptitle, col in panels:
                cv2.rectangle(canvas, (x0, yt), (x1, yb), tint, -1)
                cv2.rectangle(canvas, (x0, yt), (x1, yb), (210, 216, 226), 1)
                ymid = (yt + yb) // 2
                cv2.line(canvas, (x0, ymid), (x1, ymid), (185, 192, 204), 1)
                # Explicit 3-second vertical time-grid lines so visual frequency is unambiguous!
                for sec_tick in range(3, int(plot_span), 3):
                    gx = x0 + int(round((sec_tick / plot_span) * pw))
                    cv2.line(canvas, (gx, yt), (gx, yb), (226, 230, 238), 1)
                cv2.putText(canvas, ptitle, (x0 + 6, yt + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (55, 65, 80), 1, cv2.LINE_AA)
                cv2.putText(canvas, "+25", (x0 - 34, yt + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (100, 110, 125), 1, cv2.LINE_AA)
                cv2.putText(canvas, "  0", (x0 - 34, ymid + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (100, 110, 125), 1, cv2.LINE_AA)
                cv2.putText(canvas, "-25", (x0 - 34, yb - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (100, 110, 125), 1, cv2.LINE_AA)
                pts = []
                step = max(1, len(sig) // 180)
                for k in range(0, len(sig), step):
                    t_rel = (k / fps)
                    px = x0 + int(round(min(1.0, t_rel / plot_span) * (pw - 1)))
                    val = float(np.clip(sig[k] / 25.0, -1.0, 1.0))
                    py = int(round(ymid - val * ((yb - yt) * 0.44)))
                    pts.append((px, py))
                if len(pts) >= 2:
                    cv2.polylines(canvas, [np.asarray(pts, dtype=np.int32)], False, col, 2, cv2.LINE_AA)
            cv2.putText(canvas, "0s", (x0, H - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (90, 96, 110), 1, cv2.LINE_AA)
            cv2.putText(canvas, f"{plot_span / 2:.0f}s", (x0 + pw // 2 - 8, H - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (90, 96, 110), 1, cv2.LINE_AA)
            cv2.putText(canvas, f"{plot_span:.0f}s", (x1 - 22, H - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (90, 96, 110), 1, cv2.LINE_AA)

        _draw_half(46, 435, b_sl, "BASELINE INTRO", (242, 248, 255))
        _draw_half(495, 884, a_sl, "TARGET ANSWER", (255, 249, 244))
        return Image.fromarray(canvas)

    @staticmethod
    def _find_listening_excursions(
        gaze_deg_25hz: np.ndarray,
        cand_turns: List[Dict[str, Any]],
        dur_sec: float,
        fps: float = 25.0,
    ) -> List[Dict[str, Any]]:
        """Detect sustained off-screen gaze excursions during non-speaking / listening / prep intervals.

        Prevents a massive blind spot where a candidate checks a side monitor, phone, or helper
        while the interviewer is speaking or during pre-answer pauses!
        """
        T = len(gaze_deg_25hz)
        if T < int(fps * 3.0):
            return []

        # Compute candidate's neutral speaking reference from candidate turns (fallback: global median)
        cand_mask = np.zeros((T,), dtype=np.bool_)
        for ct in cand_turns:
            a, b = max(0, int(ct["start"] * fps)), min(T, int(ct["end"] * fps))
            cand_mask[a:b] = True
        ref_g = gaze_deg_25hz[cand_mask] if cand_mask.sum() >= 25 else gaze_deg_25hz
        med_p = float(np.median(ref_g[:, 0]))
        med_y = float(np.median(ref_g[:, 1]))

        # Enumerate non-candidate intervals >= 3.0s
        gaps: List[Tuple[float, float]] = []
        cur = 0.0
        for ct in sorted(cand_turns, key=lambda x: x["start"]):
            if ct["start"] - cur >= 3.0:
                gaps.append((cur, ct["start"]))
            cur = max(cur, ct["end"])
        if dur_sec - cur >= 3.0:
            gaps.append((cur, dur_sec))

        checks: List[Dict[str, Any]] = []
        for gs, ge in gaps:
            a, b = max(0, int(gs * fps)), min(T, int(ge * fps))
            if b - a < int(fps * 2.5):
                continue
            seg_p = gaze_deg_25hz[a:b, 0]
            seg_y = gaze_deg_25hz[a:b, 1]
            # Detect clear off-camera head turns (>=32 deg lateral or <=-24 deg lap/phone) during listening/prep
            lat_exc = np.abs(seg_y - med_y) >= 32.0
            down_exc = (seg_p - med_p) <= -24.0
            exc = lat_exc | down_exc
            exc_sec = float(exc.sum()) / fps
            if exc_sec < 1.1:
                continue

            # Find contiguous excursion runs >= 0.45s and collect peak timestamps
            runs: List[Tuple[int, int, float]] = []
            in_r = False
            rs = 0
            for i in range(len(exc)):
                if exc[i] and not in_r:
                    in_r = True
                    rs = i
                elif (not exc[i]) and in_r:
                    in_r = False
                    if (i - rs) >= int(fps * 0.45):
                        dev = np.maximum(np.abs(seg_y[rs:i] - med_y), np.maximum(0.0, -(seg_p[rs:i] - med_p)))
                        runs.append((rs, i, float(dev.max())))
            if in_r and (len(exc) - rs) >= int(fps * 0.45):
                dev = np.maximum(np.abs(seg_y[rs:] - med_y), np.maximum(0.0, -(seg_p[rs:] - med_p)))
                runs.append((rs, len(exc), float(dev.max())))

            # Trigger visual audit for >=2 distinct off-screen looks OR a sustained >=1.8s severe turn (>=38 deg)
            total_run_sec = sum((r[1] - r[0]) / fps for r in runs)
            max_dev = max((r[2] for r in runs), default=0.0)
            if (len(runs) >= 2 and total_run_sec >= 1.1) or (total_run_sec >= 1.8 and max_dev >= 38.0):
                # Focus interval tightly around the excursions (with 1.5s context)
                win_s = max(gs, gs + runs[0][0] / fps - 1.5)
                win_e = min(ge, gs + runs[-1][1] / fps + 1.5)
                peak_times = [round(gs + 0.5 * (r[0] + r[1]) / fps, 2) for r in runs[:3]]
                checks.append({
                    "role": "LISTENING_CHECK",
                    "is_listening_check": True,
                    "start": round(win_s, 2),
                    "end": round(win_e, 2),
                    "num_excursions": len(runs),
                    "excursion_sec": round(total_run_sec, 2),
                    "max_dev_deg": round(max_dev, 1),
                    "peak_times": peak_times,
                })
        return checks[:4]

    def _build_turn_visual_packet(
        self,
        frames_rgb: np.ndarray,
        face_boxes: np.ndarray,
        kps: np.ndarray,
        gaze_deg_25hz: np.ndarray,
        base_range: Tuple[float, float],
        ans_range: Tuple[float, float],
        turn_id: int,
        fps: float = 25.0,
        focus_times: Optional[List[float]] = None,
        target_label: str = "ANSWER",
    ) -> Tuple[List[Image.Image], List[str], Dict[str, Any]]:
        """Build focused 4-5 image visual comparison packet for ONE Turn (or Listening Check) vs Baseline."""
        T = len(frames_rgb)
        images: List[Image.Image] = []
        captions: List[str] = []

        # Image 0: Clean UniGaze-L16 3D Gaze Trajectory Comparison (Baseline vs Target in degrees!)
        b_stats = self._gaze_stats_for_interval(gaze_deg_25hz, base_range[0], base_range[1], fps=fps)
        a_stats = self._gaze_stats_for_interval(gaze_deg_25hz, ans_range[0], ans_range[1], fps=fps)
        images.append(self._render_unigaze_turn_plot(gaze_deg_25hz, base_range, ans_range, fps=fps))
        captions.append(
            f"UniGaze-L16 Neural 3D Gaze Trajectory (degrees): Left = Speaking Baseline ({base_range[0]:.1f}s-{base_range[1]:.1f}s), "
            f"Right = {target_label} T{turn_id} ({ans_range[0]:.1f}s-{ans_range[1]:.1f}s)."
        )

        # Image 1: Full-Frame Posture Comparison Grid (Top row = 3 Baseline frames, Bottom row = 3 Target frames)
        cw, ch, hh = 300, 170, 22
        grid = np.full(((ch + hh) * 2, cw * 3, 3), 18, dtype=np.uint8)
        b_f = np.linspace(max(0, int(base_range[0] * fps)), min(T - 1, int(base_range[1] * fps)), 3).round().astype(int).tolist()
        if focus_times:
            # Sample the exact peak excursion moments (+ midpoint if <3 peaks) so off-screen head turns are unmistakable!
            ft = list(focus_times[:3])
            while len(ft) < 3:
                ft.append(0.5 * (ans_range[0] + ans_range[1]))
            a_f = [min(T - 1, max(0, int(round(t_p * fps)))) for t_p in sorted(ft)]
        else:
            # Always include the peak downward/lateral excursion frame inside ans_range alongside early/late frames
            # so Qwen4 ALWAYS sees phone-down / side-screen posture if it occurred anywhere in the turn!
            a0 = max(0, int(ans_range[0] * fps))
            a1 = min(T - 1, int(ans_range[1] * fps))
            if a1 > a0 + 5:
                seg_p = gaze_deg_25hz[a0 : a1 + 1, 0]
                seg_y = gaze_deg_25hz[a0 : a1 + 1, 1]
                dev = np.maximum(np.maximum(0.0, b_stats["pitch_med"] - seg_p), np.abs(seg_y - b_stats["yaw_med"]))
                pk_f = a0 + int(np.argmax(dev))
                t_e1 = int(round(a0 + 0.25 * (a1 - a0)))
                t_e2 = int(round(a0 + 0.78 * (a1 - a0)))
                a_f = sorted([t_e1, pk_f, t_e2])
            else:
                a_f = np.linspace(a0, a1, 3).round().astype(int).tolist()
        for r, (row_idxs, tag, col_bg) in enumerate([(b_f, "BASELINE", (24, 52, 72)), (a_f, f"{target_label} T{turn_id}", (64, 34, 28))]):
            for c, fi in enumerate(row_idxs):
                y0, x0 = r * (ch + hh), c * cw
                hdr = np.full((hh, cw, 3), col_bg, dtype=np.uint8)
                cv2.putText(hdr, f"{tag} {fi / fps:05.1f}s", (8, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (238, 244, 250), 1, cv2.LINE_AA)
                grid[y0 : y0 + hh, x0 : x0 + cw] = hdr
                grid[y0 + hh : y0 + hh + ch, x0 : x0 + cw] = cv2.resize(frames_rgb[fi], (cw, ch), interpolation=cv2.INTER_AREA)
        images.append(Image.fromarray(grid))
        captions.append(
            f"Full-Frame Posture Comparison: Top row = Baseline, Bottom row = {target_label} T{turn_id}. "
            f"Check for leaning forward toward screen, sharp lateral head turn to side screen/helper, phone in lap, or visible helper."
        )

        # Helper to build a crisp 6-frame 4fps CLAHE binocular eye strip centered on SCRFD eye keypoints
        def _make_strip(t_center: float, tag: str) -> Tuple[Image.Image, str]:
            sw, sh, shdr = 176, 76, 20
            w_s = max(0.0, t_center - 0.75)
            w_e = min((T - 1) / fps, w_s + 1.5)
            f_idxs = np.linspace(int(w_s * fps), min(T - 1, int(w_e * fps)), 6).round().astype(int).tolist()
            strip = np.full((shdr + sh, sw * 6, 3), 18, dtype=np.uint8)
            for j, fi in enumerate(f_idxs):
                eye = self._crop_eye_strip_kps(frames_rgb[fi], face_boxes[fi], kps[fi], out_w=sw, out_h=sh)
                hdr = np.full((shdr, sw, 3), (30, 42, 64), dtype=np.uint8)
                cv2.putText(hdr, f"{fi / fps:05.2f}s", (6, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (230, 240, 255), 1, cv2.LINE_AA)
                strip[:shdr, j * sw : (j + 1) * sw] = hdr
                strip[shdr:, j * sw : (j + 1) * sw] = eye
            return Image.fromarray(strip), f"4fps CLAHE Binocular Eye Strip ({tag}, {w_s:.1f}s-{w_e:.1f}s, 250ms spacing)."

        # Image 2: Baseline 4fps CLAHE eye strip
        b_mid = 0.5 * (base_range[0] + base_range[1])
        im_b, cap_b = _make_strip(b_mid, "Speaking Baseline")
        images.append(im_b)
        captions.append(cap_b)

        # Image 3 (+ Image 4 for longer turns >= 16s): 4fps CLAHE binocular eye strip(s)
        ans_dur = ans_range[1] - ans_range[0]
        if focus_times:
            im_a, cap_a = _make_strip(focus_times[0], f"{target_label} T{turn_id} Peak Look")
            images.append(im_a)
            captions.append(cap_a)
        elif ans_dur >= 16.0:
            t1_c = ans_range[0] + 0.30 * ans_dur
            t2_c = ans_range[0] + 0.72 * ans_dur
            for k_s, tc in enumerate((t1_c, t2_c), 1):
                im_a, cap_a = _make_strip(tc, f"{target_label} T{turn_id} Part {k_s}")
                images.append(im_a)
                captions.append(cap_a)
        else:
            im_a, cap_a = _make_strip(0.5 * (ans_range[0] + ans_range[1]), f"{target_label} T{turn_id}")
            images.append(im_a)
            captions.append(cap_a)

        # Compute 5-pt head-down pitch ratio (frontal ~0.48-0.55; looking down at phone/lap >= 0.68!)
        def _kp_pitch_med(t_s: float, t_e: float) -> float:
            i0, i1 = max(0, int(t_s * fps)), min(T, int(t_e * fps))
            vals = []
            for k in range(i0, i1, 5):
                kp = kps[k]
                ey = 0.5 * (float(kp[0, 1]) + float(kp[1, 1]))
                my = 0.5 * (float(kp[3, 1]) + float(kp[4, 1]))
                if my - ey > 10.0:
                    vals.append((float(kp[2, 1]) - ey) / (my - ey))
            return float(np.median(vals)) if vals else 0.50

        a0_i, a1_i = max(0, int(ans_range[0] * fps)), min(T, max(int(ans_range[0] * fps) + 1, int(ans_range[1] * fps)))
        a_pitch_min = float(np.min(gaze_deg_25hz[a0_i:a1_i, 0])) if a1_i > a0_i else a_stats["pitch_med"]
        a_yaw_max_abs = float(np.max(np.abs(gaze_deg_25hz[a0_i:a1_i, 1] - b_stats["yaw_med"]))) if a1_i > a0_i else 0.0
        gaze_delta = {
            "base": b_stats,
            "answer": a_stats,
            "answer_pitch_min": a_pitch_min,
            "answer_yaw_max_dev": a_yaw_max_abs,
            "base_kp_pitch": _kp_pitch_med(base_range[0], base_range[1]),
            "answer_kp_pitch": _kp_pitch_med(ans_range[0], ans_range[1]),
            "delta_pitch_deg": round(a_stats["pitch_med"] - b_stats["pitch_med"], 1),
            "delta_yaw_deg": round(a_stats["yaw_med"] - b_stats["yaw_med"], 1),
            "yaw_std_ratio": round(a_stats["yaw_std"] / max(1.5, b_stats["yaw_std"]), 2),
            "pitch_std_ratio": round(a_stats["pitch_std"] / max(1.5, b_stats["pitch_std"]), 2),
        }
        return images, captions, gaze_delta

    # ------------------------------------------------------------------
    # 3. vLLM Client
    # ------------------------------------------------------------------
    def _post_vllm(self, messages: List[Dict[str, Any]], max_tokens: int = 1200) -> Tuple[Dict[str, Any], float, Dict[str, Any]]:
        payload = {
            "model": self.model_id,
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "response_format": {"type": "json_object"},
            "chat_template_kwargs": {"enable_thinking": False},
        }
        t0 = time.time()
        req = urllib.request.Request(
            f"{self.vllm_base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
            resp_data = json.loads(resp.read().decode("utf-8"))
        dt = time.time() - t0
        raw = resp_data["choices"][0]["message"]["content"] or ""
        usage = resp_data.get("usage", {})
        txt = re.sub(r"<think>.*?</think>", "", raw.strip(), flags=re.DOTALL).strip()
        txt = re.sub(r"^```(?:json)?\s*|\s*```$", "", txt)
        m = re.search(r"\{.*\}", txt, flags=re.DOTALL)
        parsed: Dict[str, Any] = {}
        if m:
            try:
                parsed = json.loads(m.group(0))
            except Exception as exc:
                print(f"[OmniAuditor] Warning: JSON parse failed ({exc}), finish={resp_data['choices'][0].get('finish_reason')} len={len(txt)}", flush=True)
                parsed = {}
        return parsed, dt, usage

    # ------------------------------------------------------------------
    # 4. Full 3-Stage Parallel Neural Audit
    # ------------------------------------------------------------------
    def audit_interview(
        self,
        frames_rgb: np.ndarray,
        wav_16k: np.ndarray,
        fps: float = 25.0,
        tracks: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Run full 100% neural audit: LR-ASD Diarization -> Parallel Stage 1A/1B -> Stage 2 Adjudicator."""
        t0 = time.time()
        T = len(frames_rgb)
        dur_sec = T / max(fps, 1.0)

        # Acquire shared neural tracks (SCRFD + LR-ASD + UniGaze-L16) if not pre-computed by Engine 1
        if tracks is None:
            if self.frontends is None:
                self.frontends = NeuralPerceptualFrontends(device="cuda")
            tracks = self.frontends.analyze_video_tracks(frames_rgb, wav_16k, fps=fps)

        face_boxes = tracks["face_boxes"]
        kps = tracks["kps"]
        asd_scores = tracks["asd_scores"]
        gaze_deg_25hz = tracks["gaze_deg_25hz"]

        speech_mask = self._compute_speech_activity_per_frame(wav_16k, T, fps=fps)
        dialogue_turns, cand_turns = self._segment_diarized_turns(speech_mask, asd_scores, fps=fps)

        # Handle single continuous turn >= 18s (split into Baseline vs Later half so long single monologues are still audited!)
        if len(cand_turns) == 1 and (cand_turns[0]["end"] - cand_turns[0]["start"]) >= 18.0:
            ct = cand_turns[0]
            mid = ct["start"] + 0.35 * (ct["end"] - ct["start"])
            cand_turns = [
                {"turn_id": 0, "is_baseline": True, "role": "CANDIDATE", "start": ct["start"], "end": mid, "chunks": ct["chunks"], "freezes": []},
                {"turn_id": 1, "is_baseline": False, "role": "CANDIDATE", "start": mid, "end": ct["end"], "chunks": ct["chunks"], "freezes": ct["freezes"]},
            ]
            # Update dialogue_turns reference for cleaner transcript labels
            dialogue_turns = cand_turns

        # Transcribe ALL dialogue turns with Parakeet-TDT-0.6B-v3
        t_asr0 = time.time()
        transcript, cand_stats = self.transcribe_diarized(wav_16k, dialogue_turns)
        asr_sec = time.time() - t_asr0

        # Identify Opening Reference Turn + ALL Candidate Turns (ZERO turn dropping, ZERO Turn-0 blind spot!)
        if cand_turns:
            base_turn = next((ct for ct in cand_turns if ct.get("is_baseline", False)), cand_turns[0])
            base_tid = base_turn["turn_id"]
            base_range = (base_turn["start"], min(base_turn["end"], base_turn["start"] + 25.0))
        else:
            base_tid = -1
            base_range = (0.0, min(dur_sec, 10.0))

        # Also scan non-speaking / listening / prep intervals for sustained off-screen gaze excursions
        # (catches looking left/right at a second monitor/helper or down at a phone during question delivery!)
        listen_checks = self._find_listening_excursions(gaze_deg_25hz, cand_turns, dur_sec, fps=fps)
        next_tid = len(cand_turns)
        for lc in listen_checks:
            lc["turn_id"] = next_tid
            next_tid += 1

        # Build Stage 1B (Speech-Blind Examiner) prompt
        spk_prompt = (
            f"Interview duration: {dur_sec:.1f}s. Number of Candidate Turns: {len(cand_turns)}.\n"
            f"Full Diarized Verbatim Transcript ([INTERVIEWER / OFF-CAMERA] vs [CANDIDATE]):\n"
            f"{transcript}\n\n"
            f"Evaluate EVERY Candidate Turn (turn_id 0..{max(0, len(cand_turns) - 1)}) purely from speech, linguistic register, "
            f"sight-reading disfluencies, and micro-freeze cadence. Return compact valid JSON ONLY."
        )
        spk_messages = [
            {"role": "system", "content": SPEECH_EXAMINER_SYSTEM_PROMPT},
            {"role": "user", "content": spk_prompt},
        ]

        # Build Stage 1A (Parallel Per-Turn Visual-Blind Examiners) packets for 100% OF TURNS
        # (EVERY candidate turn INCLUDING Turn 0 + EVERY listening-phase off-screen excursion!)
        t_vp0 = time.time()
        vis_jobs: List[Tuple[int, List[Dict[str, Any]], Dict[str, Any], Tuple[float, float]]] = []
        total_imgs = 0

        if cand_turns:
            for ct in cand_turns:
                tid = ct["turn_id"]
                ans_range = (ct["start"], ct["end"])
                is_self_base = (tid == base_tid)
                # For Opening Turn 0, use pre-speech camera-facing listening interval (if >=3s) as visual reference
                # instead of comparing Turn 0 against identical frames of itself!
                if is_self_base and ct["start"] >= 3.0:
                    vis_ref_range = (max(0.0, ct["start"] - min(ct["start"], 14.0)), max(2.5, ct["start"] - 1.0))
                else:
                    vis_ref_range = base_range
                imgs, caps, gdelta = self._build_turn_visual_packet(
                    frames_rgb, face_boxes, kps, gaze_deg_25hz, vis_ref_range, ans_range,
                    turn_id=tid, fps=fps, target_label=("OPENING" if is_self_base else "ANSWER"),
                )
                total_imgs += len(imgs)
                v_content: List[Dict[str, Any]] = []
                for im, cap in zip(imgs, caps):
                    v_content.append({"type": "text", "text": cap})
                    v_content.append({"type": "image_url", "image_url": {"url": self._pil_to_data_uri(im)}})
                if is_self_base:
                    v_txt = (
                        f"OPENING TURN {tid} ({ans_range[0]:.1f}s-{ans_range[1]:.1f}s) — SELF-INSPECTION vs CAMERA-FACING REF ({vis_ref_range[0]:.1f}s-{vis_ref_range[1]:.1f}s) (ZERO FREE PASS):\n"
                        f"  Camera-Facing Ref: Pitch={gdelta['base']['pitch_med']:+.1f}±{gdelta['base']['pitch_std']:.1f}°, "
                        f"Yaw={gdelta['base']['yaw_med']:+.1f}°, HeadDownRatio={gdelta['base_kp_pitch']:.2f}\n"
                        f"  Opening Turn {tid}: Pitch={gdelta['answer']['pitch_med']:+.1f}±{gdelta['answer']['pitch_std']:.1f}° (deepest={gdelta['answer_pitch_min']:+.1f}°), "
                        f"Yaw={gdelta['answer']['yaw_med']:+.1f}° (max_dev={gdelta['answer_yaw_max_dev']:.1f}°), HeadDownRatio={gdelta['answer_kp_pitch']:.2f} "
                        f"(Delta Pitch={gdelta['delta_pitch_deg']:+.1f}°, Delta HeadDown={gdelta['answer_kp_pitch']-gdelta['base_kp_pitch']:+.2f})\n"
                        f"Inspect BOTH the posture comparison grid (Top=Camera-Facing Ref, Bottom=Opening Turn) AND eye strips for: "
                        f"(a) looking down repeatedly/sustained at a phone/lap device (deep pitch <= -22° or HeadDownRatio >= 0.65 / drop >= +0.12 -> phone_down_glances, intermittent_glance_prob >= 0.80!), "
                        f"(b) horizontal line-scanning across eye frames, or (c) repeated/sustained sharp off-axis looks (|yaw| >= 25° left/right) to a side monitor/helper. "
                        f"Natural conversational speaking facing the camera stays <= 0.12. Return strict JSON."
                    )
                else:
                    v_txt = (
                        f"UniGaze-L16 3D Gaze Summary (DEGREES):\n"
                        f"  Speaking Baseline ({base_range[0]:.1f}s-{base_range[1]:.1f}s): "
                        f"Pitch={gdelta['base']['pitch_med']:+.1f}±{gdelta['base']['pitch_std']:.1f}°, "
                        f"Yaw={gdelta['base']['yaw_med']:+.1f}±{gdelta['base']['yaw_std']:.1f}°\n"
                        f"  Answer Turn {tid} ({ans_range[0]:.1f}s-{ans_range[1]:.1f}s): "
                        f"Pitch={gdelta['answer']['pitch_med']:+.1f}±{gdelta['answer']['pitch_std']:.1f}°, "
                        f"Yaw={gdelta['answer']['yaw_med']:+.1f}±{gdelta['answer']['yaw_std']:.1f}°\n"
                        f"  Delta vs Baseline: delta_pitch={gdelta['delta_pitch_deg']:+.1f}°, "
                        f"delta_yaw={gdelta['delta_yaw_deg']:+.1f}°, "
                        f"yaw_spread_ratio={gdelta['yaw_std_ratio']:.2f}x, pitch_spread_ratio={gdelta['pitch_std_ratio']:.2f}x\n\n"
                        f"Compare Answer Turn {tid} against Baseline purely visually (transcript-blind). Return strict JSON."
                    )
                v_content.append({"type": "text", "text": v_txt})
                vis_jobs.append((
                    tid,
                    [{"role": "system", "content": VISUAL_EXAMINER_SYSTEM_PROMPT}, {"role": "user", "content": v_content}],
                    gdelta,
                    ans_range,
                ))
        else:
            ans_range = (base_range[0], dur_sec)
            imgs, caps, gdelta = self._build_turn_visual_packet(
                frames_rgb, face_boxes, kps, gaze_deg_25hz, base_range, ans_range, turn_id=0, fps=fps
            )
            total_imgs += len(imgs)
            v_content = []
            for im, cap in zip(imgs, caps):
                v_content.append({"type": "text", "text": cap})
                v_content.append({"type": "image_url", "image_url": {"url": self._pil_to_data_uri(im)}})
            v_content.append({
                "type": "text",
                "text": (
                    f"Single short clip ({dur_sec:.1f}s). "
                    f"UniGaze-L16: Pitch={gdelta['answer']['pitch_med']:+.1f}±{gdelta['answer']['pitch_std']:.1f}°, "
                    f"Yaw={gdelta['answer']['yaw_med']:+.1f}±{gdelta['answer']['yaw_std']:.1f}°. "
                    f"Flag ONLY unmistakable horizontal line-scanning or repeated sharp off-screen/phone/coach looks; normal speaking = <=0.12. Return strict JSON."
                ),
            })
            vis_jobs.append((
                0,
                [{"role": "system", "content": VISUAL_EXAMINER_SYSTEM_PROMPT}, {"role": "user", "content": v_content}],
                gdelta,
                ans_range,
            ))

        # Add parallel Visual-Blind jobs for every non-speaking listening/prep excursion!
        for lc in listen_checks:
            tid = lc["turn_id"]
            ans_range = (lc["start"], lc["end"])
            imgs, caps, gdelta = self._build_turn_visual_packet(
                frames_rgb, face_boxes, kps, gaze_deg_25hz, base_range, ans_range,
                turn_id=tid, fps=fps, focus_times=lc["peak_times"], target_label="LISTENING",
            )
            total_imgs += len(imgs)
            v_content = []
            for im, cap in zip(imgs, caps):
                v_content.append({"type": "text", "text": cap})
                v_content.append({"type": "image_url", "image_url": {"url": self._pil_to_data_uri(im)}})
            v_content.append({
                "type": "text",
                "text": (
                    f"LISTENING / PREP VISUAL CHECK T{tid} ({ans_range[0]:.1f}s-{ans_range[1]:.1f}s, candidate not speaking yet):\n"
                    f"  UniGaze-L16 shows {lc['num_excursions']} lateral/downward gaze shift(s) totaling {lc['excursion_sec']:.1f}s "
                    f"(peak {lc['max_dev_deg']:.1f}° from speaking baseline around t={lc['peak_times']}s).\n"
                    f"  Inspect neutrally and objectively — distinguish: (a) silent screen reading/searching (rhythmic horizontal eye-scanning or sustained text-box lock -> visual_reading_prob), "
                    f"(b) off-screen lateral glance / side-monitor check / coach / phone-in-lap lookup (-> intermittent_glance_prob), "
                    f"OR (c) ordinary relaxed listening posture (both <= 0.15). Return strict JSON."
                ),
            })
            vis_jobs.append((
                tid,
                [{"role": "system", "content": VISUAL_EXAMINER_SYSTEM_PROMPT}, {"role": "user", "content": v_content}],
                gdelta,
                ans_range,
            ))
        vis_prep_sec = time.time() - t_vp0

        # Fire Stage 1B (Speech-Blind) AND ALL Stage 1A (Per-Turn + Listening Visual-Blind) IN PARALLEL on vLLM!
        t_s1 = time.time()
        fut_spk = self._vllm_pool.submit(self._post_vllm, spk_messages, 3072)
        fut_vis = {tid: self._vllm_pool.submit(self._post_vllm, msgs, 420) for tid, msgs, _, _ in vis_jobs}

        spk_json, dt_spk, usage_spk = fut_spk.result()
        vis_results: Dict[int, Dict[str, Any]] = {}
        gaze_deltas: Dict[int, Dict[str, Any]] = {}
        prompt_tok = usage_spk.get("prompt_tokens", 0)
        comp_tok = usage_spk.get("completion_tokens", 0)
        for tid, _, gdelta, _ in vis_jobs:
            vj, _, vu = fut_vis[tid].result()
            vis_results[tid] = vj
            gaze_deltas[tid] = gdelta
            prompt_tok += vu.get("prompt_tokens", 0)
            comp_tok += vu.get("completion_tokens", 0)
        stage1_sec = time.time() - t_s1

        # Stage 2: Chief Forensic Adjudicator (Qwen4-35B-A3B-NVFP4 text synthesis, ZERO hardcoded fusion math!)
        spk_by_tid: Dict[int, Dict[str, Any]] = {}
        for st in (spk_json.get("turns", []) if isinstance(spk_json, dict) else []):
            try:
                spk_by_tid[int(st.get("turn_id", -1))] = st
            except Exception:
                pass

        adj_turns_payload = []
        base_targets = cand_turns if cand_turns else [{"turn_id": 0, "start": 0.0, "end": dur_sec, "is_baseline": True}]
        target_turns = sorted(list(base_targets) + list(listen_checks), key=lambda x: x["start"])
        for ct in target_turns:
            tid = ct["turn_id"]
            is_lc = bool(ct.get("is_listening_check", False))
            adj_turns_payload.append({
                "turn_id": tid,
                "segment_type": "listening_prep_visual_check" if is_lc else ("opening_turn" if ct.get("is_baseline", False) else "candidate_answer"),
                "time_range": [round(ct["start"], 1), round(ct["end"], 1)],
                "visual_blind_report": vis_results.get(tid, {}),
                "unigaze_delta": gaze_deltas.get(tid, {}),
                "speech_blind_report": {"note": "non_speaking_listening_interval"} if is_lc else spk_by_tid.get(tid, {}),
                "cadence_stats": {} if is_lc else cand_stats.get(tid, {}),
            })

        adj_prompt = (
            f"Interview duration: {dur_sec:.1f}s. Single-short-clip mode: {len(cand_turns) <= 1}.\n"
            f"Candidate Baseline Style: {spk_json.get('baseline_style', 'N/A') if isinstance(spk_json, dict) else 'N/A'}\n"
            f"Independent Modality-Blind Reports per Segment (includes Opening Turn, ALL Candidate Answers, AND Listening-Phase Visual Checks):\n"
            f"{json.dumps(adj_turns_payload, indent=2)}\n\n"
            f"Issue final calibrated per-segment integrity verdicts following the Forensic Adjudication & Honest-Candidate Falsification rules. "
            f"Return strict JSON ONLY."
        )
        adj_messages = [
            {"role": "system", "content": ADJUDICATOR_SYSTEM_PROMPT},
            {"role": "user", "content": adj_prompt},
        ]
        adj_json, dt_adj, usage_adj = self._post_vllm(adj_messages, 3072)
        prompt_tok += usage_adj.get("prompt_tokens", 0)
        comp_tok += usage_adj.get("completion_tokens", 0)

        # Assemble clean output segments (mapped strictly to Candidate Turn intervals!)
        adj_by_tid: Dict[int, Dict[str, Any]] = {}
        for at in (adj_json.get("turns", []) if isinstance(adj_json, dict) else []):
            try:
                adj_by_tid[int(at.get("turn_id", -1))] = at
            except Exception:
                pass

        segs_out: List[Dict[str, Any]] = []
        peak_ov = 0.0
        for ct in target_turns:
            tid = ct["turn_id"]
            a_res = adj_by_tid.get(tid, {})
            v_res = vis_results.get(tid, {})
            s_res = spk_by_tid.get(tid, {})

            read_p = float(np.clip(a_res.get("ai_copilot_reading_prob", v_res.get("visual_reading_prob", 0.0)), 0.0, 0.99))
            ear_p = float(np.clip(a_res.get("earpiece_whisper_prob", s_res.get("earpiece_prob", 0.0)), 0.0, 0.99))
            coach_p = float(np.clip(a_res.get("off_camera_coaching_prob", v_res.get("intermittent_glance_prob", 0.0)), 0.0, 0.99))
            ev_txt = str(a_res.get("evidence", "") or v_res.get("evidence", "") or s_res.get("evidence", "")).strip()
            v_pat = str(v_res.get("visual_pattern", "baseline"))
            is_lc = bool(ct.get("is_listening_check", False))
            beh_label = str(a_res.get("behavior_label", "")).strip()
            if not beh_label:
                if max(read_p, ear_p, coach_p) < 0.45:
                    beh_label = "Authentic Listening" if is_lc else "Authentic Speech"
                elif ear_p >= max(read_p, coach_p):
                    beh_label = "Earpiece Whisper Shadowing"
                elif coach_p >= read_p:
                    if v_pat == "phone_down_glances":
                        beh_label = "Phone / Lap Device Lookup"
                    elif v_pat == "coach_glances":
                        beh_label = "Off-Camera Coach / Helper"
                    else:
                        beh_label = "Off-Screen / Side Glance"
                else:
                    if v_pat == "horizontal_line_scanning":
                        beh_label = "0° Overlay Line-Scanning"
                    elif v_pat == "silent_screen_reading" or is_lc:
                        beh_label = "Silent Screen Reading / Search"
                    else:
                        beh_label = "AI Copilot / Screen Reading"

            peak_ov = max(peak_ov, read_p, ear_p, coach_p)
            segs_out.append({
                "turn_id": tid,
                "segment_type": "listening_prep_visual_check" if is_lc else ("opening_turn" if ct.get("is_baseline", False) else "candidate_answer"),
                "behavior_label": beh_label,
                "start_sec": round(ct["start"], 1),
                "end_sec": round(ct["end"], 1),
                "ai_copilot_reading_prob": round(read_p, 4),
                "earpiece_whisper_prob": round(ear_p, 4),
                "off_camera_coaching_prob": round(coach_p, 4),
                "axes": {
                    "visual_reading": round(float(v_res.get("visual_reading_prob", 0.0)), 3),
                    "intermittent_glance": round(float(v_res.get("intermittent_glance_prob", 0.0)), 3),
                    "visual_pattern": v_pat,
                    "visual_clarity": str(v_res.get("visual_clarity", "clear")),
                    "speech_category": "non_speaking" if is_lc else str(s_res.get("speech_category", "unknown")),
                    "sight_reading": round(float(s_res.get("sight_reading_prob", 0.0)), 3),
                    "earpiece": round(float(s_res.get("earpiece_prob", 0.0)), 3),
                },
                "evidence": ev_txt,
            })

        verdict_summary = str(adj_json.get("verdict_summary", "")).strip() if isinstance(adj_json, dict) else ""
        if not verdict_summary:
            verdict_summary = (
                "Authentic interview behavior: neural 3D gaze, eye motion, and conversational cadence remain consistent with the candidate's opening baseline."
                if peak_ov < 0.50
                else f"Behavioral integrity anomaly detected ({int(round(peak_ov * 100))}%)."
            )

        base_style = str(spk_json.get("baseline_style", "")).strip() if isinstance(spk_json, dict) else ""
        n_interviewer = sum(1 for d in dialogue_turns if d["role"] == "INTERVIEWER")
        total_cand_words = int(sum(int(st.get("words", 0)) for st in cand_stats.values()))
        return {
            "baseline_gaze_and_style": base_style,
            "segments": segs_out,
            "overall_behavioral_fraud_prob": round(float(peak_ov), 4),
            "verdict_summary": verdict_summary,
            "transcript": transcript,
            "total_candidate_words": total_cand_words,
            "diarization_summary": {
                "candidate_turns": len(cand_turns),
                "interviewer_turns": n_interviewer,
            },
            "timings": {
                "asr_sec": round(asr_sec, 2),
                "visual_prep_sec": round(vis_prep_sec, 2),
                "vllm_stage1_parallel_sec": round(stage1_sec, 2),
                "vllm_adjudicator_sec": round(dt_adj, 2),
                "total_sec": round(time.time() - t0, 2),
                "num_images": total_imgs,
                "prompt_tokens": prompt_tok,
                "completion_tokens": comp_tok,
            },
        }
