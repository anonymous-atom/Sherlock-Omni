# Sherlock-Omni — Multimodal Video, Audio & Image Deepfake Detection Engine

Production forensic engine for detecting synthetic visual manipulation, audio deepfakes, and audio-visual desynchronization across live calls, recorded videos, standalone audio, and images. Runs on a single 16 GB+ NVIDIA GPU (~10–12 GiB VRAM).

## Detection Capabilities

| Channel | Modality | Threats Covered | Core Components |
|---|---|---|---|
| **Face Swap** (`face_swap`) | Video / Image | Real-time & offline identity replacement (InSwapper, FaceFusion, Deep-Live-Cam, UniFace, SimSwap, BlendFace, E4S, FSGAN) | **Sherlock-Visual-X v2** (384×384 DINOv3-L/16 + Effort-SVD + Dual-Zone SRM/FFT) + **SherlockOmni** |
| **Lip-Sync / Avatar / Video-DiT** (`face_reenact_lipsync`) | Video / Image | Portrait puppetry, talking avatars, diffusion lip-sync, video-DiT synthesis, virtual-camera replay loops (LivePortrait, HeyGen, MuseTalk, LatentSync, Kling, Veo, Sora, Wan2, InfiniteTalk) | **Sherlock-Visual-X v2** + **V-JEPA 2** temporal continuity + **SherlockOmni** |
| **Voice Clone / TTS / VC** (`voice_clone_vc`) | Audio / Video | Zero-shot TTS, neural voice cloning, real-time voice conversion & neural audio codecs (ElevenLabs, F5-TTS, Chatterbox, Seed-VC, RVC, ASVspoof5, CodecFake) | **Wav2Vec2-XLS-R-300M + Nes2Net** + **LR-ASD** active-speech gating |
| **Proxy Speaker / A/V Desync** (`av_proxy_desync`) | Video + Audio | Lip-mouthing, dubbed/swapped speakers, off-camera proxy voice & live VC pipeline latency | **InfoNCE AV-Sync** + **WavLM-SV** cohort-centered speaker verification |

## System Architecture

1. **Perceptual Frontends (`src/sherlock/engine/neural_frontends.py`)**
   - **SCRFD (5-point detector):** Tracks faces and extracts frontal 1.45× 384×384 crops including face-to-background blending boundaries.
   - **LR-ASD (25 Hz active speaker detector):** Separates active on-camera speech from silence or off-camera voices before audio spoofing and speaker verification.
2. **Spatial, Acoustic & Temporal Encoders (`src/sherlock/models/`)**
   - **Visual Specialist (`visual_specialist_v2.py`):** DINOv3-ViT-L/16 adapted with orthogonal **Effort-SVD** (`effort_svd.py`) plus dual-zone inner-vs-outer **SRM/FFT** frequency contrast and three disentangled heads (`is_fake`, `face_swap`, `reenact`).
   - **Audio Specialist (`audio_stream.py`):** Multi-layer **Wav2Vec2-XLS-R-300M** with **Nes2Net** multi-scale temporal aggregation for codec-robust voice spoof detection.
   - **World-Model & Kinematics (`vjepa_extractor.py`, `kinematics.py`, `av_sync.py`):** **V-JEPA 2** temporal continuity residuals, 25 Hz 3D facial kinematics + prosody, and **InfoNCE** phoneme-viseme alignment.
3. **Multimodal Fusion & Person-Relative Calibration (`sherlock_omni.py`, `inference.py`)**
   - Fuses visual, audio, kinematics, and A/V sync embeddings over 4-second windows with a cross-modal Transformer and person-relative baseline contrast (comparing later windows against the subject's own clean intro baseline to handle diverse cameras, lighting, and microphones).
   - Applies calibrated operating thresholds and temporal persistence checks to maintain low false-positive rates on real WebRTC/webcam streams.

## Quick Inference (CLI)

```bash
export SHERLOCK_ROOT=/workspace/sherlock_god

# Video + Audio analysis
PYTHONPATH=src python scripts/inference/detect_deepfake.py --input sample.mp4

# Standalone Audio analysis
PYTHONPATH=src python scripts/inference/detect_deepfake.py --input voice.wav

# Standalone Image analysis
PYTHONPATH=src python scripts/inference/detect_deepfake.py --input portrait.jpg

# Batch folder with JSON report
PYTHONPATH=src python scripts/inference/detect_deepfake.py --input ./media_dir --out_json report.json
```

## REST API & Forensic Workbench

```bash
PYTHONPATH=src SHERLOCK_ROOT=/workspace/sherlock_god python -m sherlock.engine.server --host 0.0.0.0 --port 8081
```

| Endpoint | Method | Purpose |
|---|---|---|
| `/` | `GET` | Interactive Forensic Workbench UI (Video / Audio / Image upload & run history) |
| `/health` | `GET` | Service & model readiness status |
| `/api/analyze` | `POST` | Full video + audio deepfake analysis (`video` upload field) |
| `/api/analyze-audio` | `POST` | Standalone audio deepfake analysis (`audio` upload field) |
| `/api/analyze-image` | `POST` | Standalone portrait image analysis (`image` upload field) |
| `/api/history` | `GET` | List saved forensic runs |

## Training, Calibration & Evaluation

```text
scripts/
├── data/        # Visual, audio, frontier expansion & multimodal dataset builders
├── training/    # Real-world fine-tuning & zero-leakage threshold calibration
├── eval/        # Per-generator zero-shot evaluation
├── inference/   # CLI runner for video, audio & image detection
└── deploy/      # 1-command GPU deployment script
```

- **Stage 0A (Visual Specialist v2):** `python -m sherlock.training.train_visual_specialist_v2`
- **Stage 0B (Audio Specialist):** `python -m sherlock.training.train_audio_specialist`
- **Stage 1 (A/V Sync SSL):** `python -m sherlock.training.stage1_ssl`
- **Stage 2 (Multimodal Fusion):** `python -m sherlock.training.train_sherlock_omni` → `scripts/training/finetune_realworld.py`
- **Calibration & Zero-Shot Eval:** `scripts/training/calibrate_visual_v2.py` and `scripts/eval/eval_zeroshot_visual_v2.py`

## Deployment

```bash
export HF_TOKEN="hf_..."
export HF_REPO_ID="your-org/sherlock-omni-weights"
bash scripts/deploy/deploy_anywhere.sh
```
