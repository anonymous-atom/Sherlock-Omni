<div align="center">

<img src=".github/assets/hero.png" alt="Sherlock-Omni" width="100%" />

<br />
<br />

<a href="https://github.com/anonymous-atom/Sherlock-Omni/releases"><img src="https://img.shields.io/badge/Version-v2%20(Latest)-2564D9?style=for-the-badge" alt="Version v2" /></a>
<a href="https://huggingface.co/Vidushee/sherlock-omni-private"><img src="https://img.shields.io/badge/Weights-Hugging%20Face-111827?style=for-the-badge&logo=huggingface&logoColor=2564D9" alt="Hugging Face Weights" /></a>
<img src="https://img.shields.io/badge/GPU-Single%2016GB%20VRAM-111827?style=for-the-badge&logo=nvidia&logoColor=2564D9" alt="Single 16GB GPU" />
<img src="https://img.shields.io/badge/Python-3.11%2B-111827?style=for-the-badge&logo=python&logoColor=2564D9" alt="Python 3.11+" />

<p>
  <strong>Single-GPU forensic engine for detecting face swaps, AI-generated videos, talking avatars, cloned voices, and A/V desync.</strong>
</p>

<p>
  <a href="#hosted-api-recommended">Hosted API</a> &nbsp;&middot;&nbsp;
  <a href="#run-locally-cli">Run Locally</a> &nbsp;&middot;&nbsp;
  <a href="#interpreting-the-output">Interpreting the Output</a> &nbsp;&middot;&nbsp;
  <a href="#weights--setup-details">Weights</a> &nbsp;&middot;&nbsp;
  <a href="#benchmarks">Benchmarks</a>
</p>

</div>

---

## Demo

<div align="center">

<a href=".github/assets/Sherlock-Omni-v2.mp4">
  <img src=".github/assets/demo.webp" alt="Sherlock-Omni v2 demo preview" width="100%" />
</a>

<br />
<br />

<a href=".github/assets/Sherlock-Omni-v2.mp4">
  <img src="https://img.shields.io/badge/%E2%96%B6%20Watch%20Demo%20Video-1080p%20%C2%B7%20Sound-2564D9?style=for-the-badge&labelColor=111827" alt="Watch Demo Video (1080p · Sound)" />
</a>

</div>

---

## Hosted API (Recommended)

Fastest way to test both `v2` (latest) and `v1` (baseline) with **no GPU or local install**:

* **Web UI:** [`https://sherlock.eigenlabs.online`](https://sherlock.eigenlabs.online)
* **Interactive API Docs:** [`https://sherlock.eigenlabs.online/docs`](https://sherlock.eigenlabs.online/docs)

```bash
# Test v2 (latest, default)
curl -X POST https://sherlock.eigenlabs.online/api/analyze \
  -F "video=@sample.mp4" \
  -F "version=v2"

# Compare v1 (baseline) on the exact same video
curl -X POST https://sherlock.eigenlabs.online/api/analyze \
  -F "video=@sample.mp4" \
  -F "version=v1"
```

> [!NOTE]
> **Hosted API Limits:** Due to Cloudflare proxy limits, the hosted endpoint supports videos **up to 40 seconds** and **under 90 MB** per upload.

---

## Run Locally (CLI)

Requires Python 3.11+, `ffmpeg`, and a 16 GB+ NVIDIA GPU. Model weights download automatically on first run from the public Hugging Face repo ([`Vidushee/sherlock-omni-private`](https://huggingface.co/Vidushee/sherlock-omni-private)) with **no token required**.

### 1. Install

```bash
git clone https://github.com/anonymous-atom/Sherlock-Omni.git && cd Sherlock-Omni
pip install -e .
```

### 2. Run on Any Video (`v2` Latest or `v1` Baseline)

```bash
# Run v2 (latest, default)
sherlock-detect --version v2 --input sample.mp4

# Run v1 (baseline) on the exact same video to compare
sherlock-detect --version v1 --input sample.mp4
```

<details>
<summary><strong>More usage:</strong> audio, batch folders, JSON export, pre-downloading weights, and Web UI</summary>

```bash
# Pre-download weights without running inference
sherlock-detect --download-weights

# Standalone audio
sherlock-detect --version v2 --input voice.wav

# Batch an entire directory and save full per-window JSON reports
sherlock-detect --version v2 --input ./clips_dir --out_json report.json

# Launch the interactive Web Workbench & REST API on port 8081
python -m sherlock.engine.server --host 0.0.0.0 --port 8081
```

You can also inspect or check out each release directly via Git tags (`git checkout v1` / `git checkout v2`).

</details>

---

## Interpreting the Output

Both versions use the same columns. This example shows v2 results for a real call, a live face swap, an AI-generated video, and a talking avatar.

```text
[Sherlock-Omni v2]
File                         | Type  | Tier     | Risk   | Swap   | LipSyn | Voice  | AVSync | Sec
---------------------------------------------------------------------------------------------------
real_live_clip_02.mp4        | video | LOW      |   4.5% |   0.9% |   4.7% |   0.0% |   0.0% | 13.5s
fake_swap1080p_clip_01.mp4   | video | CRITICAL | 100.0% |  97.4% | 100.0% |   0.0% |   0.0% | 11.6s
fake_df26_Veo_3.1_00.mp4     | video | CRITICAL |  92.3% |   1.9% |  91.5% |   0.9% |   1.3% |  1.6s
fake_vc_infinitetalk_00.mp4  | video | CRITICAL |  98.0% |   0.2% |  97.2% |   0.2% |   6.1% |  1.7s
```

### Decision Thresholds & Channels

| Tier | `Risk` Score | Meaning |
|---|---|---|
| `LOW` | `< 42%` | Likely authentic media |
| `MODERATE` | `42% - 59%` | Borderline signal, review manually |
| `HIGH` | `60% - 79%` | Flagged manipulation (alert cutoff is `60%`) |
| `CRITICAL` | `>= 80%` | High-confidence deepfake detection |

| Column | JSON Key | What It Measures |
|---|---|---|
| `Swap` | `face_swap` | Real-time & offline face-swap identity replacement |
| `LipSyn` | `face_reenact_lipsync` | Talking avatars, lip-sync, whole-frame AI videos, and replay loops |
| `Voice` | `voice_clone_vc` | Neural TTS, zero-shot voice cloning, and real-time voice conversion |
| `AVSync` | `av_proxy_desync` | Proxy speaker voice switch or audio-visual lip desynchronization |

When using `--out_json`, each report also includes timestamped `suspicious_segments`, per-window scores (`windows`), and a plain-English `forensic_summary`.

---

## Weights & Setup Details

<details>
<summary><strong>Model Weights & Caching</strong> (public Hugging Face, zero token needed)</summary>

On first run, `sherlock-detect` fetches only the 6 required deepfake checkpoints from [`Vidushee/sherlock-omni-private`](https://huggingface.co/Vidushee/sherlock-omni-private) into `~/.cache/sherlock_omni` (override with `export SHERLOCK_ROOT=/path/to/dir`):

* `checkpoints/sherlock_omni_v2_realworld/best_sherlock_omni.pt` (multimodal fusion engine)
* `checkpoints/visual_specialist_v2/best_visual_specialist_v2.pt` (face-seam visual specialist)
* `checkpoints/audio_specialist_xlsr/best_audio_specialist.pt` (audio spoof specialist)
* `checkpoints/lr_asd/finetuning_TalkSet.model` (active speaker gating)
* `checkpoints/face_landmarker.task` & `checkpoints/wavlm_sv_cohort_mean.pt`

In `v2` mode, the 22M FP16 ONNX whole-frame co-specialist (`Thermostatic/community-forensics-frontier-detector-2026-08`) also auto-downloads cleanly from Hugging Face.

</details>

<details>
<summary><strong>REST API Endpoints</strong> (hosted at <code>sherlock.eigenlabs.online</code> or local <code>python -m sherlock.engine.server</code>)</summary>

| Endpoint | Method | Purpose |
|---|---|---|
| `/` | `GET` | Interactive Web Workbench (Video & Audio upload, `v1`/`v2` selector) |
| `/docs` | `GET` | Interactive Swagger API documentation |
| `/health` | `GET` | Service readiness, loaded models, and upload limits |
| `/api/analyze` | `POST` | Full video + audio deepfake analysis (`video` file + `version=v2\|v1`) |
| `/api/analyze-audio` | `POST` | Standalone audio deepfake analysis (`audio` file + `version=v2\|v1`) |
| `/api/jobs/analyze` | `POST` | Async video submission returning a `job_id` (poll `GET /api/jobs/{job_id}`) |

</details>

<details>
<summary><strong>Repository Layout & Training Stages</strong></summary>

```text
src/sherlock/
├── cli.py           # sherlock-detect CLI (v1 / v2)
├── paths.py         # portable weight resolution & HF auto-download
├── taxonomy.py      # deepfake channels & report schema
├── engine/          # SherlockEngine, SCRFD + LR-ASD frontends, FastAPI server
├── models/          # visual_specialist_v2, wholeframe_aigc, audio_stream, av_sync,
│                    # vjepa_extractor, sherlock_omni, effort_svd, losses
├── data/            # video/audio decoding, 25Hz kinematics, WebRTC augmentation
├── eval/            # ROC-AUC, EER, TPR@FPR, ECE & temperature scaling
└── training/        # Stage 0A/0B specialists, Stage 1 SSL AV-Sync, Stage 2 fusion

scripts/
├── data/            # audio & visual deepfake dataset builders
├── training/        # zero-leakage threshold calibration
├── eval/            # per-generator zero-shot evaluation
├── inference/       # detect_deepfake.py CLI wrapper
└── deploy/          # 1-command GPU deployment script
```

Training entrypoints:
* **Visual Specialist:** `python -m sherlock.training.train_visual_specialist_v2`
* **Audio Specialist:** `python -m sherlock.training.train_audio_specialist`
* **A/V Sync SSL:** `python -m sherlock.training.stage1_ssl`
* **Multimodal Fusion:** `python -m sherlock.training.train_sherlock_omni`

</details>

---

## Benchmarks

<div align="center">
  <img src=".github/assets/benchmarks.png" alt="Sherlock-Omni Benchmark Scores on 100% Unseen Data" width="100%" />
</div>
