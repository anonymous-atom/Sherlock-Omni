# Sherlock-Omni X v2.5 — Live Interview Forensic & Anti-Cheating Engine

Production multimodal deepfake & behavioral cheating detection engine for live video interviews.

## Quick 1-Command Deploy (Any GPU Machine)

Requires an NVIDIA GPU with >= 80 GB VRAM (RTX PRO 6000 / H100 / H200 / B200 / B300), Python 3.12, and `ffmpeg`:

```bash
export HF_TOKEN="hf_..."
curl -sSL -H "Authorization: Bearer $HF_TOKEN" \
  https://huggingface.co/Vidushee/sherlock-omni-private/resolve/main/scripts/deploy_anywhere.sh \
  -o deploy_anywhere.sh
bash deploy_anywhere.sh
```

The server comes up on `http://0.0.0.0:8081` (`GET /health`, `POST /api/analyze`, `GET /api/history`, and live Web UI).

## Included Weights & Assets

| Path | Role |
|---|---|
| `checkpoints/visual_specialist_v2/best_visual_specialist_v2.pt` | **Sherlock-Visual-X v2** (384×384 DINOv3-ViT-L/16 + Effort-SVD r=32 + Dual-Zone Inner-vs-Outer SRM/FFT + 3 disentangled heads, trained on 35+ families through Dec 2026) |
| `checkpoints/sherlock_omni_v2_realworld/best_sherlock_omni.pt` | **Engine 1 Multimodal Fusion** (Visual + Audio + Kinematics + V-JEPA 2 + A/V Sync + Person-Relative Baseline Contrast) |
| `checkpoints/audio_specialist_xlsr/best_audio_specialist.pt` | **Stage-0 XLS-R Audio Deepfake Guard** (Wav2Vec2-XLS-R-300M) |
| `checkpoints/lr_asd/finetuning_TalkSet.model` | **IJCV-2025 LR-ASD** (25 Hz neural audio-visual active speaker detector) |
| `checkpoints/face_landmarker.task` | **MediaPipe Face Landmarker** (18-dim facial kinematics) |
| `checkpoints/wavlm_sv_cohort_mean.pt` | **VoxCeleb WavLM-SV** cohort centering vector for speaker verification |
| `assets/interviewer_audio/`, `assets/interviewer_video/` | Realistic AI interviewer voice & video assets for live demo interviews |

## Auto-Downloaded HuggingFace Base Models (Downloaded Automatically on First Boot)

- `nvidia/Qwen4-35B-A3B-NVFP4` (served via vLLM on `127.0.0.1:8000`)
- `nvidia/parakeet-tdt-0.6b-v3` (ASR word timestamps)
- `UniGaze/UniGaze-models` (`unigaze_l16_joint.safetensors`)
- `timm` `vit_large_patch16_dinov3.lvd1689m`
- `facebook/vjepa2-vitl-fpc64-256`
- `facebook/wav2vec2-xls-r-300m` & `microsoft/wavlm-base-plus-sv`
- InsightFace `buffalo_l` (SCRFD 5-point detector)
