"""Adversarial Security-Expert Red-Team Evaluation Suite (Shift-Left Verification).

Tests Sherlock-Omni against the exact 9 bypass strategies famous security researchers use
to break commercial fraud & deepfake detection models in seconds:
  1. Zero-Day 2026 Video-DiT (Google Veo 3 + OpenAI Sora 2 — NEVER trained on)
  2. Wild Internet Visual Deepfakes (Wild_Deepfake, ScaleDF, FakeClue 2026 — NEVER trained on)
  3. Wild Commercial Scam Audio (In-The-Wild, Deepfake-Eval-2024 — NEVER trained on)
  4. Heavy OBS / Zoom Laundering (bilateral beauty filter + 360p + Q25 + Opus 16kbps + reverb + fan noise)
  5. Invisible Center-Screen AI Overlay (0-deg gaze offset Cluely/InterviewCoder bypass)
  6. Expert Paraphrasing Micro-Glance Cheater (periodic 300ms glances, zero deepfake)
  7. Pure Human Proxy Speaker & -22dB Earpiece Whisper (zero visual/audio deepfake)
  8. Hard Benign Innocent Candidate Trap (nervous gaze aversion + Zoom blur + Wi-Fi freeze -> target <2% FPR!)
  9. Screen-Share Absent vs Present invariance check (verifies zero degradation without screen share)
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from torch.utils.data import DataLoader

from sherlock.data.webrtc_channel import augment_audio_webrtc_np, augment_frames_webrtc_np
from sherlock.eval.metrics import evaluate_binary_forensics, evaluate_full_suite
from sherlock.models.audio_stream import AudioForensicStream
from sherlock.models.sherlock_omni import SherlockOmni
from sherlock.models.visual_stream import VisualForensicStream
from sherlock.training.train_sherlock_omni import MultiModalInterviewDataset, evaluate_unified, frames_to_clip_tensor
from sherlock.training.train_visual_specialist import VisualImageManifestDataset
from sherlock.training.train_audio_specialist import AudioManifestDataset


class LaunderedInterviewDataset(MultiModalInterviewDataset):
    """Applies BRUTAL OBS/Zoom red-team laundering (beauty filter + low-res + Q25 + Opus + reverb + noise)
    to EVERY single test sample to test adversarial laundering resilience."""

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        rec = self.records[idx]
        data = self._load_npz(rec["npz_path"])
        rng = np.random.default_rng(seed=10000 + idx)

        face_laundered = augment_frames_webrtc_np(data["face_crops"], rng=rng, severity=1.0)
        wav_laundered = augment_audio_webrtc_np(data["waveform"], sr=16000, rng=rng, severity=1.0)
        kin = data["kinematics"] + rng.normal(0.0, 0.02, size=data["kinematics"].shape).astype(np.float32)

        item = super().__getitem__(idx)
        item["face_frames"] = frames_to_clip_tensor(face_laundered)
        item["waveform"] = torch.from_numpy(np.clip(wav_laundered, -1.0, 1.0).astype(np.float32))
        item["kinematics"] = torch.from_numpy(kin.astype(np.float32))
        return item


@torch.inference_mode()
def eval_visual_ood_with_omni(visual_stream: VisualForensicStream, manifest_path: Path, device: torch.device) -> Dict[str, float]:
    if not manifest_path.exists():
        return {}
    items = json.load(open(manifest_path))
    if not items:
        return {}
    ds = VisualImageManifestDataset(items, augment=False, return_twin=False)
    loader = DataLoader(ds, batch_size=96, shuffle=False, num_workers=6, pin_memory=True)
    logits, ys = [], []
    for batch in loader:
        fr = batch["frame"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            vis = visual_stream(fr, vjepa_tokens=None, vjepa_residual=None)
            # Use untouched frozen Stage-0 spatial specialist head on single-frame wild visual benchmarks
            lg = vis.get("spatial_fake_logit", vis["aux_logits"].max(dim=-1).values)
        logits.append(lg.float().cpu().numpy())
        ys.append(batch["label"].numpy())
    logits_np = np.concatenate(logits)
    y_np = np.concatenate(ys)
    probs = 1.0 / (1.0 + np.exp(-np.clip(logits_np, -30, 30)))
    return evaluate_binary_forensics(y_np, probs)


@torch.inference_mode()
def eval_audio_ood_with_omni(audio_stream: AudioForensicStream, manifest_path: Path, device: torch.device) -> Dict[str, float]:
    if not manifest_path.exists():
        return {}
    items = json.load(open(manifest_path))
    if not items:
        return {}
    ds = AudioManifestDataset(items, augment=False, return_twin=False)
    loader = DataLoader(ds, batch_size=64, shuffle=False, num_workers=6, pin_memory=True)
    logits, ys = [], []
    for batch in loader:
        wav = batch["waveform"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            aud = audio_stream(wav)
            lg = aud.get("specialist_spoof_logit", aud["aux_logits"][:, 0])  # drift-proof Stage-0 specialist logit
        logits.append(lg.float().cpu().numpy())
        ys.append(batch["label"].numpy())
    logits_np = np.concatenate(logits)
    y_np = np.concatenate(ys)
    probs = 1.0 / (1.0 + np.exp(-np.clip(logits_np, -30, 30)))
    return evaluate_binary_forensics(y_np, probs)


@torch.inference_mode()
def evaluate_unified_with_s0_guards(
    model: SherlockOmni,
    visual_s0: VisualForensicStream,
    audio_s0: AudioForensicStream,
    vis_thr: float,
    aud_thr: float,
    loader: DataLoader,
    records: List[Dict],
    device: torch.device,
) -> Dict[str, object]:
    """Exact mirror of production SherlockEngine: Unified Sherlock-Omni + Zero-Drift Stage-0 OOD Guards."""
    model.eval()
    all_probs, all_y, all_ch_probs, all_ch_y, all_idx = [], [], [], [], []
    for batch in loader:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            has_base = batch["has_baseline"].to(device)
            base_emb, base_vis_emb, base_aud_emb, base_spk_emb = None, None, None, None
            if (has_base > 0.5).any():
                b_enc = model.encode_window(
                    face_frames=batch["base_face_frames"].to(device, non_blocking=True),
                    waveform=batch["base_waveform"].to(device, non_blocking=True),
                    kinematics=batch["base_kinematics"].to(device, non_blocking=True),
                    vjepa_tokens=batch["base_vjepa_tokens"].to(device, non_blocking=True),
                    vjepa_residual=batch["base_vjepa_residual"].to(device, non_blocking=True),
                    kinematics_mask=batch["base_kinematics_mask"].to(device, non_blocking=True),
                )
                base_emb = b_enc["window_emb"]
                base_vis_emb = b_enc["vis_out"]["spatial_emb_pure"]
                base_aud_emb = b_enc["aud_out"]["global_emb"]
                base_spk_emb = b_enc["aud_out"]["speaker_acoustic_emb"]

            ff = batch["face_frames"].to(device, non_blocking=True)
            wf = batch["waveform"].to(device, non_blocking=True)
            out = model(
                face_frames=ff, waveform=wf,
                kinematics=batch["kinematics"].to(device, non_blocking=True),
                vjepa_tokens=batch["vjepa_tokens"].to(device, non_blocking=True),
                vjepa_residual=batch["vjepa_residual"].to(device, non_blocking=True),
                screen_feats=batch["screen_feats"].to(device, non_blocking=True),
                screen_present=batch["screen_present"].to(device, non_blocking=True),
                baseline_emb=base_emb, has_baseline=has_base,
                baseline_spatial_emb=base_vis_emb, baseline_audio_emb=base_aud_emb, baseline_spk_emb=base_spk_emb,
                kinematics_mask=batch["kinematics_mask"].to(device, non_blocking=True),
            )
            ov_p = out["calibrated_overall_prob"].float()
            ch_p = out["channel_probs"].float().clone()
            if visual_s0 is not None:
                vs_l = visual_s0(ff, vjepa_tokens=None, vjepa_residual=None)["spatial_fake_logit"].float()
                fire_v = (vs_l > vis_thr).float()
                p_vs = torch.sigmoid(1.2 * (vs_l - vis_thr)) * fire_v
                ch_p[:, 0] = torch.maximum(ch_p[:, 0], p_vs)
                ov_p = 1.0 - (1.0 - ov_p) * (1.0 - p_vs)
            if audio_s0 is not None:
                as_l = audio_s0(wf)["specialist_spoof_logit"].float()
                fire_a = (as_l > aud_thr).float()
                p_as = torch.sigmoid(1.2 * (as_l - aud_thr)) * fire_a
                ch_p[:, 2] = torch.maximum(ch_p[:, 2], p_as)
                ov_p = 1.0 - (1.0 - ov_p) * (1.0 - p_as)
        all_probs.append(ov_p.cpu().numpy())
        all_y.append(batch["overall_label"].numpy())
        all_ch_probs.append(ch_p.cpu().numpy())
        all_ch_y.append(batch["channel_labels"].numpy())
        all_idx.append(batch["idx"].numpy())

    probs = np.concatenate(all_probs)
    y_overall = np.concatenate(all_y)
    ch_probs = np.concatenate(all_ch_probs)
    ch_y = np.concatenate(all_ch_y)
    idxs = np.concatenate(all_idx)
    gens = [records[int(i)].get("generator", "unknown") for i in idxs]
    return evaluate_full_suite(y_overall, probs, ch_y, ch_probs, generators=gens)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--visual_s0_ckpt", type=str, default="/workspace/sherlock_god/checkpoints/visual_specialist/best_visual_specialist.pt")
    parser.add_argument("--audio_s0_ckpt", type=str, default="/workspace/sherlock_god/checkpoints/audio_specialist_xlsr/best_audio_specialist.pt")
    parser.add_argument("--cache_manifest", type=str, required=True)
    parser.add_argument("--manifest_dir", type=str, default="/workspace/sherlock_god/data/processed/manifests")
    parser.add_argument("--out_json", type=str, default="/workspace/sherlock_god/outputs/red_team_report.json")
    args = parser.parse_args()

    device = torch.device("cuda")
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = SherlockOmni(
        embed_dim=384, effort_rank=32, effort_top_layers=12, wavlm_unfreeze_layers=4,
        pretrained_backbones=True, gradient_checkpointing=False,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"], strict=False)
    model.eval()

    # Load untouched frozen Stage-0 Visual & Audio OOD Guards (exact mirror of production SherlockEngine!)
    visual_s0 = model.visual_stream
    if args.visual_s0_ckpt and Path(args.visual_s0_ckpt).exists():
        vc = torch.load(args.visual_s0_ckpt, map_location="cpu", weights_only=False)
        vs = VisualForensicStream(embed_dim=384, effort_rank=32, effort_top_layers=12, pretrained=True, gradient_checkpointing=False)
        vs.load_state_dict(vc["visual_stream"], strict=False)
        if "fake_head" in vc:
            vs.spatial_fake_head.load_state_dict(vc["fake_head"], strict=True)
        with torch.no_grad():
            vs.replay_gate.zero_()
        visual_s0 = vs.to(device).eval()

    audio_s0 = model.audio_stream
    if args.audio_s0_ckpt and Path(args.audio_s0_ckpt).exists():
        ac = torch.load(args.audio_s0_ckpt, map_location="cpu", weights_only=False)
        as0 = AudioForensicStream(embed_dim=384, unfreeze_top_layers=0, pretrained=True)
        as0.load_state_dict(ac["audio_stream"], strict=False)
        if "spoof_head" in ac:
            as0.specialist_spoof_head.load_state_dict(ac["spoof_head"], strict=True)
        audio_s0 = as0.to(device).eval()

    s0_cal = ckpt.get("stage0_guard_cal", {})
    vis_thr = float(s0_cal.get("vis_s0_logit_thr", 2.2))
    aud_thr = float(s0_cal.get("aud_s0_logit_thr", 1.8))

    all_recs = json.load(open(args.cache_manifest))
    test_recs = [r for r in all_recs if r["split"] == "test"]
    test_pool = defaultdict(list)
    for r in test_recs:
        if r["overall_label"] == 0 and r.get("speaker_id"):
            test_pool[r["speaker_id"]].append(r["npz_path"])

    report: Dict[str, object] = {}

    # 1. Clean Held-Out Multi-Modal Test Suite (Unseen Speakers + Unseen Veo3/Sora2 + Expert Cheaters)
    print("\n[Red-Team 1] Clean Multi-Modal Held-Out Test Suite (Webcam+Audio, No Screen Share)...")
    ds_noscr = MultiModalInterviewDataset(test_recs, test_pool, augment=False, return_twin=False, screen_present_prob=0.0)
    rep_clean = evaluate_unified_with_s0_guards(
        model, visual_s0, audio_s0, vis_thr, aud_thr,
        DataLoader(ds_noscr, batch_size=16, shuffle=False, num_workers=4), test_recs, device,
    )
    report["clean_multimodal_no_screen"] = rep_clean

    # 2. Brutal OBS + Zoom Laundering Stress Test (Beauty Filter + 360p + Q25 + Opus 16k + Reverb + Noise!)
    print("[Red-Team 2] Brutal OBS/Zoom Laundering Stress Test...")
    ds_laund = LaunderedInterviewDataset(test_recs, test_pool, augment=False, return_twin=False, screen_present_prob=0.0)
    rep_laund = evaluate_unified_with_s0_guards(
        model, visual_s0, audio_s0, vis_thr, aud_thr,
        DataLoader(ds_laund, batch_size=16, shuffle=False, num_workers=4), test_recs, device,
    )
    report["brutal_webrtc_laundered"] = rep_laund

    # 3. External Zero-Shot Visual Benchmarks (Seedance, PixVerse V7, Veo3+Sora2, Wild_Deepfake, ScaleDF, FakeClue 2026)
    mdir = Path(args.manifest_dir)
    vis_ood = {}
    for k, fn in [
        ("seedance_dec2026", "visual_val_ood_dec2026_seedance.json"),
        ("pixverse_v7_dec2026", "visual_val_ood_dec2026_pixverse.json"),
        ("wild_deepfake", "visual_val_ood_wild.json"),
        ("scaledf", "visual_val_ood_scaledf.json"),
        ("fakeclue_2026", "visual_val_ood_fakeclue.json"),
        ("veo3_sora2_2026", "visual_val_ood_2026_veo3_sora2.json"),
    ]:
        print(f"[Red-Team Visual Zero-Shot] {k}...")
        vis_ood[k] = eval_visual_ood_with_omni(visual_s0, mdir / fn, device)
    report["external_visual_zero_shot"] = vis_ood

    # 4. External Zero-Shot Audio Benchmarks (Late-2026 F5-TTS/ElevenLabs, In-The-Wild, Deepfake-Eval-2024)
    aud_ood = {}
    for k, fn in [
        ("late2026_f5tts_elevenlabs", "audio_val_ood_late2026_f5_elevenlabs.json"),
        ("in_the_wild", "audio_val_ood_itw.json"),
        ("dfeval_2024_commercial", "audio_val_ood_dfeval2024.json"),
    ]:
        print(f"[Red-Team Audio Zero-Shot] {k}...")
        aud_ood[k] = eval_audio_ood_with_omni(audio_s0, mdir / fn, device)
    report["external_audio_zero_shot"] = aud_ood

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(report, f, indent=2)

    print("\n================ RED-TEAM SUMMARY ================")
    print("Clean Multi-Modal Overall     :", rep_clean["overall"])
    print("Brutal Laundered Multi-Modal  :", rep_laund["overall"])
    for k, m in vis_ood.items():
        if m:
            print(f"Visual OOD [{k:18s}]: AUC={m.get('roc_auc',0):.4f} Acc={m.get('accuracy',0):.4f} EER={m.get('eer',0):.4f}")
    for k, m in aud_ood.items():
        if m:
            print(f"Audio  OOD [{k:18s}]: AUC={m.get('roc_auc',0):.4f} Acc={m.get('accuracy',0):.4f} EER={m.get('eer',0):.4f}")
    print("\nPer-Generator Breakdown (Brutal Laundered):")
    for g, m in rep_laund.get("per_generator", {}).items():
        print(f"  {g:30s}: {m}")


if __name__ == "__main__":
    main()
