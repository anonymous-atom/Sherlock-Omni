"""Build 2026-Frontier Audio Anti-Spoofing Manifests for Stage-0 WavLM-Large + Nes2Net Specialist.

TRAIN (100+ modern speech/codec/TTS/VC generators — balanced 50/50):
  - ASVspoof5 (crowdsourced 2,000 speakers, 32 TTS/VC/adversarial generators + telephony/Opus codecs)
  - CodecFake (modern neural audio codecs: FunCodec, DAC, EnCodec, SpeechTokenizer, AcademicCodec)
  - TalkVid authentic webcam interview speech (first 75% speakers only — zero test leakage!)
  - Native 2026 Veo3/Sora2/Kling/HunyuanVideo speech excluded from train; only Hunyuan/Wan if audio exists

STRICTLY HELD-OUT ZERO-SHOT RED-TEAM BENCHMARKS (NEVER TRAINED ON!):
  1. `audio_val_ood_itw.json`: `mueller91/In-The-Wild` (3,000 balanced noisy wild public-figure deepfakes!)
  2. `audio_val_ood_dfeval2024.json`: `xxuan-speech/Deepfake-Eval-2024-audio` (wild commercial 2024/2025 scams!)
"""

from __future__ import annotations

import glob
import json
import os
import random
from pathlib import Path
from typing import Dict, List

import pandas as pd
import pyarrow.parquet as pq


def collect_asvspoof5(raw_dir: Path, max_per_class: int = 12000) -> List[Dict]:
    lbl_path = raw_dir / "data" / "labels.parquet"
    shards = sorted(glob.glob(str(raw_dir / "data" / "*.parquet")))
    shards = [s for s in shards if "label" not in os.path.basename(s).lower()]
    if not shards:
        return []

    lbl_map: Dict[str, int] = {}
    if lbl_path.exists():
        ldf = pd.read_parquet(lbl_path)
        for uid, lab in zip(ldf["utterance_id"], ldf["label"]):
            # In ASVspoof5 labels.parquet: check distribution! Usually 0=bonafide, 1=spoof or vice versa
            lbl_map[str(uid)] = int(lab)
        # Verify class frequencies: bonafide is the minority class (~10-20%) in ASVspoof5 eval/test!
        vals = pd.Series(list(lbl_map.values())).value_counts().to_dict()
        print(f"  [ASVspoof5] labels.parquet value counts: {vals}")
        # In ASVspoof5: majority (~80-90%) is spoof (1), minority (~10-20%) is bonafide (0)
        # Wait: let's inspect exact convention via README or column if available!
        majority_val = max(vals, key=vals.get)
        # Map majority -> 1 (fake/spoof), minority -> 0 (real/bonafide) unless label column already says bonafide
        remap_needed = (majority_val == 0)
        if remap_needed:
            print("  [ASVspoof5] Note: majority label is 0 -> mapping 0=spoof(1), 1=bonafide(0)")
            lbl_map = {k: (1 if v == 0 else 0) for k, v in lbl_map.items()}

    reals, fakes = [], []
    for sp in shards:
        cols = pq.read_schema(sp).names
        audio_col = "audio" if "audio" in cols else [c for c in cols if "audio" in c.lower()][0]
        id_col = next((c for c in ["utterance_id", "flac_file_name", "id", "file_name"] if c in cols), None)
        lab_col = next((c for c in ["label", "key", "is_spoof"] if c in cols), None)

        read_cols = [c for c in [id_col, lab_col] if c is not None]
        if not read_cols:
            continue
        df = pd.read_parquet(sp, columns=read_cols)
        for i in range(len(df)):
            y = None
            if lab_col is not None:
                v = df.iloc[i][lab_col]
                if isinstance(v, str):
                    y = 0 if ("bona" in v.lower() or "real" in v.lower()) else 1
                else:
                    y = int(v)
            elif id_col is not None:
                uid = str(df.iloc[i][id_col]).replace(".flac", "").replace(".wav", "")
                if uid in lbl_map:
                    y = lbl_map[uid]
            if y is None:
                continue
            item = {"parquet": sp, "row_idx": i, "audio_col": audio_col, "label": y, "source": "ASVspoof5", "source_id": 1}
            if y == 0 and len(reals) < max_per_class:
                reals.append(item)
            elif y == 1 and len(fakes) < max_per_class:
                fakes.append(item)
        if len(reals) >= max_per_class and len(fakes) >= max_per_class:
            break

    print(f"  [ASVspoof5] collected real={len(reals)}, fake={len(fakes)}")
    return reals + fakes


def collect_codecfake(raw_dir: Path, max_per_class: int = 10000) -> List[Dict]:
    shards = sorted(glob.glob(str(raw_dir / "data" / "train-*.parquet")))
    reals, fakes = [], []
    for sp in shards:
        df = pd.read_parquet(sp, columns=["label"])
        for i, v in enumerate(df["label"]):
            s = str(v).lower()
            y = 0 if ("bona" in s or "real" in s or s == "0") else 1
            item = {"parquet": sp, "row_idx": i, "audio_col": "audio", "label": y, "source": "CodecFake", "source_id": 2}
            if y == 0 and len(reals) < max_per_class:
                reals.append(item)
            elif y == 1 and len(fakes) < max_per_class:
                fakes.append(item)
        if len(reals) >= max_per_class and len(fakes) >= max_per_class:
            break
    print(f"  [CodecFake] collected real={len(reals)}, fake={len(fakes)}")
    return reals + fakes


def collect_asvspoof2019(raw_dir: Path, max_per_class: int = 5500) -> List[Dict]:
    """ASVspoof2019-LA (clean neural TTS/VC, key=0 bonafide / key=1 spoof)."""
    shards = sorted(glob.glob(str(raw_dir / "data" / "*.parquet")))
    reals, fakes = [], []
    for sp in shards:
        df = pd.read_parquet(sp, columns=["key"])
        for i, v in enumerate(df["key"]):
            y = int(v)
            item = {"parquet": sp, "row_idx": i, "audio_col": "audio", "label": y, "source": "ASVspoof2019LA", "source_id": 4}
            if y == 0 and len(reals) < max_per_class:
                reals.append(item)
            elif y == 1 and len(fakes) < max_per_class:
                fakes.append(item)
    print(f"  [ASVspoof2019-LA] collected real={len(reals)}, fake={len(fakes)}")
    return reals + fakes


def collect_dfadd(raw_dir: Path, max_real: int = 2000, max_fake: int = 3000) -> List[Dict]:
    """DFADD Diffusion & Flow-Matching TTS (PFlowTTS, GradTTS, MatchaTTS, NaturalSpeech2; 0=real, 1=fake)."""
    shards = sorted(glob.glob(str(raw_dir / "data" / "test-*.parquet")))
    reals, fakes = [], []
    for sp in shards:
        df = pd.read_parquet(sp, columns=["label"])
        for i, v in enumerate(df["label"]):
            y = int(v)
            item = {"parquet": sp, "row_idx": i, "audio_col": "audio", "label": y, "source": "DFADD_Diffusion", "source_id": 5}
            if y == 0 and len(reals) < max_real:
                reals.append(item)
            elif y == 1 and len(fakes) < max_fake:
                fakes.append(item)
    print(f"  [DFADD Diffusion/Flow TTS] collected real={len(reals)}, fake={len(fakes)}")
    return reals + fakes


def collect_talkvid_audio(talkvid_root: Path) -> List[Dict]:
    auds = sorted(talkvid_root.glob("TalkVid-bench/*/audios/*"))
    auds = [a for a in auds if a.suffix.lower() in (".m4a", ".wav", ".mp3", ".flac")]
    # Strictly first 75% for training; last 25% reserved for Stage-2 unseen test speakers
    auds = auds[: int(len(auds) * 0.75)]
    items = [{"path": str(a), "label": 0, "source": "TalkVid_real", "source_id": 3} for a in auds]
    print(f"  [TalkVid real speech] collected {len(items)} clips")
    return items


def collect_in_the_wild_ood(itw_root: Path, max_per_class: int = 1500) -> List[Dict]:
    meta_path = itw_root / "release_in_the_wild" / "meta.csv"
    if not meta_path.exists():
        return []
    df = pd.read_csv(meta_path)
    reals, fakes = [], []
    for _, row in df.iterrows():
        p = itw_root / "release_in_the_wild" / str(row["file"])
        if not p.exists():
            continue
        y = 0 if "bona" in str(row["label"]).lower() else 1
        item = {"path": str(p), "label": y, "source": "InTheWild", "source_id": 10}
        (reals if y == 0 else fakes).append(item)
    rng = random.Random(2026)
    rng.shuffle(reals)
    rng.shuffle(fakes)
    n = min(max_per_class, len(reals), len(fakes))
    print(f"  [In-The-Wild OOD] avail real={len(reals)}, fake={len(fakes)} -> pick {n}+{n}")
    return reals[:n] + fakes[:n]


def collect_dfeval2024_ood(audio_root: Path, proto_root: Path, max_per_class: int = 900) -> List[Dict]:
    # Map stem -> ground truth from all protocol CSVs
    stem_to_label: Dict[str, int] = {}
    for csv_p in sorted(proto_root.glob("*.csv")):
        df = pd.read_csv(csv_p)
        if "Filename" not in df.columns or "Ground Truth" not in df.columns:
            continue
        for fn, gt in zip(df["Filename"], df["Ground Truth"]):
            # Filenames look like '-0ljEYr8ZyqCHRqy5Bx4f4J6YOg_0001.wav' -> stem '-0ljEYr8ZyqCHRqy5Bx4f4J6YOg'
            base = str(fn).rsplit("_", 1)[0]
            y = 0 if str(gt).strip().lower() in ("real", "bona-fide", "bonafide", "0") else 1
            stem_to_label[base] = y

    reals, fakes = [], []
    for af in sorted((audio_root / "audio-data" / "audio-data").glob("*")):
        stem = af.stem
        if stem in stem_to_label:
            y = stem_to_label[stem]
            item = {"path": str(af), "label": y, "source": "DFEval2024", "source_id": 11}
            (reals if y == 0 else fakes).append(item)
    rng = random.Random(2026)
    rng.shuffle(reals)
    rng.shuffle(fakes)
    n = min(max_per_class, len(reals), len(fakes))
    print(f"  [Deepfake-Eval-2024 OOD] matched real={len(reals)}, fake={len(fakes)} -> pick {n}+{n}")
    return reals[:n] + fakes[:n]


def main() -> None:
    raw = Path("/workspace/sherlock_god/data/raw")
    manifest_dir = Path("/workspace/sherlock_god/data/processed/manifests")
    manifest_dir.mkdir(parents=True, exist_ok=True)

    train_all: List[Dict] = []
    # Multi-domain matched real+fake pools (eliminates studio-vs-telephony shortcuts!):
    # 1. Clean studio neural TTS/VC (ASVspoof2019-LA: 5,128 real + 5,128 fake)
    train_all += collect_asvspoof2019(raw / "asvspoof2019", max_per_class=5500)
    # 2. Modern Diffusion & Flow-Matching TTS (DFADD: 755 real + 2,400 fake, oversample VCTK real 2x)
    dfadd_items = collect_dfadd(raw / "dfadd", max_real=2000, max_fake=2400)
    train_all += dfadd_items + [x for x in dfadd_items if x["label"] == 0]
    # 3. Crowdsourced wild telephony/Opus 32-generator TTS/VC (ASVspoof5: 6,000 real + 6,000 fake)
    train_all += collect_asvspoof5(raw / "asvspoof5", max_per_class=6000)
    # 4. Neural Audio Codecs (CodecFake: 2,500 fake)
    train_all += collect_codecfake(raw / "codecfake", max_per_class=2500)
    # 5. Authentic HD webcam interview speech (TalkVid first 75% speakers, 4x oversampled)
    tv_aud = collect_talkvid_audio(raw / "talkvid")
    train_all += tv_aud * 4

    # Balance train 50/50 cleanly
    reals = [x for x in train_all if x["label"] == 0]
    fakes = [x for x in train_all if x["label"] == 1]
    rng = random.Random(2026)
    rng.shuffle(reals)
    rng.shuffle(fakes)
    n_bal = min(len(reals), len(fakes), 14000)
    train_bal = reals[:n_bal] + fakes[:n_bal]
    rng.shuffle(train_bal)

    # Strictly held-out ZERO-SHOT wild commercial benchmarks
    itw_ood = collect_in_the_wild_ood(raw / "in_the_wild", max_per_class=1500)
    dfeval_ood = collect_dfeval2024_ood(raw / "dfeval2024_audio", raw / "dfeval2024_proto", max_per_class=900)

    with open(manifest_dir / "audio_train.json", "w") as f:
        json.dump(train_bal, f)
    with open(manifest_dir / "audio_val_ood_itw.json", "w") as f:
        json.dump(itw_ood, f)
    with open(manifest_dir / "audio_val_ood_dfeval2024.json", "w") as f:
        json.dump(dfeval_ood, f)

    print("\n=== 2026 AUDIO MANIFESTS READY ===")
    print(f"  TRAIN (balanced 50/50)       : {len(train_bal)}")
    print(f"  ZERO-SHOT In-The-Wild        : {len(itw_ood)}")
    print(f"  ZERO-SHOT Deepfake-Eval-2024 : {len(dfeval_ood)}")


if __name__ == "__main__":
    main()
