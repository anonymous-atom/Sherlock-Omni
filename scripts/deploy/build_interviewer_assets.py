"""Generate ultra-realistic 2026 Qwen3-TTS interviewer audio + clean HD human interviewer video loops."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
from qwen_tts import Qwen3TTSModel

OUT_AUDIO = Path("/workspace/sherlock_god/assets/interviewer_audio")
OUT_VIDEO = Path("/workspace/sherlock_god/assets/interviewer_video")
OUT_AUDIO.mkdir(parents=True, exist_ok=True)
OUT_VIDEO.mkdir(parents=True, exist_ok=True)

SARAH_INSTRUCT = (
    "Speak naturally and conversationally like a warm, sharp American engineering manager "
    "interviewing a candidate live on a video call, with natural pacing, subtle pauses, and authentic human warmth."
)
MARCUS_INSTRUCT = (
    "Speak calmly, naturally, and conversationally like an experienced American principal engineer "
    "talking to a peer on a Zoom interview, with relaxed, unhurried cadence and natural intonation."
)

SCRIPTS = {
    "swe": [
        ("t0", "sarah", "Hey, great to meet you! Thanks for hopping on today. I'm Sarah, I lead one of the core infrastructure teams here. Before we jump into the systems question, could you give me a quick overview of your background and walk me through a challenging project you've shipped recently?"),
        ("t1", "marcus", "Awesome, appreciate the context. So let's dive into a real architecture problem we actually think about a lot. Say you're designing a globally distributed API rate limiter handling around ten million requests per second, and we need p99 overhead under five milliseconds. How would you approach the architecture from the ground up?"),
        ("t2", "sarah", "Got it, that's a solid starting point. Let me push on one failure mode there — suppose a cross-region network partition hits right in the middle of a massive traffic spike. Would you fail open or fail closed, and how would you keep over-admission from overwhelming the downstream databases?"),
    ],
    "finance": [
        ("t0", "sarah", "Hi, thanks so much for making time today. I'm Sarah, VP on the M and A team. Before we get into the technicals, could you walk me through your background briefly and what specifically drew you to this group?"),
        ("t1", "marcus", "Great, thanks for sharing that. Let's jump into a quick three-statement technical. Walk me through how a ten million dollar increase in depreciation flows through the income statement, cash flow statement, and balance sheet — and tell me what it does to enterprise value."),
        ("t2", "sarah", "Makes sense. Now take that same business and suppose it switches from LIFO to FIFO during an inflationary environment. What happens to reported EBITDA versus actual free cash flow?"),
    ],
    "consulting": [
        ("t0", "sarah", "Hey, really glad to meet you! Before we open up the case, tell me a little bit about yourself and a tough analytical problem you really enjoyed cracking."),
        ("t1", "marcus", "Love that example. Alright, let's look at a live client situation. Our client is a major national airline whose profitability dropped eighteen percent year over year, even though they hit a record eighty-nine percent load factor. How would you structure your diagnosis?"),
        ("t2", "sarah", "Good breakdown. The client's data just came back showing corporate bookings fell twenty-two percent on core trunk routes while fuel costs stayed flat. What three levers would you prioritize over the next ninety days?"),
    ],
    "medical": [
        ("t0", "sarah", "Welcome, thanks for joining us today. Could you briefly introduce yourself and share a bit about your clinical training focus so far?"),
        ("t1", "marcus", "Thanks for that. Let's walk through an acute presentation. A fifty-eight year old man comes into the ED with sudden, tearing substernal chest pain radiating to his back, and a twenty-eight millimeter mercury blood pressure differential between arms. Walk me through your immediate workup and stabilization."),
        ("t2", "sarah", "Clear plan. Quick follow-up on pharmacology there — why is it critical that beta blockade precedes a vasodilator like nicardipine in this patient?"),
    ],
    "behavioral": [
        ("t0", "sarah", "Hi, thanks for hopping on today! Could you start by introducing yourself and giving me a quick sense of the scope you own in your current role?"),
        ("t1", "marcus", "Thanks for walking through that. Tell me about a time you strongly disagreed with an executive decision when you had incomplete data and a hard deadline staring you down. How did you handle it?"),
        ("t2", "sarah", "Appreciate the candor. Looking back on that situation, what would you have done differently if your validation signal had come back completely inconclusive?"),
    ],
}


def generate_all_audio() -> None:
    print("Loading Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice on GPU...")
    model = Qwen3TTSModel.from_pretrained(
        "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
        device_map="cuda:0",
        dtype=torch.bfloat16,
    )
    for role, turns in SCRIPTS.items():
        # In 1-on-1 mode Sarah asks turn 1 too, so synthesize sarah variant for t1 as well!
        expanded = list(turns)
        for tid, who, text in turns:
            if tid == "t1" and who == "marcus":
                expanded.append((tid, "sarah", text))
        for tid, who, text in expanded:
            out_mp3 = OUT_AUDIO / f"{role}_{tid}_{who}.mp3"
            if out_mp3.exists() and out_mp3.stat().st_size > 10000:
                print(f"  [skip] {out_mp3.name}")
                continue
            speaker = "serena" if who == "sarah" else "ryan"
            instruct = SARAH_INSTRUCT if who == "sarah" else MARCUS_INSTRUCT
            wavs, sr = model.generate_custom_voice(
                text=text,
                language="English",
                speaker=speaker,
                instruct=instruct,
            )
            wav = np.asarray(wavs[0], dtype=np.float32)
            # Gentle peak normalization (-1.5 dBFS) + 120ms natural lead-in
            peak = float(np.max(np.abs(wav)) + 1e-6)
            wav = np.clip(wav / peak * 0.84, -1.0, 1.0)
            wav = np.concatenate([np.zeros(int(sr * 0.12), dtype=np.float32), wav])
            tmp_wav = OUT_AUDIO / f"{role}_{tid}_{who}.wav"
            sf.write(str(tmp_wav), wav, sr)
            subprocess.run(
                ["ffmpeg", "-y", "-v", "error", "-i", str(tmp_wav), "-c:a", "libmp3lame", "-b:a", "192k", str(out_mp3)],
                check=True,
            )
            tmp_wav.unlink(missing_ok=True)
            print(f"  [ok] {out_mp3.name} ({len(wav)/sr:.1f}s)")
    print("ALL_INTERVIEWER_AUDIO_DONE")


if __name__ == "__main__":
    generate_all_audio()
