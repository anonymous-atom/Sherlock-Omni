"""Sherlock-Omni REST API & Forensic Workbench (Video, Audio & Image Deepfake Detection)."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
import uvicorn

from sherlock.engine.inference import SherlockEngine
from sherlock.paths import CHECKPOINTS_DIR, OUTPUTS_DIR

CKPT_PATH = os.environ.get(
    "SHERLOCK_CKPT",
    str(CHECKPOINTS_DIR / "sherlock_omni_v2_realworld" / "best_sherlock_omni.pt"),
)
HISTORY_DIR = Path(os.environ.get("SHERLOCK_HISTORY_DIR", str(OUTPUTS_DIR / "deepfake_history")))

app = FastAPI(title="Sherlock-Omni Forensic Engine", version="2.5.0")
_engine: Optional[SherlockEngine] = None


def get_engine() -> SherlockEngine:
    global _engine
    if _engine is None:
        if not Path(CKPT_PATH).exists():
            raise RuntimeError(f"Checkpoint not found at {CKPT_PATH}")
        _engine = SherlockEngine(checkpoint_path=CKPT_PATH, use_vjepa2=True)
    return _engine


WORKBENCH_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Sherlock-Omni — Video & Audio Forensic Engine</title>
<style>
  :root {
    --bg: #0b0f17; --card: #131a26; --border: #243045; --text: #e6edf7;
    --muted: #8ea0bc; --accent: #38bdf8; --low: #22c55e; --mod: #f59e0b; --high: #ef4444;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: Inter, system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--text); }
  header { padding: 18px 28px; border-bottom: 1px solid var(--border); display: flex; justify-content: space-between; align-items: center; }
  header h1 { margin: 0; font-size: 18px; letter-spacing: 0.3px; }
  .pill { font-size: 12px; padding: 4px 10px; border-radius: 999px; background: #182234; color: var(--accent); border: 1px solid var(--border); }
  main { max-width: 1120px; margin: 24px auto; padding: 0 20px; display: grid; grid-template-columns: 340px 1fr; gap: 20px; }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 18px; }
  h2 { margin: 0 0 12px 0; font-size: 15px; color: var(--text); }
  .drop { border: 1.5px dashed #354764; border-radius: 10px; padding: 18px; text-align: center; cursor: pointer; background: #0f1520; }
  .drop:hover { border-color: var(--accent); }
  select, button { width: 100%; margin-top: 10px; padding: 10px 12px; border-radius: 8px; border: 1px solid var(--border); background: #0f1520; color: var(--text); font-size: 13px; }
  button.primary { background: linear-gradient(135deg, #0284c7, #2563eb); border: none; font-weight: 600; cursor: pointer; }
  button.primary:disabled { opacity: 0.5; cursor: wait; }
  .meter { margin: 12px 0; }
  .meter-top { display: flex; justify-content: space-between; font-size: 13px; margin-bottom: 5px; }
  .bar { height: 8px; background: #1e293b; border-radius: 999px; overflow: hidden; }
  .bar > div { height: 100%; transition: width 0.3s ease; }
  .tier { display: inline-block; padding: 4px 10px; border-radius: 6px; font-weight: 700; font-size: 12px; }
  .LOW { background: rgba(34,197,94,.16); color: var(--low); }
  .MODERATE { background: rgba(245,158,11,.16); color: var(--mod); }
  .HIGH, .CRITICAL { background: rgba(239,68,68,.18); color: var(--high); }
  .seg { padding: 10px 12px; background: #0f1520; border: 1px solid var(--border); border-radius: 8px; margin-top: 8px; font-size: 13px; }
  .muted { color: var(--muted); font-size: 12px; }
  video, audio { width: 100%; border-radius: 8px; margin-top: 10px; background: #000; }
  .hist-item { padding: 8px 10px; border-radius: 8px; border: 1px solid var(--border); margin-top: 8px; cursor: pointer; font-size: 12px; display: flex; justify-content: space-between; align-items: center; }
  .hist-item:hover { border-color: var(--accent); }
  @media (max-width: 860px) { main { grid-template-columns: 1fr; } }
</style>
</head>
<body>
<header>
  <h1>Sherlock-Omni Forensic Workbench</h1>
  <span class="pill" id="statusPill">Video • Audio • Image Forensic Engine</span>
</header>
<main>
  <section>
    <div class="card">
      <h2>Analyze Media</h2>
      <label class="drop" for="fileInput">
        <div id="fileLabel">Click to select Video, Audio, or Image</div>
        <div class="muted" style="margin-top:6px;">MP4, WebM, MOV, WAV, MP3, FLAC, JPG, PNG</div>
      </label>
      <input id="fileInput" type="file" style="display:none" accept="video/*,audio/*,image/*">
      <select id="modeSelect">
        <option value="auto">Auto-detect (Video / Audio / Image)</option>
        <option value="video">Video + Audio Deepfake Analysis</option>
        <option value="audio">Audio-Only Deepfake Analysis</option>
        <option value="image">Image Deepfake Analysis</option>
      </select>
      <button class="primary" id="runBtn">Run Forensic Analysis</button>
      <div class="muted" id="runMeta" style="margin-top:10px;"></div>
    </div>
    <div class="card" style="margin-top:16px;">
      <h2>Recent Runs</h2>
      <div id="historyList" class="muted">No runs yet.</div>
    </div>
  </section>

  <section class="card" id="resultCard">
    <div style="display:flex;justify-content:space-between;align-items:center;">
      <h2 style="margin:0;">Forensic Verdict</h2>
      <span id="tierBadge" class="tier LOW">READY</span>
    </div>
    <p id="summaryText" class="muted" style="margin:10px 0 14px 0;">Upload a video, audio clip, or portrait image to inspect Face Swap, Lip-Sync/Avatar, Voice Clone/TTS, and A/V Desync signals.</p>
    <div id="mediaBox"></div>
    <div id="meters"></div>
    <div id="segmentsBox" style="margin-top:16px;"></div>
  </section>
</main>
<script>
const CHANNELS = [
  ["face_swap", "Face Swap / Identity"],
  ["face_reenact_lipsync", "Lip-Sync / Avatar / Replay"],
  ["voice_clone_vc", "Voice Clone / TTS / VC"],
  ["av_proxy_desync", "Proxy Speaker / AV Desync"]
];
const fileInput = document.getElementById("fileInput");
const runBtn = document.getElementById("runBtn");
let selectedFile = null;

fileInput.addEventListener("change", () => {
  selectedFile = fileInput.files[0] || null;
  document.getElementById("fileLabel").textContent = selectedFile ? selectedFile.name : "Click to select Video, Audio, or Image";
});

function colorFor(p) { return p >= 0.60 ? "#ef4444" : (p >= 0.42 ? "#f59e0b" : "#22c55e"); }

function renderReport(rep) {
  const badge = document.getElementById("tierBadge");
  badge.className = "tier " + (rep.risk_tier || "LOW");
  badge.textContent = `${rep.risk_tier || "LOW"} (${Math.round((rep.overall_risk_score || 0) * 100)}%)`;
  document.getElementById("summaryText").textContent = rep.forensic_summary || "";

  const mediaBox = document.getElementById("mediaBox");
  mediaBox.innerHTML = "";
  if (rep.playback_url) {
    if (rep.media_type === "audio") {
      mediaBox.innerHTML = `<audio controls src="${rep.playback_url}"></audio>`;
    } else if (rep.media_type === "image") {
      mediaBox.innerHTML = `<img src="${rep.playback_url}" style="max-height:280px;border-radius:8px;margin-top:8px;">`;
    } else {
      mediaBox.innerHTML = `<video controls src="${rep.playback_url}" style="max-height:320px;"></video>`;
    }
  }

  const peaks = rep.channel_peak_probs || {};
  document.getElementById("meters").innerHTML = CHANNELS.map(([k, lbl]) => {
    const p = peaks[k] || 0;
    const pct = Math.round(p * 100);
    return `<div class="meter">
      <div class="meter-top"><span>${lbl}</span><strong>${pct}%</strong></div>
      <div class="bar"><div style="width:${pct}%;background:${colorFor(p)};"></div></div>
    </div>`;
  }).join("");

  const segs = rep.suspicious_segments || [];
  document.getElementById("segmentsBox").innerHTML = segs.length
    ? `<h2>Flagged Segments (${segs.length})</h2>` + segs.map(s =>
        `<div class="seg"><strong>${s.start_sec}s – ${s.end_sec}s</strong> • ${s.primary_threat} (${Math.round(s.peak_prob*100)}%)<div class="muted" style="margin-top:4px;">${(s.flags||[]).join(" | ")}</div></div>`
      ).join("")
    : `<div class="muted">No segments exceeded alert threshold (60%).</div>`;
}

async function loadHistory() {
  const res = await fetch("/api/history");
  if (!res.ok) return;
  const items = await res.json();
  const el = document.getElementById("historyList");
  if (!items.length) { el.textContent = "No runs yet."; return; }
  el.innerHTML = items.map(it =>
    `<div class="hist-item" onclick="openRun('${it.run_id}')">
      <span>${it.source_name || it.run_id}</span>
      <span class="tier ${it.risk_tier}">${it.risk_tier} ${Math.round((it.overall_risk_score||0)*100)}%</span>
    </div>`
  ).join("");
}

window.openRun = async (id) => {
  const r = await fetch(`/api/history/${id}`);
  if (r.ok) renderReport(await r.json());
};

runBtn.addEventListener("click", async () => {
  if (!selectedFile) { alert("Please select a file first."); return; }
  let mode = document.getElementById("modeSelect").value;
  if (mode === "auto") {
    const t = selectedFile.type || "";
    const n = selectedFile.name.toLowerCase();
    if (t.startsWith("audio/") || /\.(wav|mp3|flac|m4a|ogg|opus|aac)$/.test(n)) mode = "audio";
    else if (t.startsWith("image/") || /\.(jpg|jpeg|png|webp|bmp)$/.test(n)) mode = "image";
    else mode = "video";
  }
  const ep = mode === "audio" ? "/api/analyze-audio" : (mode === "image" ? "/api/analyze-image" : "/api/analyze");
  const field = mode === "audio" ? "audio" : (mode === "image" ? "image" : "video");
  const fd = new FormData();
  fd.append(field, selectedFile);

  runBtn.disabled = true;
  document.getElementById("runMeta").textContent = `Running ${mode} forensic analysis...`;
  try {
    const resp = await fetch(ep, { method: "POST", body: fd });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.detail || "Analysis failed");
    document.getElementById("runMeta").textContent = `Done in ${data.inference_sec}s (${mode})`;
    renderReport(data);
    loadHistory();
  } catch (err) {
    document.getElementById("runMeta").textContent = `Error: ${err.message}`;
  } finally {
    runBtn.disabled = false;
  }
});

loadHistory();
</script>
</body>
</html>"""


def _make_run_id(raw_name: str) -> str:
    stem = re.sub(r"[^a-zA-Z0-9]+", "_", Path(raw_name).stem).strip("_")[:28] or "media"
    return f"{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f')[:19]}_{stem}"


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    return HTMLResponse(WORKBENCH_HTML)


@app.get("/health")
def health() -> JSONResponse:
    eng = _engine
    return JSONResponse({
        "status": "ok",
        "checkpoint_exists": Path(CKPT_PATH).exists(),
        "engine_loaded": eng is not None,
        "visual_v2_loaded": bool(eng is not None and eng.visual_s0_is_v2),
        "audio_s0_loaded": bool(eng is not None and eng.audio_s0 is not None),
    })


@app.get("/api/history")
def list_history() -> JSONResponse:
    if not HISTORY_DIR.exists():
        return JSONResponse([])
    runs = []
    for d in sorted(HISTORY_DIR.iterdir(), reverse=True):
        rp = d / "report.json"
        if d.is_dir() and rp.exists():
            try:
                data = json.loads(rp.read_text())
                runs.append({
                    "run_id": d.name,
                    "source_name": data.get("source_name", d.name),
                    "media_type": data.get("media_type", "video"),
                    "risk_tier": data.get("risk_tier", "LOW"),
                    "overall_risk_score": data.get("overall_risk_score", 0.0),
                    "created_at": data.get("created_at", ""),
                })
            except Exception:
                continue
    return JSONResponse(runs[:50])


@app.get("/api/history/{run_id}")
def get_history_run(run_id: str) -> JSONResponse:
    rp = HISTORY_DIR / Path(run_id).name / "report.json"
    if not rp.exists():
        raise HTTPException(status_code=404, detail="Run not found")
    return JSONResponse(json.loads(rp.read_text()))


@app.get("/api/history/{run_id}/media")
def get_history_media(run_id: str) -> FileResponse:
    d = HISTORY_DIR / Path(run_id).name
    for fname, mime in [
        ("synced.mp4", "video/mp4"),
        ("audio.wav", "audio/wav"),
        ("input_audio", "application/octet-stream"),
        ("input_image.png", "image/png"),
    ]:
        p = d / fname
        if p.exists():
            return FileResponse(str(p), media_type=mime)
    raise HTTPException(status_code=404, detail="Media not found")


@app.delete("/api/history/{run_id}")
def delete_history_run(run_id: str) -> JSONResponse:
    d = HISTORY_DIR / Path(run_id).name
    if d.exists() and d.is_dir():
        shutil.rmtree(d)
    return JSONResponse({"deleted": run_id})


@app.post("/api/analyze")
async def analyze_video_endpoint(
    video: UploadFile = File(...),
    stride_sec: float = Form(2.0),
) -> JSONResponse:
    t0 = time.time()
    try:
        eng = get_engine()
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc))

    HISTORY_DIR.mkdir(parents=True, exist_ok=True)
    raw_name = video.filename or "input.mp4"
    raw_bytes = await video.read()
    run_id = _make_run_id(raw_name)
    run_dir = HISTORY_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    hist_vid = run_dir / "synced.mp4"

    def _run():
        with tempfile.TemporaryDirectory() as tmp:
            vid_path = Path(tmp) / raw_name
            vid_path.write_bytes(raw_bytes)

            def _transcode() -> bool:
                cmd = [
                    "ffmpeg", "-y", "-v", "error", "-i", str(vid_path),
                    "-map", "0:v:0?", "-map", "0:a:0?",
                    "-vf", "fps=25", "-vsync", "cfr",
                    "-c:v", "libx264", "-preset", "ultrafast", "-crf", "22", "-pix_fmt", "yuv420p",
                    "-ar", "16000", "-ac", "1", "-c:a", "aac", "-b:a", "128k",
                    "-movflags", "+faststart", str(hist_vid),
                ]
                r = subprocess.run(cmd, capture_output=True)
                return r.returncode == 0 and hist_vid.exists() and hist_vid.stat().st_size > 1000

            with ThreadPoolExecutor(max_workers=1) as ex:
                pb_fut = ex.submit(_transcode)
                report = eng.analyze_video(str(vid_path), window_sec=4.0, stride_sec=stride_sec)
                pb_ok = pb_fut.result()

            payload = eng.to_dict(report)
            payload.update({
                "media_type": "video",
                "inference_sec": round(time.time() - t0, 2),
                "run_id": run_id,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "source_name": raw_name,
            })
            if pb_ok:
                payload["playback_url"] = f"/api/history/{run_id}/media"
            (run_dir / "report.json").write_text(json.dumps(payload, indent=2))
            return payload

    return JSONResponse(await asyncio.to_thread(_run))


@app.post("/api/analyze-audio")
async def analyze_audio_endpoint(
    audio: UploadFile = File(...),
    stride_sec: float = Form(2.0),
) -> JSONResponse:
    t0 = time.time()
    try:
        eng = get_engine()
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc))

    HISTORY_DIR.mkdir(parents=True, exist_ok=True)
    raw_name = audio.filename or "input.wav"
    raw_bytes = await audio.read()
    run_id = _make_run_id(raw_name)
    run_dir = HISTORY_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    def _run():
        with tempfile.TemporaryDirectory() as tmp:
            aud_path = Path(tmp) / raw_name
            aud_path.write_bytes(raw_bytes)
            report = eng.analyze_audio(str(aud_path), window_sec=4.0, stride_sec=stride_sec)
            out_wav = run_dir / "audio.wav"
            subprocess.run(
                ["ffmpeg", "-y", "-v", "error", "-i", str(aud_path), "-vn", "-ac", "1", "-ar", "16000", str(out_wav)],
                capture_output=True,
            )
            payload = eng.to_dict(report)
            payload.update({
                "media_type": "audio",
                "inference_sec": round(time.time() - t0, 2),
                "run_id": run_id,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "source_name": raw_name,
            })
            if out_wav.exists():
                payload["playback_url"] = f"/api/history/{run_id}/media"
            (run_dir / "report.json").write_text(json.dumps(payload, indent=2))
            return payload

    return JSONResponse(await asyncio.to_thread(_run))


@app.post("/api/analyze-image")
async def analyze_image_endpoint(image: UploadFile = File(...)) -> JSONResponse:
    t0 = time.time()
    try:
        eng = get_engine()
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc))

    HISTORY_DIR.mkdir(parents=True, exist_ok=True)
    raw_name = image.filename or "input.png"
    raw_bytes = await image.read()
    run_id = _make_run_id(raw_name)
    run_dir = HISTORY_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    def _run():
        with tempfile.TemporaryDirectory() as tmp:
            img_path = Path(tmp) / raw_name
            img_path.write_bytes(raw_bytes)
            report = eng.analyze_image(str(img_path))
            shutil.copy2(str(img_path), str(run_dir / "input_image.png"))
            payload = eng.to_dict(report)
            payload.update({
                "media_type": "image",
                "inference_sec": round(time.time() - t0, 2),
                "run_id": run_id,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "source_name": raw_name,
                "playback_url": f"/api/history/{run_id}/media",
            })
            (run_dir / "report.json").write_text(json.dumps(payload, indent=2))
            return payload

    return JSONResponse(await asyncio.to_thread(_run))


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8081")))
    args = parser.parse_args()
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
