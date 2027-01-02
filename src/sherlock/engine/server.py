"""Sherlock-Omni REST API & Forensic Workbench (Video, Audio & Image Deepfake Detection)."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager, contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import threading
import time
from typing import Any, Dict, Iterator, Optional
import uuid

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
import uvicorn

from sherlock.engine.inference import SherlockEngine
from sherlock.paths import CHECKPOINTS_DIR, OUTPUTS_DIR, ensure_checkpoints

CKPT_PATH = os.environ.get(
    "SHERLOCK_CKPT",
    str(CHECKPOINTS_DIR / "sherlock_omni_v2_realworld" / "best_sherlock_omni.pt"),
)
HISTORY_DIR = Path(os.environ.get("SHERLOCK_HISTORY_DIR", str(OUTPUTS_DIR / "deepfake_history")))
MODEL_VERSION = os.environ.get("SHERLOCK_VERSION", "v2").strip().lower()
SAVE_HISTORY = os.environ.get("SHERLOCK_SAVE_HISTORY", "1").strip().lower() not in ("0", "false", "no")
PRELOAD_ENGINE = os.environ.get("SHERLOCK_PRELOAD", "0").strip().lower() in ("1", "true", "yes")
MAX_UPLOAD_MB = int(os.environ.get("SHERLOCK_MAX_UPLOAD_MB", "95"))
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024
MAX_DURATION_SEC = float(os.environ.get("SHERLOCK_MAX_DURATION_SEC", "1800"))
JOBS_DIR = Path(os.environ.get("SHERLOCK_JOBS_DIR", str(Path(tempfile.gettempdir()) / "sherlock_jobs")))
JOB_TTL_SEC = 1800.0
MAX_JOBS_KEPT = 100

_engine: Optional[SherlockEngine] = None
_engine_lock = threading.Lock()
_init_lock = threading.Lock()
_jobs_lock = threading.Lock()
_job_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="sherlock_job")


def get_engine() -> SherlockEngine:
    global _engine
    if _engine is None:
        with _init_lock:
            if _engine is None:
                if not Path(CKPT_PATH).exists():
                    ensure_checkpoints()
                # Load v2 weights once so the server can serve both v2 and v1 per request.
                _engine = SherlockEngine(checkpoint_path=CKPT_PATH, use_vjepa2=True, version="v2")
    return _engine


@contextmanager
def _inference_version(eng: SherlockEngine, version: str) -> Iterator[str]:
    """Thread-safe GPU lock + per-request v1/v2 mode switch with zero extra VRAM."""
    ver = (version or MODEL_VERSION).strip().lower()
    if ver not in ("v1", "v2"):
        raise HTTPException(status_code=400, detail=f"Unsupported version '{version}'. Use 'v1' or 'v2'.")
    with _engine_lock:
        saved_wf = eng.wf_aigc
        saved_sustained = eng.aud_s0_sustained_thr
        saved_slope = eng.aud_s0_slope
        saved_ver = eng.version
        try:
            eng.version = ver
            if ver == "v1":
                eng.wf_aigc = None
                eng.aud_s0_sustained_thr = eng.aud_s0_thr
                eng.aud_s0_slope = 1.2
            yield ver
        finally:
            eng.wf_aigc = saved_wf
            eng.aud_s0_sustained_thr = saved_sustained
            eng.aud_s0_slope = saved_slope
            eng.version = saved_ver


def _validate_version(version: str) -> str:
    ver = (version or MODEL_VERSION).strip().lower()
    if ver not in ("v1", "v2"):
        raise HTTPException(status_code=400, detail=f"Unsupported version '{version}'. Use 'v1' or 'v2'.")
    return ver


async def _read_upload_limited(upload: UploadFile) -> bytes:
    chunks = []
    total = 0
    while True:
        chunk = await upload.read(1024 * 1024)
        if not chunk:
            break
        total += len(chunk)
        if total > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail=(
                    f"File exceeds {MAX_UPLOAD_MB} MB hosted upload limit. "
                    "Compress below 95 MB or run `sherlock-detect` locally for larger raw files."
                ),
            )
        chunks.append(chunk)
    if total == 0:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    return b"".join(chunks)


def _job_path(job_id: str) -> Path:
    safe_id = re.sub(r"[^a-zA-Z0-9_-]", "", job_id)
    return JOBS_DIR / f"{safe_id}.json"


def _write_job(job_id: str, record: Dict[str, Any]) -> None:
    JOBS_DIR.mkdir(parents=True, exist_ok=True)
    dst = _job_path(job_id)
    tmp = dst.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(record), encoding="utf-8")
    tmp.replace(dst)


def _read_job(job_id: str) -> Optional[Dict[str, Any]]:
    p = _job_path(job_id)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def _prune_old_jobs() -> None:
    if not JOBS_DIR.exists():
        return
    now = time.time()
    try:
        files = sorted(JOBS_DIR.glob("*.json"), key=lambda p: p.stat().st_mtime)
        for p in files:
            try:
                if (now - p.stat().st_mtime) > JOB_TTL_SEC:
                    p.unlink(missing_ok=True)
            except Exception:
                continue
        remaining = sorted(JOBS_DIR.glob("*.json"), key=lambda p: p.stat().st_mtime)
        if len(remaining) > MAX_JOBS_KEPT:
            for p in remaining[: len(remaining) - MAX_JOBS_KEPT]:
                p.unlink(missing_ok=True)
    except Exception:
        pass


def _run_media_analysis(
    kind: str,
    raw_bytes: bytes,
    raw_name: str,
    ver: str,
    stride_sec: float = 2.0,
) -> Dict[str, Any]:
    t0 = time.time()
    eng = get_engine()
    run_id = _make_run_id(raw_name)

    with tempfile.TemporaryDirectory() as tmp:
        media_path = Path(tmp) / raw_name
        media_path.write_bytes(raw_bytes)

        run_dir: Optional[Path] = None
        pb_ok = False
        if kind == "video":
            if SAVE_HISTORY:
                HISTORY_DIR.mkdir(parents=True, exist_ok=True)
                run_dir = HISTORY_DIR / run_id
                run_dir.mkdir(parents=True, exist_ok=True)
                hist_vid = run_dir / "synced.mp4"

                def _transcode() -> bool:
                    cmd = [
                        "ffmpeg", "-y", "-v", "error", "-i", str(media_path),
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
                    with _inference_version(eng, ver):
                        report = eng.analyze_video(
                            str(media_path),
                            window_sec=4.0,
                            stride_sec=stride_sec,
                            max_duration_sec=MAX_DURATION_SEC,
                        )
                    pb_ok = pb_fut.result()
            else:
                with _inference_version(eng, ver):
                    report = eng.analyze_video(
                        str(media_path),
                        window_sec=4.0,
                        stride_sec=stride_sec,
                        max_duration_sec=MAX_DURATION_SEC,
                    )
        elif kind == "audio":
            with _inference_version(eng, ver):
                report = eng.analyze_audio(
                    str(media_path),
                    window_sec=4.0,
                    stride_sec=stride_sec,
                    max_duration_sec=MAX_DURATION_SEC,
                )
            if SAVE_HISTORY:
                HISTORY_DIR.mkdir(parents=True, exist_ok=True)
                run_dir = HISTORY_DIR / run_id
                run_dir.mkdir(parents=True, exist_ok=True)
                out_wav = run_dir / "audio.wav"
                subprocess.run(
                    ["ffmpeg", "-y", "-v", "error", "-i", str(media_path), "-vn", "-ac", "1", "-ar", "16000", str(out_wav)],
                    capture_output=True,
                )
                pb_ok = out_wav.exists()
        elif kind == "image":
            with _inference_version(eng, ver):
                report = eng.analyze_image(str(media_path))
            if SAVE_HISTORY:
                HISTORY_DIR.mkdir(parents=True, exist_ok=True)
                run_dir = HISTORY_DIR / run_id
                run_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(str(media_path), str(run_dir / "input_image.png"))
                pb_ok = True
        else:
            raise ValueError(f"Unsupported media kind: {kind}")

        payload = eng.to_dict(report)
        payload.update({
            "version": ver,
            "media_type": kind,
            "inference_sec": round(time.time() - t0, 2),
            "run_id": run_id,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "source_name": raw_name,
        })
        if pb_ok and run_dir is not None:
            payload["playback_url"] = f"/api/history/{run_id}/media"
        if run_dir is not None:
            (run_dir / "report.json").write_text(json.dumps(payload, indent=2))
        return payload


def _submit_async_job(kind: str, raw_bytes: bytes, raw_name: str, ver: str, stride_sec: float = 2.0) -> Dict[str, Any]:
    _prune_old_jobs()
    job_id = uuid.uuid4().hex[:16]
    now = time.time()
    job_rec: Dict[str, Any] = {
        "job_id": job_id,
        "status": "queued",
        "media_type": kind,
        "version": ver,
        "source_name": raw_name,
        "created_ts": now,
        "updated_at": now,
        "started_ts": None,
        "result": None,
        "error": None,
    }
    with _jobs_lock:
        _write_job(job_id, job_rec)

    def _worker() -> None:
        with _jobs_lock:
            job_rec["status"] = "running"
            job_rec["started_ts"] = time.time()
            job_rec["updated_at"] = time.time()
            _write_job(job_id, job_rec)
        try:
            payload = _run_media_analysis(kind, raw_bytes, raw_name, ver, stride_sec=stride_sec)
            with _jobs_lock:
                job_rec["status"] = "done"
                job_rec["result"] = payload
                job_rec["updated_at"] = time.time()
                _write_job(job_id, job_rec)
        except Exception as exc:
            with _jobs_lock:
                job_rec["status"] = "error"
                job_rec["error"] = str(exc)
                job_rec["updated_at"] = time.time()
                _write_job(job_id, job_rec)

    _job_executor.submit(_worker)
    return {
        "job_id": job_id,
        "status": "queued",
        "version": ver,
        "media_type": kind,
        "poll_url": f"/api/jobs/{job_id}",
    }


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    if PRELOAD_ENGINE:
        await asyncio.to_thread(get_engine)
    yield


app = FastAPI(
    title="Sherlock-Omni Deepfake Detection API",
    description="Multimodal video and audio deepfake detection (supports v1 baseline and v2 latest).",
    version="2.0.0",
    lifespan=_lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


STATIC_DIR = Path(__file__).resolve().parent / "static"
REPO_ASSETS_DIR = Path(__file__).resolve().parents[3] / ".github" / "assets"


def _make_run_id(raw_name: str) -> str:
    stem = re.sub(r"[^a-zA-Z0-9]+", "_", Path(raw_name).stem).strip("_")[:28] or "media"
    return f"{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f')[:19]}_{stem}"


def _render_workbench() -> str:
    html_file = STATIC_DIR / "index.html"
    tpl = html_file.read_text(encoding="utf-8") if html_file.exists() else "<h1>Sherlock-Omni API</h1>"
    return (
        tpl
        .replace("__MAX_MB__", str(MAX_UPLOAD_MB))
        .replace("__HIST_DISPLAY__", "block" if SAVE_HISTORY else "none")
        .replace("__SAVE_HISTORY_JS__", "true" if SAVE_HISTORY else "false")
    )


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    return HTMLResponse(
        _render_workbench(),
        headers={"Cache-Control": "no-store"},
    )


@app.get("/assets/hero.png")
def hero_asset() -> FileResponse:
    for p in (STATIC_DIR / "hero.png", REPO_ASSETS_DIR / "hero.png"):
        if p.exists():
            return FileResponse(str(p), media_type="image/png", headers={"Cache-Control": "public, max-age=86400"})
    raise HTTPException(status_code=404, detail="Hero asset not found")


@app.get("/health")
def health() -> JSONResponse:
    eng = _engine
    ready = (eng is not None) or (not PRELOAD_ENGINE)
    status_code = 200 if ready else 503
    return JSONResponse({
        "status": "ok" if ready else "loading",
        "default_version": MODEL_VERSION,
        "supported_versions": ["v1", "v2"],
        "checkpoint_exists": Path(CKPT_PATH).exists(),
        "engine_loaded": ready,
        "visual_v2_loaded": bool(eng is not None and eng.visual_s0_is_v2),
        "wf_aigc_loaded": bool(eng is not None and eng.wf_aigc is not None),
        "audio_s0_loaded": bool(eng is not None and eng.audio_s0 is not None),
        "save_history": SAVE_HISTORY,
        "max_upload_mb": MAX_UPLOAD_MB,
        "max_duration_sec": int(MAX_DURATION_SEC),
    }, status_code=status_code)


@app.get("/api/jobs/{job_id}")
def get_job_status(job_id: str) -> JSONResponse:
    job = _read_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found or expired")
    out: Dict[str, Any] = {
        "job_id": job["job_id"],
        "status": job["status"],
        "media_type": job["media_type"],
        "version": job["version"],
        "source_name": job["source_name"],
        "elapsed_sec": round(time.time() - job["created_ts"], 2),
    }
    if job["status"] == "done":
        out["result"] = job["result"]
    elif job["status"] == "error":
        out["error"] = job["error"]
    return JSONResponse(out)


@app.post("/api/jobs/analyze", status_code=202)
async def submit_video_job(
    video: UploadFile = File(...),
    version: str = Form(MODEL_VERSION),
    stride_sec: float = Form(2.0),
) -> JSONResponse:
    ver = _validate_version(version)
    raw_bytes = await _read_upload_limited(video)
    raw_name = Path(video.filename or "input.mp4").name
    return JSONResponse(_submit_async_job("video", raw_bytes, raw_name, ver, stride_sec=stride_sec), status_code=202)


@app.post("/api/jobs/analyze-audio", status_code=202)
async def submit_audio_job(
    audio: UploadFile = File(...),
    version: str = Form(MODEL_VERSION),
    stride_sec: float = Form(2.0),
) -> JSONResponse:
    ver = _validate_version(version)
    raw_bytes = await _read_upload_limited(audio)
    raw_name = Path(audio.filename or "input.wav").name
    return JSONResponse(_submit_async_job("audio", raw_bytes, raw_name, ver, stride_sec=stride_sec), status_code=202)


@app.get("/api/history")
def list_history() -> JSONResponse:
    if not SAVE_HISTORY or not HISTORY_DIR.exists():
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
                    "version": data.get("version", MODEL_VERSION),
                    "risk_tier": data.get("risk_tier", "LOW"),
                    "overall_risk_score": data.get("overall_risk_score", 0.0),
                    "created_at": data.get("created_at", ""),
                })
            except Exception:
                continue
    return JSONResponse(runs[:50])


@app.get("/api/history/{run_id}")
def get_history_run(run_id: str) -> JSONResponse:
    if not SAVE_HISTORY:
        raise HTTPException(status_code=404, detail="History storage is disabled on this endpoint")
    rp = HISTORY_DIR / Path(run_id).name / "report.json"
    if not rp.exists():
        raise HTTPException(status_code=404, detail="Run not found")
    return JSONResponse(json.loads(rp.read_text()))


@app.get("/api/history/{run_id}/media")
def get_history_media(run_id: str) -> FileResponse:
    if not SAVE_HISTORY:
        raise HTTPException(status_code=404, detail="History storage is disabled on this endpoint")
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
    if not SAVE_HISTORY:
        raise HTTPException(status_code=404, detail="History storage is disabled on this endpoint")
    d = HISTORY_DIR / Path(run_id).name
    if d.exists() and d.is_dir():
        shutil.rmtree(d)
    return JSONResponse({"deleted": run_id})


@app.post("/api/analyze")
async def analyze_video_endpoint(
    video: UploadFile = File(...),
    version: str = Form(MODEL_VERSION),
    stride_sec: float = Form(2.0),
) -> JSONResponse:
    ver = _validate_version(version)
    raw_bytes = await _read_upload_limited(video)
    raw_name = Path(video.filename or "input.mp4").name
    try:
        payload = await asyncio.to_thread(_run_media_analysis, "video", raw_bytes, raw_name, ver, stride_sec)
        return JSONResponse(payload)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Video analysis failed: {exc}")


@app.post("/api/analyze-audio")
async def analyze_audio_endpoint(
    audio: UploadFile = File(...),
    version: str = Form(MODEL_VERSION),
    stride_sec: float = Form(2.0),
) -> JSONResponse:
    ver = _validate_version(version)
    raw_bytes = await _read_upload_limited(audio)
    raw_name = Path(audio.filename or "input.wav").name
    try:
        payload = await asyncio.to_thread(_run_media_analysis, "audio", raw_bytes, raw_name, ver, stride_sec)
        return JSONResponse(payload)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Audio analysis failed: {exc}")


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8081")))
    args = parser.parse_args()
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
