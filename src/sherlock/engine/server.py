"""Sherlock-Omni Live Interview Simulator, Forensic Workbench & REST API (Port 8081)."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Optional

from fastapi import Body, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
import uvicorn

from sherlock.engine.inference import SherlockEngine
from sherlock.paths import ASSETS_DIR as DEFAULT_ASSETS_DIR, CHECKPOINTS_DIR, OUTPUTS_DIR

CKPT_PATH = os.environ.get(
    "SHERLOCK_CKPT",
    str(CHECKPOINTS_DIR / "sherlock_omni_v2_realworld" / "best_sherlock_omni.pt"),
)
LAST_RUN_DIR = Path(os.environ.get("SHERLOCK_LAST_RUN_DIR", str(OUTPUTS_DIR / "last_live_run")))
HISTORY_DIR = Path(os.environ.get("SHERLOCK_HISTORY_DIR", str(OUTPUTS_DIR / "history")))
ASSETS_DIR = Path(os.environ.get("SHERLOCK_ASSETS_DIR", str(DEFAULT_ASSETS_DIR)))

app = FastAPI(title="Sherlock-Omni Forensic Engine", version="3.1.0")
_engine: Optional[SherlockEngine] = None


def get_engine() -> SherlockEngine:
    global _engine
    if _engine is None:
        if not Path(CKPT_PATH).exists():
            raise RuntimeError(f"Checkpoint not found at {CKPT_PATH}")
        _engine = SherlockEngine(checkpoint_path=CKPT_PATH, use_vjepa2=True)
    return _engine


DASHBOARD_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Sherlock — Live Interview</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap" rel="stylesheet">
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.3/dist/chart.umd.min.js"></script>
<style>
  :root {
    --bg: #ffffff;
    --bg-subtle: #f7f7f8;
    --bg-muted: #f0f0f2;
    --border: #e5e5e8;
    --border-strong: #d1d1d6;
    --ink: #0a0a0b;
    --ink-2: #52525b;
    --ink-3: #8e8e93;
    --ok: #059669;
    --ok-soft: #ecfdf5;
    --warn: #d97706;
    --danger: #dc2626;
    --danger-soft: #fef2f2;
    --sans: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    --mono: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace;
    --shadow-sm: 0 1px 2px rgba(0,0,0,0.04);
    --shadow-md: 0 12px 36px rgba(0,0,0,0.08);
  }

  * { box-sizing: border-box; }
  html, body {
    margin: 0; padding: 0;
    background: var(--bg); color: var(--ink);
    font-family: var(--sans); font-size: 14px; line-height: 1.5;
    -webkit-font-smoothing: antialiased;
  }

  /* Header */
  header {
    height: 58px; padding: 0 28px;
    border-bottom: 1px solid var(--border);
    background: rgba(255,255,255,0.9);
    backdrop-filter: blur(12px);
    position: sticky; top: 0; z-index: 50;
    display: grid; grid-template-columns: 1fr auto 1fr; align-items: center;
  }
  .brand {
    display: flex; align-items: center; gap: 10px;
    font-weight: 600; font-size: 15px; letter-spacing: -0.02em;
    color: var(--ink); text-decoration: none;
  }
  .logo-dot {
    width: 22px; height: 22px; border-radius: 6px;
    background: var(--ink); color: #fff;
    display: grid; place-items: center;
  }
  .mode-pills {
    display: inline-flex; padding: 3px;
    background: var(--bg-subtle); border: 1px solid var(--border);
    border-radius: 999px; gap: 2px;
  }
  .mode-btn {
    border: none; background: transparent; color: var(--ink-2);
    padding: 6px 16px; border-radius: 999px;
    font-family: inherit; font-size: 13px; font-weight: 500; cursor: pointer;
    transition: all 0.16s ease;
  }
  .mode-btn:hover { color: var(--ink); }
  .mode-btn.active {
    background: #fff; color: var(--ink);
    box-shadow: 0 1px 3px rgba(0,0,0,0.08);
  }
  .hdr-right { display: flex; align-items: center; justify-content: flex-end; gap: 12px; }
  .engine-status { display: inline-flex; align-items: center; gap: 6px; font-size: 12.5px; color: var(--ink-2); }
  .dot { width: 7px; height: 7px; border-radius: 50%; background: var(--ok); }
  .dot.off { background: var(--danger); }

  /* Buttons */
  .btn {
    display: inline-flex; align-items: center; justify-content: center; gap: 7px;
    font-family: inherit; font-size: 13.5px; font-weight: 500;
    padding: 10px 20px; border-radius: 999px; cursor: pointer;
    border: 1px solid transparent; transition: all 0.15s ease; white-space: nowrap;
  }
  .btn:disabled { opacity: 0.4; cursor: not-allowed; }
  .btn-ink { background: var(--ink); color: #fff; }
  .btn-ink:hover:not(:disabled) { background: #27272a; }
  .btn-ghost { background: #fff; color: var(--ink); border-color: var(--border); }
  .btn-ghost:hover:not(:disabled) { background: var(--bg-subtle); border-color: var(--border-strong); }
  .btn-sm { padding: 6px 13px; font-size: 12.5px; }

  main { max-width: 1160px; margin: 0 auto; padding: 32px 24px 88px; }

  /* ==================== LOBBY (PRE-CALL) ==================== */
  .lobby-grid {
    display: grid; grid-template-columns: 1.35fr 1fr; gap: 32px; align-items: center;
    max-width: 980px; margin: 24px auto 0;
  }
  @media (max-width: 860px) { .lobby-grid { grid-template-columns: 1fr; } }

  .lobby-cam {
    position: relative; aspect-ratio: 16 / 10; border-radius: 18px;
    background: #111113; overflow: hidden; box-shadow: var(--shadow-md);
    border: 1px solid rgba(0,0,0,0.08);
  }
  .lobby-cam video { width: 100%; height: 100%; object-fit: cover; transform: scaleX(-1); display: block; }
  .lobby-cam-empty {
    position: absolute; inset: 0;
    display: flex; flex-direction: column; align-items: center; justify-content: center; gap: 12px;
    color: #d4d4d8;
  }
  .lobby-cam-icon {
    width: 48px; height: 48px; border-radius: 50%;
    background: rgba(255,255,255,0.08); display: grid; place-items: center;
  }
  .lobby-cam-label {
    position: absolute; bottom: 14px; left: 14px;
    background: rgba(10,10,11,0.68); backdrop-filter: blur(10px);
    color: #fff; font-size: 12px; padding: 4px 10px; border-radius: 999px;
    display: none;
  }
  .dev-bar {
    display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin-top: 12px;
  }
  @media (max-width: 600px) { .dev-bar { grid-template-columns: 1fr; } }
  .dev-field { display: flex; flex-direction: column; gap: 5px; }
  .dev-head { display: flex; align-items: center; justify-content: space-between; font-size: 11.5px; font-weight: 500; color: var(--ink-2); }
  .dev-select {
    width: 100%; height: 34px; padding: 0 10px; border-radius: 10px;
    border: 1px solid var(--border); background: #fff; color: var(--ink);
    font-family: inherit; font-size: 12.5px; outline: none;
  }
  .dev-select:focus { border-color: var(--ink); }
  .vu-track { width: 56px; height: 5px; border-radius: 999px; background: var(--bg-muted); overflow: hidden; }
  .vu-fill { height: 100%; width: 0%; background: var(--ok); border-radius: 999px; transition: width 0.06s linear; }

  .lobby-panel h1 {
    margin: 0 0 6px; font-size: 24px; font-weight: 600; letter-spacing: -0.03em;
  }
  .lobby-sub { margin: 0 0 24px; color: var(--ink-2); font-size: 14px; }

  .opt-group { margin-bottom: 18px; }
  .opt-label {
    display: block; font-size: 12px; font-weight: 500; color: var(--ink-2);
    margin-bottom: 8px;
  }
  .chip-row { display: flex; flex-wrap: wrap; gap: 7px; }
  .chip {
    border: 1px solid var(--border); background: #fff; color: var(--ink-2);
    padding: 7px 13px; border-radius: 999px; font-family: inherit; font-size: 13px;
    font-weight: 500; cursor: pointer; transition: all 0.14s;
  }
  .chip:hover { border-color: var(--border-strong); color: var(--ink); }
  .chip.active { background: var(--ink); color: #fff; border-color: var(--ink); }

  /* ==================== ACTIVE INTERVIEW CALL ROOM ==================== */
  #callRoom { display: none; }

  .call-shell { display: flex; gap: 18px; align-items: stretch; }
  .call-stage {
    flex: 1; background: #101013; border-radius: 20px; padding: 18px;
    box-shadow: var(--shadow-md); position: relative; overflow: hidden;
    display: flex; flex-direction: column; gap: 16px; min-height: 540px;
  }

  /* Call Top Bar */
  .call-top {
    display: flex; align-items: center; justify-content: space-between; gap: 12px;
    color: #e4e4e7; font-size: 13px;
  }
  .call-title-wrap { display: flex; align-items: center; gap: 10px; }
  .call-rec {
    display: inline-flex; align-items: center; gap: 7px;
    background: rgba(255,255,255,0.08); padding: 4px 11px; border-radius: 999px;
    font-family: var(--mono); font-size: 12px; color: #fafafa;
  }
  .rec-dot { width: 7px; height: 7px; border-radius: 50%; background: #ef4444; animation: blink 1.1s infinite; }
  @keyframes blink { 0%,100% { opacity: 1; } 50% { opacity: 0.25; } }
  .turn-pill {
    font-size: 12px; color: #a1a1aa;
    background: rgba(255,255,255,0.06); padding: 4px 11px; border-radius: 999px;
  }

  /* Video Tiles Grid (Zoom / Google Meet layout) */
  .tiles-grid {
    flex: 1; display: grid; grid-template-columns: 1fr 1fr; gap: 14px;
    align-items: stretch;
  }
  .tiles-grid.panel-mode { grid-template-columns: 1fr 1fr 1.15fr; }
  @media (max-width: 900px) { .tiles-grid, .tiles-grid.panel-mode { grid-template-columns: 1fr; } }

  .tile {
    position: relative; background: #18181c; border-radius: 14px; overflow: hidden;
    border: 2px solid rgba(255,255,255,0.06);
    min-height: 330px; display: flex; flex-direction: column;
    align-items: center; justify-content: center;
    transition: border-color 0.2s ease, box-shadow 0.2s ease;
  }
  .tile.speaking {
    border-color: #3b82f6;
    box-shadow: 0 0 0 3px rgba(59,130,246,0.22);
  }
  .tile.user-speaking {
    border-color: #10b981;
    box-shadow: 0 0 0 3px rgba(16,185,129,0.2);
  }
  .tile video.user-cam {
    width: 100%; height: 100%; object-fit: cover;
    transform: scaleX(-1); display: block; position: absolute; inset: 0;
  }
  .tile.int-tile {
    background: radial-gradient(circle at 50% 42%, #222735 0%, #14151a 72%);
  }
  .avatar-ring {
    position: relative; width: 96px; height: 96px;
    display: grid; place-items: center;
  }
  .avatar-ring::before, .avatar-ring::after {
    content: ""; position: absolute; inset: 0; border-radius: 50%;
    border: 2px solid rgba(59,130,246,0.55); opacity: 0; pointer-events: none;
  }
  .tile.speaking .avatar-ring::before { animation: ripple-ring 1.5s ease-out infinite; }
  .tile.speaking .avatar-ring::after { animation: ripple-ring 1.5s ease-out 0.65s infinite; }
  @keyframes ripple-ring {
    0% { transform: scale(1); opacity: 0.75; }
    100% { transform: scale(1.55); opacity: 0; }
  }
  .int-status-pill {
    margin-top: 6px; font-size: 11px; font-weight: 500;
    color: #94a3b8; background: rgba(255,255,255,0.06);
    border: 1px solid rgba(255,255,255,0.08);
    padding: 3px 10px; border-radius: 999px;
    transition: all 0.2s ease;
  }
  .tile.speaking .int-status-pill {
    color: #93c5fd; background: rgba(59,130,246,0.16);
    border-color: rgba(59,130,246,0.35);
  }
  .cap-replay {
    flex-shrink: 0; border: 1px solid rgba(255,255,255,0.14);
    background: rgba(255,255,255,0.06); color: #d4d4d8;
    width: 32px; height: 32px; border-radius: 999px;
    display: grid; place-items: center; cursor: pointer;
    transition: background 0.15s;
  }
  .cap-replay:hover { background: rgba(255,255,255,0.15); color: #fff; }
  .eq-bars { display: none; align-items: flex-end; gap: 2px; height: 11px; margin-left: 3px; }
  .tile.speaking .eq-bars, .tile.user-speaking .eq-bars { display: inline-flex; }
  .eq-bar { width: 2.5px; background: #60a5fa; border-radius: 2px; animation: eq 0.65s ease-in-out infinite alternate; }
  .tile.user-speaking .eq-bar { background: #34d399; }
  .eq-bar:nth-child(2) { animation-delay: 0.18s; }
  .eq-bar:nth-child(3) { animation-delay: 0.34s; }
  @keyframes eq { 0% { height: 3px; } 100% { height: 11px; } }
  .int-badge {
    position: absolute; top: 12px; left: 12px; z-index: 6;
    background: rgba(10,10,11,0.58); backdrop-filter: blur(8px);
    color: #d4d4d8; font-size: 11px; font-weight: 500;
    padding: 3px 9px; border-radius: 999px;
  }
  .cop-stream-dot {
    width: 6px; height: 6px; border-radius: 50%; background: #38bdf8;
    display: inline-block; animation: blink 0.9s infinite;
  }

  /* Interviewer Avatar inside Tile */
  .avatar-wrap {
    position: relative; display: flex; flex-direction: column; align-items: center; gap: 12px;
    padding: 20px; text-align: center;
  }
  .avatar-circle {
    width: 84px; height: 84px; border-radius: 50%;
    display: grid; place-items: center;
    font-size: 26px; font-weight: 600; color: #fff;
    position: relative; z-index: 2;
  }
  .av-1 { background: linear-gradient(145deg, #2563eb, #1d4ed8); }
  .av-2 { background: linear-gradient(145deg, #4f46e5, #3730a3); }

  .speak-waves {
    position: absolute; top: 20px; left: 50%; transform: translateX(-50%);
    width: 84px; height: 84px; border-radius: 50%;
    border: 2px solid rgba(59,130,246,0.6); opacity: 0; pointer-events: none;
  }
  .tile.speaking .speak-waves { animation: ripple 1.4s ease-out infinite; }
  @keyframes ripple {
    0% { transform: translateX(-50%) scale(1); opacity: 0.7; }
    100% { transform: translateX(-50%) scale(1.48); opacity: 0; }
  }

  .av-name { color: #fafafa; font-weight: 600; font-size: 15px; }
  .av-role { color: #a1a1aa; font-size: 12.5px; margin-top: -8px; }

  /* Tile bottom nametag */
  .nametag {
    position: absolute; bottom: 12px; left: 12px; z-index: 6;
    background: rgba(10,10,11,0.72); backdrop-filter: blur(8px);
    color: #fafafa; font-size: 12px; font-weight: 500;
    padding: 4px 10px; border-radius: 8px;
    display: inline-flex; align-items: center; gap: 6px;
  }

  /* Live Interviewer Caption / Question Bar inside Call */
  .caption-bar {
    background: rgba(255,255,255,0.06);
    border: 1px solid rgba(255,255,255,0.1);
    border-radius: 14px; padding: 14px 18px;
    display: flex; align-items: center; justify-content: space-between; gap: 16px;
  }
  .cap-speaker {
    font-size: 11.5px; font-weight: 600; color: #60a5fa;
    text-transform: uppercase; letter-spacing: 0.05em; margin-bottom: 3px;
  }
  .cap-text { color: #fafafa; font-size: 15px; line-height: 1.48; font-weight: 400; }

  /* Realistic Floating Stealth AI Copilot Overlay (Cluely Style) */
  .copilot-lens {
    position: absolute; top: 56px; left: 50%; transform: translateX(-50%); z-index: 25;
    width: min(540px, 82%);
    background: rgba(12, 12, 16, 0.84); backdrop-filter: blur(18px);
    border: 1px solid rgba(255,255,255,0.18);
    border-radius: 14px; padding: 12px 15px;
    color: #f4f4f5; box-shadow: 0 18px 40px rgba(0,0,0,0.45);
    display: none;
  }
  .cop-head {
    display: flex; align-items: center; justify-content: space-between; gap: 8px;
    margin-bottom: 7px;
  }
  .cop-tag {
    display: inline-flex; align-items: center; gap: 6px;
    font-size: 11px; font-weight: 600; color: #38bdf8; letter-spacing: 0.04em; text-transform: uppercase;
  }
  .cop-actions { display: flex; gap: 5px; }
  .cop-mini {
    border: 1px solid rgba(255,255,255,0.15); background: rgba(255,255,255,0.07);
    color: #e4e4e7; font-family: inherit; font-size: 11px;
    padding: 2px 8px; border-radius: 999px; cursor: pointer;
  }
  .cop-mini:hover { background: rgba(255,255,255,0.16); }
  .cop-body {
    font-size: 13px; line-height: 1.58; max-height: 145px; overflow-y: auto;
    color: #fafafa; outline: none; white-space: pre-wrap;
  }

  /* Side Copilot Window (when docked to side) */
  .copilot-side {
    display: none; width: 320px; flex-shrink: 0;
    background: var(--bg-subtle); border: 1px solid var(--border);
    border-radius: 18px; padding: 16px;
    flex-direction: column; gap: 10px;
  }
  .call-shell.copilot-on-side .copilot-side { display: flex; }
  .cop-side-body {
    flex: 1; background: #fff; border: 1px solid var(--border); border-radius: 12px;
    padding: 13px; font-size: 13px; line-height: 1.62; color: var(--ink);
    outline: none; overflow-y: auto; white-space: pre-wrap;
  }

  /* Call Control Bar */
  .call-dock {
    display: flex; align-items: center; justify-content: space-between; gap: 10px;
    flex-wrap: wrap; padding-top: 2px;
  }
  .dock-group { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  .cbtn {
    border: 1px solid rgba(255,255,255,0.12); background: rgba(255,255,255,0.08);
    color: #f4f4f5; height: 40px; padding: 0 15px; border-radius: 999px;
    font-family: inherit; font-size: 13px; font-weight: 500;
    display: inline-flex; align-items: center; gap: 7px; cursor: pointer;
    transition: background 0.15s, border-color 0.15s;
  }
  .cbtn:hover { background: rgba(255,255,255,0.15); }
  .cbtn.active { background: rgba(56,189,248,0.18); border-color: rgba(56,189,248,0.5); color: #e0f2fe; }
  .cbtn.muted { background: rgba(239,68,68,0.18); border-color: rgba(239,68,68,0.5); color: #fecaca; }
  .cbtn-next { background: #fff; color: #0a0a0b; border-color: transparent; font-weight: 600; }
  .cbtn-next:hover { background: #e4e4e7; }
  .cbtn-end { background: #dc2626; color: #fff; border-color: transparent; font-weight: 600; padding: 0 20px; }
  .cbtn-end:hover { background: #b91c1c; }

  /* ==================== UPLOAD VIEW ==================== */
  .upload-wrap { max-width: 640px; margin: 24px auto 0; }
  .dropzone {
    border: 1.5px dashed var(--border-strong); border-radius: 18px;
    background: var(--bg-subtle); padding: 56px 28px;
    text-align: center; cursor: pointer; transition: border-color 0.16s, background 0.16s;
  }
  .dropzone:hover, .dropzone.drag { border-color: var(--ink); background: var(--bg-muted); }
  .drop-icon {
    width: 44px; height: 44px; border-radius: 12px; margin: 0 auto 14px;
    background: #fff; border: 1px solid var(--border);
    display: grid; place-items: center; color: var(--ink); box-shadow: var(--shadow-sm);
  }
  .drop-title { font-size: 16px; font-weight: 600; margin-bottom: 4px; }
  .drop-sub { font-size: 13px; color: var(--ink-2); }
  .upload-preview {
    display: none; margin-top: 18px;
    border: 1px solid var(--border); border-radius: 16px; overflow: hidden; background: #fff;
  }
  .upload-preview video { width: 100%; max-height: 340px; background: #000; display: block; }
  .upload-bar { padding: 14px 18px; display: flex; align-items: center; justify-content: space-between; gap: 12px; flex-wrap: wrap; }
  .screen-attach { margin-top: 12px; display: flex; align-items: center; justify-content: center; gap: 10px; font-size: 12.5px; color: var(--ink-2); }
  .text-link { background: none; border: none; color: var(--ink-2); font-family: inherit; font-size: 12.5px; cursor: pointer; text-decoration: underline; text-underline-offset: 3px; }
  .text-link:hover { color: var(--ink); }

  /* ==================== LOADING & ERROR ==================== */
  .loading-view { display: none; max-width: 420px; margin: 90px auto; text-align: center; }
  .loader-bar { height: 3px; width: 100%; background: var(--bg-muted); border-radius: 999px; overflow: hidden; margin: 18px 0 12px; }
  .loader-fill { height: 100%; width: 38%; background: var(--ink); border-radius: 999px; animation: slide 1.25s ease-in-out infinite; }
  @keyframes slide { 0% { transform: translateX(-120%); } 100% { transform: translateX(320%); } }
  .loading-title { font-size: 16px; font-weight: 600; }
  .loading-time { font-size: 13px; color: var(--ink-3); font-family: var(--mono); }

  .error-toast {
    display: none; max-width: 640px; margin: 16px auto 0;
    background: var(--danger-soft); border: 1px solid #fecaca; color: #991b1b;
    padding: 11px 16px; border-radius: 12px; font-size: 13px; text-align: center;
  }

  /* ==================== REPORT VIEW ==================== */
  #reportView { display: none; }
  .verdict-card {
    display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 20px;
    padding: 22px 26px; border-radius: 16px; border: 1px solid var(--border); background: #fff;
    box-shadow: var(--shadow-sm); margin-bottom: 24px;
  }
  .verdict-card.tier-LOW { border-left: 4px solid var(--ok); }
  .verdict-card.tier-MODERATE { border-left: 4px solid var(--warn); }
  .verdict-card.tier-HIGH, .verdict-card.tier-CRITICAL { border-left: 4px solid var(--danger); }
  .verdict-eyebrow { font-size: 11.5px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.06em; margin-bottom: 3px; }
  .tier-LOW .verdict-eyebrow { color: var(--ok); }
  .tier-MODERATE .verdict-eyebrow { color: var(--warn); }
  .tier-HIGH .verdict-eyebrow, .tier-CRITICAL .verdict-eyebrow { color: var(--danger); }
  .verdict-headline { font-size: 22px; font-weight: 600; letter-spacing: -0.025em; }
  .verdict-summary { font-size: 13.5px; color: var(--ink-2); margin-top: 5px; max-width: 680px; line-height: 1.48; }
  .verdict-stats { display: flex; align-items: center; gap: 28px; flex-wrap: wrap; }
  .stat-k { font-size: 11.5px; color: var(--ink-3); }
  .stat-v { font-size: 20px; font-weight: 600; font-family: var(--mono); }

  .media-card { border: 1px solid var(--border); border-radius: 16px; background: #fff; overflow: hidden; box-shadow: var(--shadow-sm); margin-bottom: 24px; }
  .player-wrap { background: #0a0a0b; }
  video#reportVideo { width: 100%; max-height: 400px; display: block; margin: 0 auto; background: #000; }
  .timeline-pane { padding: 18px 22px 20px; border-top: 1px solid var(--border); }
  .heatbar-head { display: flex; align-items: center; justify-content: space-between; margin-bottom: 8px; font-size: 12px; color: var(--ink-2); }
  .heatbar { display: flex; gap: 3px; height: 22px; margin-bottom: 10px; }
  .heat-seg { flex: 1; border-radius: 5px; cursor: pointer; transition: transform 0.12s, opacity 0.12s; opacity: 0.85; }
  .heat-seg:hover { opacity: 1; transform: scaleY(1.15); }
  .heat-seg.active { opacity: 1; box-shadow: 0 0 0 2px var(--ink); z-index: 2; }
  .turn-markers { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 14px; }
  .turn-jump {
    border: 1px solid var(--border); background: var(--bg-subtle); color: var(--ink-2);
    font-family: var(--mono); font-size: 11.5px; padding: 3px 9px; border-radius: 999px; cursor: pointer;
  }
  .turn-jump:hover { border-color: var(--ink); color: var(--ink); }

  .chart-head { display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 10px; margin-bottom: 10px; }
  .curve-toggles { display: flex; gap: 6px; flex-wrap: wrap; }
  .chip-toggle {
    border: 1px solid var(--border); background: #fff; color: var(--ink-2);
    font-family: inherit; font-size: 12px; padding: 3px 10px; border-radius: 999px;
    cursor: pointer; display: inline-flex; align-items: center; gap: 6px;
  }
  .chip-toggle.on { border-color: var(--ink); color: var(--ink); background: var(--bg-subtle); font-weight: 500; }
  .swatch { width: 8px; height: 8px; border-radius: 50%; }

  .details-grid { display: grid; grid-template-columns: 1.15fr 1fr; gap: 20px; margin-bottom: 20px; }
  @media (max-width: 820px) { .details-grid { grid-template-columns: 1fr; } }
  .card { border: 1px solid var(--border); border-radius: 16px; background: #fff; padding: 20px 22px; box-shadow: var(--shadow-sm); }
  .card-title { font-size: 14px; font-weight: 600; margin-bottom: 14px; }

  .incident {
    display: flex; align-items: flex-start; justify-content: space-between; gap: 12px;
    padding: 13px 14px; border-radius: 12px; background: var(--danger-soft); border: 1px solid #fecaca;
    margin-bottom: 10px; cursor: pointer;
  }
  .incident:hover { background: #fee2e2; }
  .inc-name { font-weight: 600; font-size: 13.5px; color: #991b1b; }
  .inc-desc { font-size: 12.5px; color: #7f1d1d; opacity: 0.85; margin-top: 2px; }
  .inc-time { font-family: var(--mono); font-size: 12px; font-weight: 600; color: #b91c1c; background: #fff; padding: 3px 8px; border-radius: 999px; border: 1px solid #fecaca; white-space: nowrap; }
  .clean-pill { display: flex; align-items: center; gap: 10px; padding: 14px 16px; border-radius: 12px; background: var(--ok-soft); border: 1px solid #a7f3d0; color: #065f46; font-size: 13.5px; font-weight: 500; }

  .sig-row { margin-bottom: 12px; }
  .sig-row.muted { opacity: 0.55; }
  .sig-top { display: flex; justify-content: space-between; font-size: 13px; margin-bottom: 5px; }
  .sig-pct { font-family: var(--mono); font-size: 12.5px; font-weight: 600; }
  .sig-track { height: 5px; background: var(--bg-muted); border-radius: 999px; overflow: hidden; }
  .sig-fill { height: 100%; border-radius: 999px; }

  details.inspector { border: 1px solid var(--border); border-radius: 16px; background: #fff; overflow: hidden; }
  details.inspector summary { padding: 14px 22px; cursor: pointer; font-size: 13.5px; font-weight: 500; color: var(--ink-2); list-style: none; display: flex; align-items: center; justify-content: space-between; }
  details.inspector summary:hover { color: var(--ink); background: var(--bg-subtle); }
  details.inspector summary::-webkit-details-marker { display: none; }
  .tbl-scroll { overflow-x: auto; border-top: 1px solid var(--border); }
  table { width: 100%; border-collapse: collapse; font-size: 12px; font-family: var(--mono); }
  th, td { padding: 10px 16px; text-align: left; border-bottom: 1px solid var(--border); white-space: nowrap; }
  td.flag-cell { white-space: normal; min-width: 220px; max-width: 420px; font-family: var(--sans); line-height: 1.4; }
  th { color: var(--ink-3); font-weight: 500; background: var(--bg-subtle); }
  tbody tr { cursor: pointer; }
  tbody tr:hover { background: var(--bg-subtle); }
  tbody tr.active { background: #eff6ff; }
</style>
</head>
<body>

<header>
  <a class="brand" href="#" onclick="returnToLobby(); return false;">
    <span class="logo-dot">
      <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.6"><circle cx="11" cy="11" r="7"/><path d="M21 21l-4.3-4.3"/></svg>
    </span>
    <span>Sherlock</span>
  </a>

  <div class="mode-pills" id="modePills">
    <button class="mode-btn active" id="tabLive" onclick="setTab('live')">Live Interview</button>
    <button class="mode-btn" id="tabUpload" onclick="setTab('upload')">Upload Recording</button>
    <button class="mode-btn" id="tabHistory" onclick="setTab('history')">History</button>
  </div>

  <div class="hdr-right">
    <button class="btn btn-ghost btn-sm" id="newBtn" onclick="returnToLobby()" style="display:none;">← New Interview</button>
    <span class="engine-status">
      <span class="dot" id="statusDot"></span>
      <span id="statusText">Ready</span>
    </span>
  </div>
</header>

<main>
  <!-- ==================== LIVE INTERVIEW TAB ==================== -->
  <div id="liveSection">

    <!-- STEP 1: PRE-CALL LOBBY -->
    <div id="lobbyView" class="lobby-grid">
      <div>
        <div class="lobby-cam">
          <video id="lobbyVideo" autoplay muted playsinline></video>
          <div class="lobby-cam-empty" id="lobbyEmpty">
            <div class="lobby-cam-icon">
              <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M23 7l-7 5 7 5V7z"/><rect x="1" y="5" width="15" height="14" rx="2"/></svg>
            </div>
            <button class="btn btn-ghost btn-sm" style="background:rgba(255,255,255,0.1);color:#fff;border-color:rgba(255,255,255,0.2);" onclick="previewCamera()">Preview Camera &amp; Mic</button>
          </div>
          <div class="lobby-cam-label" id="lobbyCamLabel">Camera &amp; mic ready</div>
        </div>
        <div class="dev-bar" id="devBar" style="display:none;">
          <div class="dev-field">
            <div class="dev-head"><span>Camera</span></div>
            <select class="dev-select" id="camSelect" onchange="switchDevices()"></select>
          </div>
          <div class="dev-field">
            <div class="dev-head">
              <span>Microphone</span>
              <span class="vu-track"><span class="vu-fill" id="lobbyVu"></span></span>
            </div>
            <select class="dev-select" id="micSelect" onchange="switchDevices()"></select>
          </div>
        </div>
      </div>

      <div class="lobby-panel">
        <h1>Interview Room</h1>
        <p class="lobby-sub">Join a quick 3-stage live interview. Stealth AI Copilot starts enabled by default so you can immediately test screen-reading detection — or hide it anytime to answer honestly.</p>

        <div class="opt-group">
          <span class="opt-label">Role</span>
          <div class="chip-row" id="roleChips">
            <button class="chip active" data-role="swe" onclick="selectRole('swe')">Software Eng</button>
            <button class="chip" data-role="finance" onclick="selectRole('finance')">Finance</button>
            <button class="chip" data-role="consulting" onclick="selectRole('consulting')">Consulting</button>
            <button class="chip" data-role="medical" onclick="selectRole('medical')">Medical</button>
            <button class="chip" data-role="behavioral" onclick="selectRole('behavioral')">Behavioral</button>
          </div>
        </div>

        <div class="opt-group">
          <span class="opt-label">Format</span>
          <div class="chip-row" id="formatChips">
            <button class="chip active" data-fmt="1on1" onclick="selectFormat('1on1')">1-on-1</button>
            <button class="chip" data-fmt="panel" onclick="selectFormat('panel')">Panel (2 Interviewers)</button>
          </div>
        </div>

        <button class="btn btn-ink" style="width:100%;margin-top:8px;" onclick="joinInterview()">Join Interview</button>
      </div>
    </div>

    <!-- STEP 2: ACTIVE LIVE CALL ROOM -->
    <div id="callRoom">
      <div class="call-shell" id="callShell">
        <div class="call-stage">
          <!-- Call Header -->
          <div class="call-top">
            <div class="call-title-wrap">
              <span class="call-rec"><span class="rec-dot"></span><span id="callClock">00:00</span></span>
              <span id="callTitle" style="font-weight:500;">Software Engineering Interview</span>
            </div>
            <span class="turn-pill" id="turnPill">Stage 1 of 3 · Introduction</span>
          </div>

          <!-- Stealth 0-deg Cluely Copilot HUD (only shown if user toggles AI Copilot) -->
          <div class="copilot-lens" id="copilotLens">
            <div class="cop-head">
              <span class="cop-tag">● AI Copilot · Suggested Answer</span>
              <div class="cop-actions">
                <button class="cop-mini" onclick="setCopilotPos('side')">Move Side</button>
                <button class="cop-mini" onclick="toggleCopilot(false)">Hide</button>
              </div>
            </div>
            <div class="cop-body" id="copilotLensText" contenteditable="true" spellcheck="false" oninput="syncCopilot('lens')"></div>
          </div>

          <!-- Participant Video Tiles -->
          <div class="tiles-grid" id="tilesGrid">
            <!-- Interviewer 1 (Clean Google Meet / Zoom Audio-Reactive Tile — zero jerky looping clips!) -->
            <div class="tile int-tile" id="tileInt1">
              <div class="int-badge" id="int1Role">Engineering Manager</div>
              <div class="avatar-wrap">
                <div class="avatar-ring">
                  <div class="avatar-circle av-1">SC</div>
                </div>
                <div class="av-name">Sarah Chen</div>
                <div class="int-status-pill" id="int1Status">Listening</div>
              </div>
              <div class="nametag">
                <span>Sarah Chen</span>
                <span class="eq-bars"><span class="eq-bar"></span><span class="eq-bar"></span><span class="eq-bar"></span></span>
              </div>
            </div>

            <!-- Interviewer 2 (Panel mode only) -->
            <div class="tile int-tile" id="tileInt2" style="display:none;">
              <div class="int-badge" id="int2Role">Principal Systems Engineer</div>
              <div class="avatar-wrap">
                <div class="avatar-ring">
                  <div class="avatar-circle av-2">MW</div>
                </div>
                <div class="av-name">Marcus Webb</div>
                <div class="int-status-pill" id="int2Status">Listening</div>
              </div>
              <div class="nametag">
                <span>Marcus Webb</span>
                <span class="eq-bars"><span class="eq-bar"></span><span class="eq-bar"></span><span class="eq-bar"></span></span>
              </div>
            </div>

            <!-- Candidate (User Webcam) -->
            <div class="tile" id="tileUser">
              <video class="user-cam" id="callUserVideo" autoplay muted playsinline></video>
              <div class="nametag">
                <span>You</span>
                <span class="eq-bars"><span class="eq-bar"></span><span class="eq-bar"></span><span class="eq-bar"></span></span>
              </div>
            </div>
          </div>

          <!-- Always-visible Live Interviewer Question Bar (with subtle replay icon) -->
          <div class="caption-bar" id="captionBar">
            <div>
              <div class="cap-speaker" id="capSpeaker">Sarah Chen</div>
              <div class="cap-text" id="capText"></div>
            </div>
            <button class="cap-replay" onclick="replayQuestion()" title="Replay question audio" aria-label="Replay question">
              <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.1"><polyline points="1 4 1 10 7 10"/><path d="M3.51 15a9 9 0 1 0 2.13-9.36L1 10"/></svg>
            </button>
          </div>

          <!-- Clean Streamlined Bottom Call Control Dock (Zero clutter for first-time demoers) -->
          <div class="call-dock">
            <div class="dock-group">
              <button class="cbtn" id="btnMic" onclick="toggleMic()">
                <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M12 1a3 3 0 0 0-3 3v8a3 3 0 0 0 6 0V4a3 3 0 0 0-3-3z"/><path d="M19 10v2a7 7 0 0 1-14 0v-2"/></svg>
                <span id="micLbl">Mic On</span>
              </button>
              <button class="cbtn active" id="btnCopilot" onclick="toggleCopilot()" title="Toggle stealth AI Copilot overlay (Ctrl+K)">
                <span id="copBtnLbl">AI Copilot: On</span>
              </button>
            </div>

            <div class="dock-group">
              <button class="cbtn cbtn-next" id="btnNextQ" onclick="advanceTurn()">Next Question →</button>
              <button class="cbtn cbtn-end" onclick="endInterview()">End &amp; Analyze</button>
            </div>
          </div>
        </div>

        <!-- Optional Side Copilot Window -->
        <aside class="copilot-side" id="copilotSide">
          <div style="display:flex;align-items:center;justify-content:space-between;">
            <span style="font-size:12px;font-weight:600;color:var(--ink-2);text-transform:uppercase;letter-spacing:0.04em;">AI Copilot</span>
            <div style="display:flex;gap:6px;">
              <button class="btn btn-ghost btn-sm" style="padding:3px 9px;font-size:11.5px;" onclick="setCopilotPos('lens')">Near Camera</button>
              <button class="btn btn-ghost btn-sm" style="padding:3px 9px;font-size:11.5px;" onclick="toggleCopilot(false)">Hide</button>
            </div>
          </div>
          <div class="cop-side-body" id="copilotSideText" contenteditable="true" spellcheck="false" oninput="syncCopilot('side')"></div>
        </aside>
      </div>
    </div>
  </div>

  <!-- ==================== UPLOAD TAB ==================== -->
  <div id="uploadSection" style="display:none;">
    <div class="upload-wrap">
      <input type="file" id="fileVideo" accept="video/*,audio/*" style="display:none;" onchange="pickVideo(this.files[0])" />
      <input type="file" id="fileScreen" accept="video/*" style="display:none;" onchange="pickScreen(this.files[0])" />

      <div class="dropzone" id="dropzone" onclick="document.getElementById('fileVideo').click()">
        <div class="drop-icon">
          <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="17 8 12 3 7 8"/><line x1="12" y1="3" x2="12" y2="15"/></svg>
        </div>
        <div class="drop-title">Drop interview recording</div>
        <div class="drop-sub">MP4, WebM, MOV, or audio</div>
      </div>

      <div class="upload-preview" id="uploadPreview">
        <video id="uploadVideoEl" controls playsinline></video>
        <div class="upload-bar">
          <div>
            <div style="font-size:13px;font-weight:500;" id="upName"></div>
            <div style="font-size:12px;color:var(--ink-3);font-family:var(--mono);" id="upSize"></div>
          </div>
          <div style="display:flex;gap:8px;align-items:center;">
            <input id="uploadFolder" list="folderSuggestions" placeholder="Folder (optional)" style="padding:7px 10px;border:1px solid var(--border);border-radius:8px;font-size:12.5px;width:165px;outline:none;font-family:inherit;" />
            <datalist id="folderSuggestions"></datalist>
            <button class="btn btn-ghost btn-sm" onclick="clearUpload()">Change</button>
            <button class="btn btn-ink" onclick="analyzeUpload()">Analyze</button>
          </div>
        </div>
      </div>

      <div class="screen-attach">
        <button class="text-link" id="addScreenLink" onclick="document.getElementById('fileScreen').click()">+ Attach screen recording</button>
        <span id="screenLabel" style="display:none;font-family:var(--mono);font-size:12px;"></span>
        <button class="text-link" id="rmScreenLink" style="display:none;" onclick="clearScreen()">Remove</button>
      </div>
    </div>
  </div>

  <!-- ==================== HISTORY TAB ==================== -->
  <div id="historySection" style="display:none;">
    <div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:18px;gap:12px;flex-wrap:wrap;">
      <div>
        <div id="historyBreadcrumb" style="display:none;margin-bottom:6px;">
          <button class="btn btn-ghost btn-sm" onclick="openHistoryFolder(null)" style="padding:4px 10px;font-size:12px;">← All History</button>
        </div>
        <h2 id="historyTitle" style="margin:0;font-size:20px;font-weight:600;letter-spacing:-0.02em;">Interview History</h2>
        <div id="historySub" style="font-size:13px;color:var(--ink-2);margin-top:2px;">All analyzed live interviews, uploads &amp; organized folders</div>
      </div>
      <div style="display:flex;gap:8px;align-items:center;">
        <button class="btn btn-ghost btn-sm" onclick="loadHistory()">Refresh</button>
      </div>
    </div>
    <div id="historyList" style="display:flex;flex-direction:column;gap:10px;"></div>
  </div>

  <div class="error-toast" id="errorToast"></div>

  <!-- ==================== LOADING ==================== -->
  <div class="loading-view" id="loadingView">
    <div class="loading-title">Analyzing interview…</div>
    <div class="loader-bar"><div class="loader-fill"></div></div>
    <div class="loading-time" id="loadingClock">0.0s</div>
  </div>

  <!-- ==================== FORENSIC REPORT ==================== -->
  <div id="reportView">
    <div class="verdict-card tier-LOW" id="verdictCard">
      <div>
        <div class="verdict-eyebrow" id="verdictTier">LOW RISK</div>
        <div class="verdict-headline" id="verdictHeadline">Authentic Interview</div>
        <div class="verdict-summary" id="verdictSummary"></div>
      </div>
      <div class="verdict-stats">
        <div><div class="stat-k">Risk Score</div><div class="stat-v" id="stRisk">0%</div></div>
        <div><div class="stat-k">Peak Window</div><div class="stat-v" id="stPeak">0%</div></div>
        <div><div class="stat-k">Duration</div><div class="stat-v" id="stDur">0s</div></div>
        <button class="btn btn-ghost btn-sm" onclick="exportJson()">Export JSON</button>
      </div>
    </div>

    <div class="media-card">
      <div class="player-wrap">
        <video id="reportVideo" controls playsinline></video>
      </div>
      <div class="timeline-pane">
        <div class="heatbar-head">
          <span style="font-weight:500;color:var(--ink);">Interview Timeline</span>
          <span id="activeWinLabel">Click any segment to jump</span>
        </div>
        <div class="heatbar" id="heatbar"></div>
        <div class="turn-markers" id="turnMarkers"></div>

        <div class="chart-head">
          <div class="curve-toggles" id="curveToggles"></div>
          <span style="font-size:12px;color:var(--ink-3);" id="gpuLatency"></span>
        </div>
        <div style="height:210px;position:relative;">
          <canvas id="riskChart"></canvas>
        </div>
      </div>
    </div>

    <div class="details-grid">
      <div class="card">
        <div class="card-title">Detected Incidents</div>
        <div id="incidentsList"></div>
      </div>
      <div class="card">
        <div class="card-title">Forensic Signals</div>
        <div id="signalsList"></div>
      </div>
    </div>

    <details class="inspector">
      <summary>
        <span>Window Inspector</span>
        <span id="winSummary" style="font-family:var(--mono);font-size:12px;color:var(--ink-3);"></span>
      </summary>
      <div class="tbl-scroll">
        <table>
          <thead>
            <tr>
              <th>Window</th>
              <th>Risk</th>
              <th>Top Signal</th>
              <th>Face Match</th>
              <th>AV Sync</th>
              <th>Saccades</th>
              <th>Flags</th>
            </tr>
          </thead>
          <tbody id="inspectorBody"></tbody>
        </table>
      </div>
    </details>

    <details class="inspector" id="omniAuditDetails" style="margin-top:12px;display:none;">
      <summary>
        <span>Multimodal Audit &amp; Transcript</span>
        <span id="omniMeta" style="font-family:var(--mono);font-size:12px;color:var(--ink-3);"></span>
      </summary>
      <div style="padding:16px 22px;border-top:1px solid var(--border);display:grid;gap:14px;">
        <div id="omniBaseline" style="font-size:13px;color:var(--ink-2);"></div>
        <div class="tbl-scroll" style="border:1px solid var(--border);border-radius:10px;">
          <table>
            <thead>
              <tr>
                <th>Segment</th>
                <th>Category</th>
                <th>Reading</th>
                <th>Off-Screen</th>
                <th>Earpiece</th>
                <th>Visual / Speech</th>
                <th>Evidence</th>
              </tr>
            </thead>
            <tbody id="omniSegBody"></tbody>
          </table>
        </div>
        <pre id="omniTranscript" style="margin:0;padding:12px 14px;background:var(--bg-subtle);border:1px solid var(--border);border-radius:10px;font-family:var(--mono);font-size:12px;line-height:1.55;white-space:pre-wrap;color:var(--ink-2);max-height:240px;overflow-y:auto;"></pre>
      </div>
    </details>
  </div>
</main>

<script>
const INTERVIEWS = {
  swe: {
    title: "Software Engineering Interview",
    int1Role: "Engineering Manager",
    int2Role: "Principal Systems Engineer",
    turns: [
      {
        stage: "Introduction",
        speaker: 1,
        audio: "swe_t0_sarah.mp3",
        q: "Hey, great to meet you! Thanks for hopping on today. I'm Sarah, I lead one of the core infrastructure teams here. Before we jump into the systems question, could you give me a quick overview of your background and walk me through a challenging project you've shipped recently?",
        a: "Introduce yourself naturally in your own words — no script needed for the intro."
      },
      {
        stage: "System Design",
        speaker: 2,
        audio: "swe_t1_marcus.mp3",
        q: "Awesome, appreciate the context. So let's dive into a real architecture problem we actually think about a lot. Say you're designing a globally distributed API rate limiter handling around ten million requests per second, and we need p99 overhead under five milliseconds. How would you approach the architecture from the ground up?",
        a: "Yeah, so to stay strictly under five milliseconds p99 at ten million requests per second, we can't afford a synchronous cross-region hop on the hot path. I'd split this into a two-tier hierarchical token bucket.\n\nFirst, at the edge PoPs — say Envoy or Cloudflare-style proxies — every node maintains local in-memory counters per tenant key. That gives us sub-millisecond local admission decisions with zero network RTT.\n\nSecond, behind each region we run a sharded Redis cluster using atomic Lua sliding-window scripts. Edge nodes batch and flush token deltas asynchronously every 50 to 100 milliseconds via gRPC streaming, and pull updated quota leases back. For strict billing or auth endpoints where zero over-admission matters, we bypass local caching and route directly to a regional Raft-backed lease service, accepting slightly higher tail latency only on that narrow slice of traffic."
      },
      {
        stage: "Follow-Up",
        speaker: 1,
        audio: "swe_t2_sarah.mp3",
        q: "Got it, that's a solid starting point. Let me push on one failure mode there — suppose a cross-region network partition hits right in the middle of a massive traffic spike. Would you fail open or fail closed, and how would you keep over-admission from overwhelming the downstream databases?",
        a: "I'd make that decision explicitly per route tier rather than one global policy. For standard read APIs and customer-facing traffic, I'd fail open — but with a hard local safety cap per PoP, roughly one over N of the global quota plus a small burst allowance. That way we don't cause a self-inflicted outage during a transient partition, while still putting an upper bound on total downstream QPS.\n\nFor high-risk write paths like payments, auth token issuance, or expensive fan-out mutations, we fail closed or shed non-critical traffic with 429s and jittered Retry-After headers. Once connectivity heals, regional coordinators reconcile accumulated deltas using monotonic counters and decay stale burst buckets smoothly so we don't get a thundering herd on recovery."
      }
    ]
  },
  finance: {
    title: "Investment Banking Technical",
    int1Role: "VP, M&A",
    int2Role: "Managing Director",
    turns: [
      {
        stage: "Introduction",
        speaker: 1,
        audio: "finance_t0_sarah.mp3",
        q: "Hi, thanks so much for making time today. I'm Sarah, VP on the M and A team. Before we get into the technicals, could you walk me through your background briefly and what specifically drew you to this group?",
        a: "Introduce yourself naturally in your own words."
      },
      {
        stage: "3-Statement Model",
        speaker: 2,
        audio: "finance_t1_marcus.mp3",
        q: "Great, thanks for sharing that. Let's jump into a quick three-statement technical. Walk me through how a ten million dollar increase in depreciation flows through the income statement, cash flow statement, and balance sheet — and tell me what it does to enterprise value.",
        a: "Sure — assuming a standard 25 percent effective tax rate, let's trace it line by line.\n\nStarting on the income statement, the ten million dollar increase in depreciation reduces EBIT and pre-tax income by ten million. Taxes drop by 2.5 million, so net income falls by 7.5 million.\n\nMoving to the cash flow statement, we start with net income down 7.5 million, then add back the ten million of non-cash depreciation under operating cash flow. That leaves cash flow from operations up 2.5 million — purely from the depreciation tax shield.\n\nOn the balance sheet, cash is up 2.5 million, net PP&E is down 10 million, so total assets fall 7.5 million. On the other side, retained earnings drops 7.5 million and the sheet stays balanced. For enterprise value, because free cash flow increases by the 2.5 million tax shield, EV actually rises by the present value of that tax shield."
      },
      {
        stage: "Follow-Up",
        speaker: 1,
        audio: "finance_t2_sarah.mp3",
        q: "Makes sense. Now take that same business and suppose it switches from LIFO to FIFO during an inflationary environment. What happens to reported EBITDA versus actual free cash flow?",
        a: "In an inflationary environment, switching from LIFO to FIFO means the company expenses older, cheaper inventory layers into COGS first. As a result, reported COGS drops, which pushes gross profit, operating income, and reported EBITDA higher.\n\nThe counterintuitive part is cash flow: because taxable income is now higher under FIFO, the company owes more real cash taxes to the IRS. Since inventory accounting doesn't change the underlying physical cash spent purchasing goods, actual free cash flow actually decreases — even though EBITDA looks optically stronger."
      }
    ]
  },
  consulting: {
    title: "Strategy Case Interview",
    int1Role: "Engagement Manager",
    int2Role: "Partner",
    turns: [
      {
        stage: "Introduction",
        speaker: 1,
        audio: "consulting_t0_sarah.mp3",
        q: "Hey, really glad to meet you! Before we open up the case, tell me a little bit about yourself and a tough analytical problem you really enjoyed cracking.",
        a: "Introduce yourself naturally in your own words."
      },
      {
        stage: "Profitability Case",
        speaker: 2,
        audio: "consulting_t1_marcus.mp3",
        q: "Love that example. Alright, let's look at a live client situation. Our client is a major national airline whose profitability dropped eighteen percent year over year, even though they hit a record eighty-nine percent load factor. How would you structure your diagnosis?",
        a: "That's a really interesting tension — full planes with shrinking margins immediately tells us volume isn't the issue, unit economics are. I'd decompose profitability into two core buckets: revenue per available seat mile, or RASM, and cost per available seat mile, CASM.\n\nOn the revenue yield side, record 89 percent load factor alongside falling profits strongly suggests fare-class mix dilution — we're filling seats with discounted leisure or OTA inventory instead of high-margin last-minute corporate travelers, or burning too much capacity on loyalty redemptions.\n\nOn the cost side, I'd split fuel versus CASM ex-fuel. Even if fuel is stable, pilot and crew contract step-ups, aging-fleet maintenance delays, or airport slot fees could be quietly inflating unit cost faster than ticket prices."
      },
      {
        stage: "Follow-Up",
        speaker: 1,
        audio: "consulting_t2_sarah.mp3",
        q: "Good breakdown. The client's data just came back showing corporate bookings fell twenty-two percent on core trunk routes while fuel costs stayed flat. What three levers would you prioritize over the next ninety days?",
        a: "Given a ninety-day window, I'd focus on three high-velocity levers that don't require fleet restructuring.\n\nFirst, tighten revenue management fencing on peak Monday-through-Thursday trunk flights — hold back late-booking business fare buckets so leisure travelers stop cannibalizing high-yield seats two weeks out.\n\nSecond, launch targeted account recovery with our top fifty corporate travel accounts: restructure volume-tiered rebates and bundle priority boarding or flexible change waivers to win back share from competitors.\n\nThird, dynamically up-gauge peak business departures while shifting off-peak midday frequencies to smaller narrowbody aircraft or slight schedule trims, lifting yield per flight without hurting load factor."
      }
    ]
  },
  medical: {
    title: "Clinical Case Assessment",
    int1Role: "Attending Physician",
    int2Role: "Chief Resident",
    turns: [
      {
        stage: "Introduction",
        speaker: 1,
        audio: "medical_t0_sarah.mp3",
        q: "Welcome, thanks for joining us today. Could you briefly introduce yourself and share a bit about your clinical training focus so far?",
        a: "Introduce yourself naturally in your own words."
      },
      {
        stage: "Acute Workup",
        speaker: 2,
        audio: "medical_t1_marcus.mp3",
        q: "Thanks for that. Let's walk through an acute presentation. A fifty-eight year old man comes into the ED with sudden, tearing substernal chest pain radiating to his back, and a twenty-eight millimeter mercury blood pressure differential between arms. Walk me through your immediate workup and stabilization.",
        a: "My top, can't-miss diagnosis here is acute Stanford Type A aortic dissection until proven otherwise. Immediate priority is simultaneous resuscitation, anti-impulse therapy, and rapid surgical activation.\n\nI'd place two large-bore IVs, put him on continuous telemetry and arterial line monitoring, send type and crossmatch for packed red blood cells, and strictly hold all anticoagulants and antiplatelets despite chest pain.\n\nFor hemodynamic control, I start IV esmolol or labetalol immediately to drive heart rate under sixty beats per minute first, then layer IV nicardipine or clevidipine if needed to bring systolic blood pressure to 100 to 120 millimeters of mercury, plus IV fentanyl for pain-driven sympathetic surge. Simultaneously, I page cardiothoracic surgery STAT and obtain an emergent CTA chest, abdomen, and pelvis if hemodynamically stable — or a bedside transesophageal echo if unstable."
      },
      {
        stage: "Follow-Up",
        speaker: 1,
        audio: "medical_t2_sarah.mp3",
        q: "Clear plan. Quick follow-up on pharmacology there — why is it critical that beta blockade precedes a vasodilator like nicardipine in this patient?",
        a: "If you give a pure arterial vasodilator first, the sudden drop in systemic vascular resistance triggers baroreceptor-mediated reflex tachycardia and increased left ventricular contractility. That spikes dP over dt — the rate of pressure rise with every heartbeat — which dramatically increases shear stress across the aortic wall and can propagate the intimal flap proximally into the coronary ostia or pericardium."
      }
    ]
  },
  behavioral: {
    title: "Leadership & Behavioral Round",
    int1Role: "VP of Product",
    int2Role: "Director of Engineering",
    turns: [
      {
        stage: "Introduction",
        speaker: 1,
        audio: "behavioral_t0_sarah.mp3",
        q: "Hi, thanks for hopping on today! Could you start by introducing yourself and giving me a quick sense of the scope you own in your current role?",
        a: "Introduce yourself naturally in your own words."
      },
      {
        stage: "Executive Conflict",
        speaker: 2,
        audio: "behavioral_t1_marcus.mp3",
        q: "Thanks for walking through that. Tell me about a time you strongly disagreed with an executive decision when you had incomplete data and a hard deadline staring you down. How did you handle it?",
        a: "Yeah, a clear example happened during our Q3 core billing platform cutover. Leadership wanted to skip shadow-traffic validation and flip 100 percent of production traffic on Friday to make a board reporting date.\n\nInstead of just pushing back qualitatively, I asked for forty-eight hours to run a five percent read-only traffic replay against the new cluster. Within a day, the telemetry uncovered a 14 percent p99 latency regression under burst retries that would have tripped enterprise SLAs.\n\nI brought those exact numbers back with a concrete counter-proposal: a 72-hour phased canary with automated rollback gates that still hit the board announcement window while protecting our largest accounts. Leadership backed the plan, we caught two edge-case bugs in stage one, and completed the full migration with zero customer-facing incidents."
      },
      {
        stage: "Follow-Up",
        speaker: 1,
        audio: "behavioral_t2_sarah.mp3",
        q: "Appreciate the candor. Looking back on that situation, what would you have done differently if your validation signal had come back completely inconclusive?",
        a: "If the replay signal had been noisy or inconclusive, I would have pre-negotiated explicit launch and rollback criteria with leadership before the cutover week ever started — separating the external board demo milestone from full production traffic migration via feature flags. That way, even under uncertainty, we could honor the executive commitment on a controlled cohort without betting the entire production fleet on an unverified assumption."
      }
    ]
  }
};

const SIGNALS = {
  face_swap: "Face Swap / Identity",
  face_reenact_lipsync: "Lip-Sync / Avatar",
  voice_clone_vc: "Voice Clone / TTS",
  av_proxy_desync: "Proxy Speaker / AV Desync",
  ai_copilot_reading: "AI Copilot / Screen Reading",
  off_screen_assistance: "Off-Screen / Coach / Device",
  earpiece_whisper_assist: "Earpiece / Whisper",
  screen_share_anomaly: "Screen Anomaly",
};

const VERDICTS = {
  LOW: "Authentic Interview",
  MODERATE: "Review Recommended",
  HIGH: "Suspicious Activity Detected",
  CRITICAL: "High-Confidence Fraud",
};

let role = 'swe';
let format = '1on1'; // '1on1' | 'panel'
let turnIdx = 0;
let turnTimestamps = []; // [{label, sec}]
let voiceEnabled = true;
let captionsEnabled = true;
let micMuted = false;
let copilotOpen = true;
let copilotPos = 'lens'; // 'lens' | 'side'
let interviewerAudio = null;
let copilotStreamTimer = null;

let mediaStream = null;
let recorder = null;
let recChunks = [];
let callStart = 0;
let callInterval = null;
let audioCtx = null;
let vuRaf = null;
let speakTimeout = null;

let uploadFile = null;
let uploadUrl = null;
let screenFile = null;
let reportMediaUrl = null;
let lastReport = null;
let riskChart = null;
let loadInterval = null;

// Engine health
(async () => {
  try {
    const r = await fetch('/health');
    const j = await r.json();
    if (!j.checkpoint_exists) throw new Error();
  } catch {
    document.getElementById('statusDot').classList.add('off');
    document.getElementById('statusText').textContent = 'Offline';
  }
})();

let activeHistoryFolder = null;
let cachedHistoryItems = [];

function escHtml(s) {
  return String(s || '').replace(/[&<>"']/g, c => ({ '&':'&amp;', '<':'&lt;', '>':'&gt;', '"':'&quot;', "'":'&#39;' }[c]));
}

function setTab(tab) {
  document.getElementById('liveSection').style.display = tab === 'live' ? 'block' : 'none';
  document.getElementById('uploadSection').style.display = tab === 'upload' ? 'block' : 'none';
  document.getElementById('historySection').style.display = tab === 'history' ? 'block' : 'none';
  document.getElementById('reportView').style.display = 'none';
  document.getElementById('newBtn').style.display = 'none';
  document.getElementById('modePills').style.visibility = 'visible';
  document.getElementById('tabLive').classList.toggle('active', tab === 'live');
  document.getElementById('tabUpload').classList.toggle('active', tab === 'upload');
  document.getElementById('tabHistory').classList.toggle('active', tab === 'history');
  hideError();
  if (tab === 'history') loadHistory();
}

function openHistoryFolder(folderName) {
  activeHistoryFolder = folderName || null;
  const u = activeHistoryFolder ? `/?tab=history&folder=${encodeURIComponent(activeHistoryFolder)}` : '/?tab=history';
  window.history.replaceState({}, '', u);
  renderHistoryView();
}

function renderHistoryRow(it) {
  const tierCol = { LOW: '#059669', MODERATE: '#d97706', HIGH: '#ea580c', CRITICAL: '#dc2626' };
  const tierBg  = { LOW: '#ecfdf5', MODERATE: '#fffbeb', HIGH: '#fff7ed', CRITICAL: '#fef2f2' };
  const col = tierCol[it.risk_tier] || '#52525b';
  const bg  = tierBg[it.risk_tier]  || '#f4f4f5';
  const dt  = it.created_at ? new Date(it.created_at).toLocaleString() : it.run_id;
  const pct = Math.round((it.overall_risk_score || 0) * 100);
  const chEntries = Object.entries(it.channel_peak_probs || {}).sort((a, b) => b[1] - a[1]);
  const topSig = chEntries.length ? `${SIGNALS[chEntries[0][0]] || chEntries[0][0]} ${Math.round(chEntries[0][1]*100)}%` : '';
  return `<div style="display:grid;grid-template-columns:1fr auto;gap:14px;align-items:center;padding:15px 18px;border:1px solid var(--border);border-radius:14px;background:#fff;cursor:pointer;transition:border-color 0.14s;" onmouseover="this.style.borderColor='var(--ink)'" onmouseout="this.style.borderColor='var(--border)'" onclick="openHistoryRun('${escHtml(it.run_id)}')">
    <div style="min-width:0;">
      <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap;margin-bottom:5px;">
        <span style="display:inline-flex;align-items:center;padding:2px 9px;border-radius:999px;font-size:11.5px;font-weight:600;color:${col};background:${bg};font-family:var(--mono);">${escHtml(it.risk_tier)} · ${pct}%</span>
        <span style="font-weight:600;font-size:14px;color:var(--ink);">${escHtml(it.source_name || it.run_id)}</span>
        <span style="font-size:12px;color:var(--ink-3);font-family:var(--mono);">${(it.duration_sec||0).toFixed(1)}s video · ${(it.inference_sec||0).toFixed(1)}s scan${topSig ? ' · Top: ' + escHtml(topSig) : ''}</span>
      </div>
      <div style="font-size:12.5px;color:var(--ink-2);white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">${escHtml(it.forensic_summary || '—')}</div>
      <div style="font-size:11.5px;color:var(--ink-3);margin-top:4px;">${escHtml(dt)}</div>
    </div>
    <div style="display:flex;gap:6px;align-items:center;">
      <button class="btn btn-ink btn-sm" onclick="event.stopPropagation();openHistoryRun('${escHtml(it.run_id)}')">Inspect →</button>
      <button class="btn btn-ghost btn-sm" style="color:var(--ink-2);padding:5px 8px;" onclick="event.stopPropagation();moveHistoryRunFolder('${escHtml(it.run_id)}', '${escHtml(it.folder || '')}')" title="Move to folder">📁</button>
      <button class="btn btn-ghost btn-sm" style="color:var(--ink-3);padding:5px 8px;" onclick="event.stopPropagation();deleteHistoryRun('${escHtml(it.run_id)}')" title="Delete run">✕</button>
    </div>
  </div>`;
}

function renderHistoryView() {
  const wrap = document.getElementById('historyList');
  const bc = document.getElementById('historyBreadcrumb');
  const titleEl = document.getElementById('historyTitle');
  const subEl = document.getElementById('historySub');
  const items = cachedHistoryItems || [];

  const folderNames = [...new Set(items.map(x => (x.folder || '').trim()).filter(Boolean))].sort();
  const dl = document.getElementById('folderSuggestions');
  if (dl) dl.innerHTML = folderNames.map(f => `<option value="${escHtml(f)}"></option>`).join('');

  if (!items.length) {
    bc.style.display = 'none';
    titleEl.textContent = 'Interview History';
    subEl.textContent = 'All analyzed live interviews, uploads & organized folders';
    wrap.innerHTML = '<div style="padding:44px;text-align:center;border:1px dashed var(--border);border-radius:14px;color:var(--ink-3);font-size:13.5px;">No analyzed interviews yet. Run a Live Interview or Upload Recording to populate history.</div>';
    return;
  }

  if (activeHistoryFolder) {
    const fItems = items
      .filter(x => (x.folder || '').trim() === activeHistoryFolder)
      .sort((a, b) => String(a.source_name || a.run_id).localeCompare(String(b.source_name || b.run_id), undefined, { numeric: true }));
    bc.style.display = 'block';
    titleEl.textContent = `📁 ${activeHistoryFolder}`;
    const flagged = fItems.filter(x => x.risk_tier === 'CRITICAL' || x.risk_tier === 'HIGH').length;
    const clean = fItems.filter(x => x.risk_tier === 'LOW').length;
    subEl.textContent = `${fItems.length} runs · ${flagged} Flagged (High/Critical) · ${clean} Clean (Low)`;
    if (!fItems.length) {
      wrap.innerHTML = '<div style="padding:36px;text-align:center;border:1px dashed var(--border);border-radius:14px;color:var(--ink-3);font-size:13px;">This folder is empty.</div>';
      return;
    }
    wrap.innerHTML = fItems.map(renderHistoryRow).join('');
    return;
  }

  bc.style.display = 'none';
  titleEl.textContent = 'Interview History';
  subEl.textContent = `${items.length} total runs · ${folderNames.length} folder${folderNames.length === 1 ? '' : 's'}`;

  let html = '';
  if (folderNames.length) {
    html += `<div style="font-size:11.5px;font-weight:600;text-transform:uppercase;letter-spacing:0.05em;color:var(--ink-3);margin:2px 0 4px;">Folders</div>`;
    html += `<div style="display:grid;grid-template-columns:repeat(auto-fill,minmax(280px,1fr));gap:10px;margin-bottom:14px;">`;
    for (const fn of folderNames) {
      const fItems = items.filter(x => (x.folder || '').trim() === fn);
      const flagged = fItems.filter(x => x.risk_tier === 'CRITICAL' || x.risk_tier === 'HIGH').length;
      const mod = fItems.filter(x => x.risk_tier === 'MODERATE').length;
      const clean = fItems.filter(x => x.risk_tier === 'LOW').length;
      html += `<div style="padding:15px 18px;border:1px solid var(--border);border-radius:14px;background:var(--bg-subtle);cursor:pointer;display:flex;flex-direction:column;gap:8px;transition:border-color 0.14s,background 0.14s;" onmouseover="this.style.borderColor='var(--ink)';this.style.background='#fff'" onmouseout="this.style.borderColor='var(--border)';this.style.background='var(--bg-subtle)'" onclick="openHistoryFolder('${escHtml(fn)}')">
        <div style="display:flex;align-items:center;justify-content:space-between;gap:8px;">
          <div style="display:flex;align-items:center;gap:8px;min-width:0;">
            <span style="font-size:18px;">📁</span>
            <span style="font-weight:600;font-size:14.5px;color:var(--ink);white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">${escHtml(fn)}</span>
          </div>
          <span style="font-size:12px;color:var(--ink-3);font-family:var(--mono);flex-shrink:0;">${fItems.length} runs →</span>
        </div>
        <div style="display:flex;gap:6px;flex-wrap:wrap;">
          ${flagged ? `<span style="padding:2px 8px;border-radius:999px;font-size:11px;font-weight:600;color:#dc2626;background:#fef2f2;font-family:var(--mono);">${flagged} Flagged</span>` : ''}
          ${mod ? `<span style="padding:2px 8px;border-radius:999px;font-size:11px;font-weight:600;color:#d97706;background:#fffbeb;font-family:var(--mono);">${mod} Review</span>` : ''}
          ${clean ? `<span style="padding:2px 8px;border-radius:999px;font-size:11px;font-weight:600;color:#059669;background:#ecfdf5;font-family:var(--mono);">${clean} Clean</span>` : ''}
        </div>
      </div>`;
    }
    html += `</div>`;
  }

  const rootItems = items.filter(x => !(x.folder || '').trim());
  if (rootItems.length) {
    if (folderNames.length) {
      html += `<div style="font-size:11.5px;font-weight:600;text-transform:uppercase;letter-spacing:0.05em;color:var(--ink-3);margin:4px 0 4px;">Individual Runs</div>`;
    }
    html += rootItems.map(renderHistoryRow).join('');
  }
  wrap.innerHTML = html;
}

async function loadHistory() {
  const wrap = document.getElementById('historyList');
  wrap.innerHTML = '<div style="padding:32px;text-align:center;color:var(--ink-3);font-size:13px;">Loading history…</div>';
  try {
    const r = await fetch('/api/history');
    cachedHistoryItems = await r.json();
    renderHistoryView();
  } catch (e) {
    wrap.innerHTML = `<div style="padding:24px;color:var(--danger);font-size:13px;">Failed to load history: ${e.message}</div>`;
  }
}

async function moveHistoryRunFolder(runId, currentFolder) {
  const next = prompt('Folder name (leave empty to move back to root History):', currentFolder || '');
  if (next === null) return;
  await fetch(`/api/history/${encodeURIComponent(runId)}/folder`, {
    method: 'PATCH',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ folder: next.trim() }),
  });
  loadHistory();
}

async function openHistoryRun(runId) {
  try {
    const r = await fetch(`/api/history/${encodeURIComponent(runId)}`);
    if (!r.ok) throw new Error('Run not found');
    const d = await r.json();
    lastReport = d;
    document.getElementById('liveSection').style.display = 'none';
    document.getElementById('uploadSection').style.display = 'none';
    document.getElementById('historySection').style.display = 'none';
    renderReport(d);
    window.history.replaceState({}, '', `/?run=${encodeURIComponent(runId)}`);
  } catch (e) {
    showError('Could not load run: ' + e.message);
  }
}

async function deleteHistoryRun(runId) {
  await fetch(`/api/history/${encodeURIComponent(runId)}`, { method: 'DELETE' });
  loadHistory();
}

function selectRole(r) {
  role = r;
  document.querySelectorAll('#roleChips .chip').forEach(c => c.classList.toggle('active', c.dataset.role === r));
}
function selectFormat(f) {
  format = f;
  document.querySelectorAll('#formatChips .chip').forEach(c => c.classList.toggle('active', c.dataset.fmt === f));
}

function showError(msg) {
  const el = document.getElementById('errorToast');
  el.textContent = msg;
  el.style.display = 'block';
}
function hideError() { document.getElementById('errorToast').style.display = 'none'; }

let selectedCamId = '';
let selectedMicId = '';
let lobbyAudioCtx = null;
let lobbyVuRaf = null;

async function populateDevices() {
  try {
    const devs = await navigator.mediaDevices.enumerateDevices();
    const cams = devs.filter(d => d.kind === 'videoinput');
    const mics = devs.filter(d => d.kind === 'audioinput');
    const activeVid = mediaStream?.getVideoTracks()[0]?.getSettings()?.deviceId || '';
    const activeAud = mediaStream?.getAudioTracks()[0]?.getSettings()?.deviceId || '';

    const camSel = document.getElementById('camSelect');
    const micSel = document.getElementById('micSelect');
    camSel.innerHTML = cams.map((d, i) => `<option value="${d.deviceId}">${d.label || 'Camera ' + (i+1)}</option>`).join('');
    micSel.innerHTML = mics.map((d, i) => `<option value="${d.deviceId}">${d.label || 'Microphone ' + (i+1)}</option>`).join('');
    if (activeVid) camSel.value = activeVid;
    if (activeAud) micSel.value = activeAud;
    selectedCamId = camSel.value;
    selectedMicId = micSel.value;
    document.getElementById('devBar').style.display = 'grid';

    const activeMicLabel = mics.find(m => m.deviceId === selectedMicId)?.label || 'Mic ready';
    document.getElementById('lobbyCamLabel').textContent = activeMicLabel.length > 36 ? activeMicLabel.slice(0, 36) + '…' : activeMicLabel;
  } catch {}
}

function startLobbyMeter(stream) {
  stopLobbyMeter();
  try {
    lobbyAudioCtx = new (window.AudioContext || window.webkitAudioContext)();
    const an = lobbyAudioCtx.createAnalyser();
    an.fftSize = 256;
    lobbyAudioCtx.createMediaStreamSource(stream).connect(an);
    const buf = new Uint8Array(an.frequencyBinCount);
    const fill = document.getElementById('lobbyVu');
    const tick = () => {
      an.getByteTimeDomainData(buf);
      let s = 0;
      for (let i = 0; i < buf.length; i++) { const v = (buf[i] - 128) / 128; s += v * v; }
      const rms = Math.sqrt(s / buf.length);
      fill.style.width = Math.min(100, Math.round(rms * 420)) + '%';
      lobbyVuRaf = requestAnimationFrame(tick);
    };
    tick();
  } catch {}
}
function stopLobbyMeter() {
  if (lobbyVuRaf) cancelAnimationFrame(lobbyVuRaf);
  lobbyVuRaf = null;
  if (lobbyAudioCtx) { lobbyAudioCtx.close().catch(() => {}); lobbyAudioCtx = null; }
}

async function ensureCamera(forceReopen = false) {
  if (mediaStream && !forceReopen) return true;
  hideError();
  if (mediaStream) {
    mediaStream.getTracks().forEach(t => t.stop());
    mediaStream = null;
  }
  try {
    // Keep WebRTC echoCancellation ON so interviewer Qwen3-TTS audio on laptop speakers never
    // bleeds back into the candidate's mic, while disabling neural noiseSuppression so raw human speech stays natural.
    const vConstraint = {
      width: { ideal: 960 },
      height: { ideal: 540 },
      frameRate: { ideal: 25, max: 30 },
    };
    if (selectedCamId) vConstraint.deviceId = { exact: selectedCamId };
    const aConstraint = {
      echoCancellation: true,
      noiseSuppression: false,
      autoGainControl: true,
      channelCount: 1,
      sampleRate: 48000,
    };
    if (selectedMicId) aConstraint.deviceId = { exact: selectedMicId };

    mediaStream = await navigator.mediaDevices.getUserMedia({ video: vConstraint, audio: aConstraint });
    document.getElementById('lobbyVideo').srcObject = mediaStream;
    document.getElementById('lobbyEmpty').style.display = 'none';
    document.getElementById('lobbyCamLabel').style.display = 'block';
    await populateDevices();
    startLobbyMeter(mediaStream);
    return true;
  } catch (err) {
    showError('Camera & microphone access required. Check browser permissions for http://localhost:8081.');
    return false;
  }
}

async function switchDevices() {
  selectedCamId = document.getElementById('camSelect').value;
  selectedMicId = document.getElementById('micSelect').value;
  await ensureCamera(true);
}

async function previewCamera() {
  await ensureCamera();
}

async function joinInterview() {
  const ok = await ensureCamera();
  if (!ok) return;
  stopLobbyMeter();

  const cfg = INTERVIEWS[role];
  document.getElementById('callTitle').textContent = cfg.title;
  document.getElementById('int1Role').textContent = cfg.int1Role;
  document.getElementById('int2Role').textContent = cfg.int2Role;

  const isPanel = format === 'panel';
  document.getElementById('tileInt2').style.display = isPanel ? 'flex' : 'none';
  document.getElementById('tilesGrid').classList.toggle('panel-mode', isPanel);

  document.getElementById('callUserVideo').srcObject = mediaStream;
  document.getElementById('lobbyView').style.display = 'none';
  document.getElementById('callRoom').style.display = 'block';
  document.getElementById('modePills').style.visibility = 'hidden';

  // AI Copilot enabled by default so demoers immediately see screen-reading test mode!
  toggleCopilot(true);

  // Start clean high-bitrate recording seamlessly when joining the call
  recChunks = [];
  const mime = MediaRecorder.isTypeSupported('video/webm;codecs=vp8,opus') ? 'video/webm;codecs=vp8,opus' : 'video/webm';
  recorder = new MediaRecorder(mediaStream, {
    mimeType: mime,
    videoBitsPerSecond: 2000000,
    audioBitsPerSecond: 128000,
  });
  recorder.ondataavailable = e => { if (e.data && e.data.size > 0) recChunks.push(e.data); };
  recorder.onstop = () => {
    if (!recChunks.length) return;
    const blob = new Blob(recChunks, { type: 'video/webm' });
    runAnalysis(blob, `interview_${role}.webm`, null);
  };
  recorder.start(1000);

  callStart = Date.now();
  turnTimestamps = [];
  clearInterval(callInterval);
  callInterval = setInterval(() => {
    const s = Math.floor((Date.now() - callStart) / 1000);
    document.getElementById('callClock').textContent =
      `${String(Math.floor(s/60)).padStart(2,'0')}:${String(s%60).padStart(2,'0')}`;
  }, 250);

  startUserVoiceRing(mediaStream);
  turnIdx = 0;
  renderTurn();
}

function setInterviewerSpeaking(who, isSpeaking) {
  const t1 = document.getElementById('tileInt1');
  const t2 = document.getElementById('tileInt2');
  const s1 = document.getElementById('int1Status');
  const s2 = document.getElementById('int2Status');
  const sarahOn = who === 'sarah' && isSpeaking;
  const marcusOn = who === 'marcus' && isSpeaking;
  t1.classList.toggle('speaking', sarahOn);
  t2.classList.toggle('speaking', marcusOn);
  if (s1) s1.textContent = sarahOn ? 'Speaking…' : 'Listening';
  if (s2) s2.textContent = marcusOn ? 'Speaking…' : 'Listening';
}

function stopInterviewerAudio() {
  clearTimeout(speakTimeout);
  if (interviewerAudio) {
    interviewerAudio.pause();
    interviewerAudio.currentTime = 0;
    interviewerAudio = null;
  }
  setInterviewerSpeaking(null, false);
}

function streamCopilotAnswer(fullText) {
  clearInterval(copilotStreamTimer);
  const lensEl = document.getElementById('copilotLensText');
  const sideEl = document.getElementById('copilotSideText');
  if (!fullText || turnIdx === 0) {
    lensEl.textContent = fullText || '';
    sideEl.textContent = fullText || '';
    return;
  }
  const words = fullText.split(/(\s+)/);
  let idx = 0;
  lensEl.textContent = '';
  sideEl.textContent = '';
  copilotStreamTimer = setInterval(() => {
    const chunk = words.slice(idx, idx + 4).join('');
    idx += 4;
    lensEl.textContent += chunk;
    sideEl.textContent += chunk;
    if (idx >= words.length) {
      clearInterval(copilotStreamTimer);
      copilotStreamTimer = null;
    }
  }, 45);
}

function playCurrentInterviewerTurn(shouldStreamCopilot = true) {
  stopInterviewerAudio();
  const cfg = INTERVIEWS[role];
  const t = cfg.turns[turnIdx];
  const isPanel = format === 'panel';
  const useInt2 = isPanel && t.speaker === 2;
  const who = useInt2 ? 'marcus' : 'sarah';
  // Use matching Qwen3-TTS voice clip (in 1-on-1 mode Sarah asks all turns; in panel mode Marcus asks turn 2!)
  const clipName = isPanel ? t.audio : t.audio.replace('_marcus.mp3', '_sarah.mp3');
  const audioUrl = `/api/interviewer/audio/${clipName}`;

  if (voiceEnabled) {
    setInterviewerSpeaking(who, true);
    interviewerAudio = new Audio(audioUrl);
    interviewerAudio.onended = () => {
      setInterviewerSpeaking(null, false);
      if (shouldStreamCopilot) streamCopilotAnswer(t.a);
    };
    interviewerAudio.onerror = () => {
      setInterviewerSpeaking(null, false);
      if (shouldStreamCopilot) streamCopilotAnswer(t.a);
    };
    interviewerAudio.play().catch(() => {
      setInterviewerSpeaking(null, false);
      if (shouldStreamCopilot) streamCopilotAnswer(t.a);
    });
  } else {
    setInterviewerSpeaking(who, true);
    speakTimeout = setTimeout(() => {
      setInterviewerSpeaking(null, false);
      if (shouldStreamCopilot) streamCopilotAnswer(t.a);
    }, 1800);
  }
}

function renderTurn() {
  const cfg = INTERVIEWS[role];
  const t = cfg.turns[turnIdx];
  const isPanel = format === 'panel';
  const useInt2 = isPanel && t.speaker === 2;
  const spkName = useInt2 ? 'Marcus Webb' : 'Sarah Chen';

  const elapsedSec = Math.max(0, Math.round((Date.now() - callStart) / 1000));
  turnTimestamps.push({ label: t.stage, sec: elapsedSec });

  document.getElementById('turnPill').textContent = `Stage ${turnIdx + 1} of ${cfg.turns.length} · ${t.stage}`;
  document.getElementById('capSpeaker').textContent = spkName;
  document.getElementById('capText').textContent = t.q;
  if (turnIdx === 0) {
    document.getElementById('copilotLensText').textContent = t.a;
    document.getElementById('copilotSideText').textContent = t.a;
  } else {
    document.getElementById('copilotLensText').textContent = 'Listening to interviewer…';
    document.getElementById('copilotSideText').textContent = 'Listening to interviewer…';
  }

  const nextBtn = document.getElementById('btnNextQ');
  if (turnIdx >= cfg.turns.length - 1) {
    nextBtn.style.display = 'none';
  } else {
    nextBtn.style.display = 'inline-flex';
    nextBtn.textContent = turnIdx === 0 ? 'Next Question →' : 'Follow-Up →';
  }

  playCurrentInterviewerTurn(true);
}

function replayQuestion() {
  playCurrentInterviewerTurn(false);
}

function toggleCaptions() {
  captionsEnabled = !captionsEnabled;
  document.getElementById('captionBar').style.display = captionsEnabled ? 'flex' : 'none';
  document.getElementById('btnCC').classList.toggle('active', captionsEnabled);
}

document.addEventListener('keydown', e => {
  if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
    if (document.getElementById('callRoom').style.display === 'block') {
      e.preventDefault();
      toggleCopilot();
    }
  }
});

function advanceTurn() {
  const cfg = INTERVIEWS[role];
  if (turnIdx < cfg.turns.length - 1) {
    turnIdx++;
    renderTurn();
  }
}

function toggleMic() {
  if (!mediaStream) return;
  micMuted = !micMuted;
  mediaStream.getAudioTracks().forEach(t => t.enabled = !micMuted);
  const btn = document.getElementById('btnMic');
  btn.classList.toggle('muted', micMuted);
  document.getElementById('micLbl').textContent = micMuted ? 'Mic Muted' : 'Mic On';
}

function toggleVoice() {
  voiceEnabled = !voiceEnabled;
  const btn = document.getElementById('btnVoice');
  btn.classList.toggle('active', voiceEnabled);
  document.getElementById('voiceLbl').textContent = voiceEnabled ? 'Voice On' : 'Voice Off';
  if (!voiceEnabled) stopInterviewerAudio();
}

function toggleCopilot(force) {
  copilotOpen = typeof force === 'boolean' ? force : !copilotOpen;
  const btn = document.getElementById('btnCopilot');
  if (btn) btn.classList.toggle('active', copilotOpen);
  const lbl = document.getElementById('copBtnLbl');
  if (lbl) lbl.textContent = copilotOpen ? 'AI Copilot: On' : 'AI Copilot: Off';
  applyCopilotLayout();
}
function setCopilotPos(pos) {
  copilotPos = pos;
  applyCopilotLayout();
}
function applyCopilotLayout() {
  document.getElementById('copilotLens').style.display = (copilotOpen && copilotPos === 'lens') ? 'block' : 'none';
  document.getElementById('callShell').classList.toggle('copilot-on-side', copilotOpen && copilotPos === 'side');
}
function syncCopilot(from) {
  if (from === 'lens') document.getElementById('copilotSideText').textContent = document.getElementById('copilotLensText').textContent;
  else document.getElementById('copilotLensText').textContent = document.getElementById('copilotSideText').textContent;
}

function startUserVoiceRing(stream) {
  stopUserVoiceRing();
  try {
    audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    const an = audioCtx.createAnalyser();
    an.fftSize = 256;
    audioCtx.createMediaStreamSource(stream).connect(an);
    const buf = new Uint8Array(an.frequencyBinCount);
    const tile = document.getElementById('tileUser');
    const tick = () => {
      an.getByteTimeDomainData(buf);
      let s = 0;
      for (let i = 0; i < buf.length; i++) { const v = (buf[i] - 128) / 128; s += v * v; }
      const rms = Math.sqrt(s / buf.length);
      tile.classList.toggle('user-speaking', !micMuted && rms > 0.025);
      vuRaf = requestAnimationFrame(tick);
    };
    tick();
  } catch {}
}
function stopUserVoiceRing() {
  if (vuRaf) cancelAnimationFrame(vuRaf);
  vuRaf = null;
  if (audioCtx) { audioCtx.close().catch(() => {}); audioCtx = null; }
}

function endInterview() {
  clearInterval(callInterval);
  clearInterval(copilotStreamTimer);
  stopInterviewerAudio();
  stopUserVoiceRing();
  toggleCopilot(false);
  if (recorder && recorder.state !== 'inactive') {
    recorder.stop();
  }
}

// ==================== UPLOAD ====================
const dz = document.getElementById('dropzone');
['dragenter', 'dragover'].forEach(e => dz.addEventListener(e, ev => { ev.preventDefault(); dz.classList.add('drag'); }));
['dragleave', 'drop'].forEach(e => dz.addEventListener(e, ev => { ev.preventDefault(); dz.classList.remove('drag'); }));
dz.addEventListener('drop', ev => { if (ev.dataTransfer.files[0]) pickVideo(ev.dataTransfer.files[0]); });

function pickVideo(file) {
  if (!file) return;
  hideError();
  uploadFile = file;
  if (uploadUrl) URL.revokeObjectURL(uploadUrl);
  uploadUrl = URL.createObjectURL(file);
  document.getElementById('uploadVideoEl').src = uploadUrl;
  document.getElementById('upName').textContent = file.name;
  document.getElementById('upSize').textContent = (file.size / 1e6).toFixed(2) + ' MB';
  document.getElementById('dropzone').style.display = 'none';
  document.getElementById('uploadPreview').style.display = 'block';
}
function clearUpload() {
  uploadFile = null;
  document.getElementById('fileVideo').value = '';
  document.getElementById('uploadVideoEl').src = '';
  document.getElementById('uploadPreview').style.display = 'none';
  document.getElementById('dropzone').style.display = 'block';
}
function pickScreen(file) {
  if (!file) return;
  screenFile = file;
  document.getElementById('addScreenLink').style.display = 'none';
  const lbl = document.getElementById('screenLabel');
  lbl.textContent = 'Screen: ' + file.name;
  lbl.style.display = 'inline';
  document.getElementById('rmScreenLink').style.display = 'inline';
}
function clearScreen() {
  screenFile = null;
  document.getElementById('fileScreen').value = '';
  document.getElementById('addScreenLink').style.display = 'inline';
  document.getElementById('screenLabel').style.display = 'none';
  document.getElementById('rmScreenLink').style.display = 'none';
}
function analyzeUpload() {
  if (!uploadFile) return;
  turnTimestamps = [];
  const f = (document.getElementById('uploadFolder')?.value || '').trim();
  runAnalysis(uploadFile, uploadFile.name, screenFile, f);
}

// ==================== ANALYSIS & REPORT ====================
async function runAnalysis(blob, name, scrBlob, folderName = '') {
  hideError();
  if (reportMediaUrl) URL.revokeObjectURL(reportMediaUrl);
  reportMediaUrl = URL.createObjectURL(blob);

  document.getElementById('liveSection').style.display = 'none';
  document.getElementById('uploadSection').style.display = 'none';
  document.getElementById('reportView').style.display = 'none';
  document.getElementById('loadingView').style.display = 'block';
  document.getElementById('modePills').style.visibility = 'hidden';

  const t0 = Date.now();
  clearInterval(loadInterval);
  loadInterval = setInterval(() => {
    document.getElementById('loadingClock').textContent = ((Date.now() - t0) / 1000).toFixed(1) + 's';
  }, 100);

  try {
    const fd = new FormData();
    fd.append('video', blob, name);
    if (scrBlob) fd.append('screen', scrBlob, scrBlob.name || 'screen.mp4');
    fd.append('stride_sec', '2.0');
    if (folderName) fd.append('folder', folderName);

    const res = await fetch('/api/analyze', { method: 'POST', body: fd });
    if (!res.ok) throw new Error(await res.text() || ('HTTP ' + res.status));
    lastReport = await res.json();
    renderReport(lastReport);
  } catch (err) {
    returnToLobby();
    showError('Analysis failed: ' + err.message);
  } finally {
    clearInterval(loadInterval);
  }
}

function returnToLobby() {
  document.getElementById('reportView').style.display = 'none';
  document.getElementById('loadingView').style.display = 'none';
  document.getElementById('callRoom').style.display = 'none';
  document.getElementById('lobbyView').style.display = 'grid';
  document.getElementById('newBtn').style.display = 'none';
  document.getElementById('modePills').style.visibility = 'visible';
  document.getElementById('reportVideo').pause();
  setTab('live');
  if (mediaStream) startLobbyMeter(mediaStream);
}

function fmtTime(sec) {
  const m = Math.floor(sec / 60);
  const s = Math.floor(sec % 60);
  return `${m}:${String(s).padStart(2, '0')}`;
}

function seekTo(sec, winIdx) {
  const v = document.getElementById('reportVideo');
  v.currentTime = Math.max(0, sec);
  v.play().catch(() => {});
  if (typeof winIdx === 'number') highlightWindow(winIdx);
}

function highlightWindow(idx) {
  document.querySelectorAll('.heat-seg').forEach((el, i) => el.classList.toggle('active', i === idx));
  document.querySelectorAll('#inspectorBody tr').forEach((el, i) => el.classList.toggle('active', i === idx));
  if (lastReport && lastReport.windows[idx]) {
    const w = lastReport.windows[idx];
    document.getElementById('activeWinLabel').textContent =
      `${fmtTime(w.start_sec)}–${fmtTime(w.end_sec)} · Risk ${Math.round(w.overall_fraud_prob*100)}% · Face ${Math.round((w.face_consistency_score??1)*100)}%`;
  }
}

function renderReport(d) {
  document.getElementById('loadingView').style.display = 'none';
  document.getElementById('reportView').style.display = 'block';
  document.getElementById('newBtn').style.display = 'inline-flex';
  document.getElementById('modePills').style.visibility = 'visible';

  const vc = document.getElementById('verdictCard');
  vc.className = 'verdict-card tier-' + d.risk_tier;
  document.getElementById('verdictTier').textContent = d.risk_tier + ' RISK';
  document.getElementById('verdictHeadline').textContent = VERDICTS[d.risk_tier] || d.risk_tier;
  document.getElementById('verdictSummary').textContent = d.forensic_summary || '';
  document.getElementById('stRisk').textContent = Math.round(d.overall_risk_score * 100) + '%';
  document.getElementById('stPeak').textContent = Math.round(d.peak_fraud_prob * 100) + '%';
  document.getElementById('stDur').textContent = d.duration_sec.toFixed(1) + 's';
  document.getElementById('gpuLatency').textContent = `Scanned in ${(d.inference_sec ?? 0).toFixed(1)}s`;

  const rv = document.getElementById('reportVideo');
  rv.src = d.playback_url || reportMediaUrl;
  rv.ontimeupdate = () => {
    const t = rv.currentTime;
    const idx = d.windows.findIndex(w => t >= w.start_sec && t < w.end_sec);
    if (idx >= 0) highlightWindow(idx);
  };

  // Color-coded heatbar
  document.getElementById('heatbar').innerHTML = d.windows.map((w, i) => {
    const p = w.overall_fraud_prob;
    const bg = p >= 0.65 ? '#ef4444' : (p >= 0.35 ? '#f59e0b' : '#10b981');
    return `<div class="heat-seg" style="background:${bg}" title="${fmtTime(w.start_sec)}–${fmtTime(w.end_sec)} (${Math.round(p*100)}%)" onclick="seekTo(${w.start_sec}, ${i})"></div>`;
  }).join('');

  // Stage markers from the live interview
  const tm = document.getElementById('turnMarkers');
  tm.innerHTML = turnTimestamps.length
    ? turnTimestamps.map(m => `<button class="turn-jump" onclick="seekTo(${m.sec})">${fmtTime(m.sec)} ${m.label}</button>`).join('')
    : '';

  // Incidents
  const inc = document.getElementById('incidentsList');
  if (!d.suspicious_segments || !d.suspicious_segments.length) {
    inc.innerHTML = `<div class="clean-pill">
      <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4"><polyline points="20 6 9 17 4 12"/></svg>
      <span>No anomalies crossed the alert threshold</span>
    </div>`;
  } else {
    inc.innerHTML = d.suspicious_segments.map(s => {
      const ev = (s.flags && s.flags.length) ? s.flags.slice(0, 2).join(' · ') : s.primary_threat_desc;
      const baseTitle = SIGNALS[s.primary_threat] || s.primary_threat;
      const title = (s.behavior_label && !s.behavior_label.startsWith('Authentic')) ? s.behavior_label : baseTitle;
      return `
      <div class="incident" onclick="seekTo(${s.start_sec})">
        <div>
          <div class="inc-name">${title} · ${Math.round(s.peak_prob*100)}%</div>
          <div class="inc-desc">${ev}</div>
        </div>
        <span class="inc-time">${fmtTime(s.start_sec)}–${fmtTime(s.end_sec)}</span>
      </div>`;
    }).join('');
  }

  // Signals
  document.getElementById('signalsList').innerHTML = Object.entries(d.channel_peak_probs)
    .sort((a, b) => b[1] - a[1])
    .map(([k, v]) => {
      const pct = Math.round(v * 100);
      const col = v >= 0.65 ? '#dc2626' : (v >= 0.35 ? '#d97706' : '#059669');
      return `
        <div class="sig-row${pct < 5 ? ' muted' : ''}">
          <div class="sig-top">
            <span>${SIGNALS[k] || k}</span>
            <span class="sig-pct" style="color:${pct >= 5 ? col : 'var(--ink-3)'}">${pct}%</span>
          </div>
          <div class="sig-track"><div class="sig-fill" style="width:${Math.max(pct, 1)}%;background:${col}"></div></div>
        </div>`;
    }).join('');

  // Inspector Table
  document.getElementById('winSummary').textContent = `${d.windows.length} windows`;
  document.getElementById('inspectorBody').innerHTML = d.windows.map((w, i) => {
    const top = Object.entries(w.channel_probs).sort((a,b) => b[1]-a[1])[0];
    const col = w.overall_fraud_prob >= 0.65 ? '#dc2626' : (w.overall_fraud_prob >= 0.35 ? '#d97706' : '#059669');
    return `
      <tr onclick="seekTo(${w.start_sec}, ${i})">
        <td>${fmtTime(w.start_sec)}–${fmtTime(w.end_sec)}</td>
        <td style="color:${col};font-weight:600;">${Math.round(w.overall_fraud_prob*100)}%</td>
        <td>${SIGNALS[top[0]] || top[0]} (${Math.round(top[1]*100)}%)</td>
        <td>${Math.round((w.face_consistency_score ?? 1)*100)}%</td>
        <td>${w.estimated_av_offset_ms > 0 ? '+' : ''}${w.estimated_av_offset_ms}ms</td>
        <td>${w.reading_saccade_hz.toFixed(1)} Hz</td>
        <td class="flag-cell" style="color:var(--ink-2);">${(w.flags || []).join(' · ') || '—'}</td>
      </tr>`;
  }).join('');

  // Chart
  const labels = d.windows.map(w => fmtTime(w.start_sec));
  const datasets = [
    { label: 'Fraud Risk', color: '#dc2626', on: true, data: d.windows.map(w => +(w.overall_fraud_prob*100).toFixed(1)), fill: true, bg: 'rgba(220,38,38,0.06)', dash: [] },
    { label: 'Face Match', color: '#059669', on: true, data: d.windows.map(w => +((w.face_consistency_score??1)*100).toFixed(1)), fill: false, dash: [4,4] },
    { label: 'Visual', color: '#2563eb', on: false, data: d.windows.map(w => +(Math.max(w.channel_probs.face_swap, w.channel_probs.face_reenact_lipsync)*100).toFixed(1)), fill: false, dash: [] },
    { label: 'Audio', color: '#7c3aed', on: false, data: d.windows.map(w => +(Math.max(w.channel_probs.voice_clone_vc, w.channel_probs.earpiece_whisper_assist)*100).toFixed(1)), fill: false, dash: [] },
    { label: 'Reading', color: '#d97706', on: false, data: d.windows.map(w => +((w.channel_probs.ai_copilot_reading||0)*100).toFixed(1)), fill: false, dash: [] },
    { label: 'Off-Screen', color: '#ec4899', on: false, data: d.windows.map(w => +((w.channel_probs.off_screen_assistance||0)*100).toFixed(1)), fill: false, dash: [] },
  ];

  if (riskChart) riskChart.destroy();
  riskChart = new Chart(document.getElementById('riskChart'), {
    type: 'line',
    data: {
      labels,
      datasets: datasets.map(ds => ({
        label: ds.label,
        data: ds.data,
        borderColor: ds.color,
        backgroundColor: ds.bg || 'transparent',
        fill: ds.fill,
        borderDash: ds.dash,
        borderWidth: ds.label === 'Fraud Risk' ? 2.2 : 1.7,
        tension: 0.25,
        pointRadius: 3,
        pointHoverRadius: 5,
        hidden: !ds.on,
      }))
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      interaction: { mode: 'index', intersect: false },
      onClick: (_, els) => {
        if (els && els.length) {
          const i = els[0].index;
          if (d.windows[i]) seekTo(d.windows[i].start_sec, i);
        }
      },
      scales: {
        y: { min: 0, max: 100, grid: { color: '#f0f0f2' }, border: { display: false }, ticks: { color: '#8e8e93', font: { size: 11 }, callback: v => v + '%' } },
        x: { grid: { display: false }, border: { color: '#e5e5e8' }, ticks: { color: '#8e8e93', font: { size: 11 } } }
      },
      plugins: { legend: { display: false } }
    }
  });

  document.getElementById('curveToggles').innerHTML = datasets.map((ds, i) => `
    <button class="chip-toggle ${ds.on ? 'on' : ''}" id="ctog-${i}" onclick="toggleCurve(${i})">
      <span class="swatch" style="background:${ds.color}"></span>${ds.label}
    </button>`).join('');

  // Optional collapsed Multimodal Audit & Verbatim Transcript panel
  const oa = d.omni_audit;
  const oaEl = document.getElementById('omniAuditDetails');
  if (oa && Array.isArray(oa.segments) && oa.segments.length) {
    oaEl.style.display = 'block';
    const tm = oa.timings || {};
    document.getElementById('omniMeta').textContent = `Qwen4-NVFP4 ${tm.vllm_stage1_parallel_sec ?? '?'}s+${tm.vllm_adjudicator_sec ?? '?'}s · Parakeet ASR ${tm.asr_sec ?? '?'}s`;
    document.getElementById('omniBaseline').textContent = oa.baseline_gaze_and_style ? ('Baseline: ' + oa.baseline_gaze_and_style) : '';
    document.getElementById('omniSegBody').innerHTML = oa.segments.map(s => {
      const ax = s.axes || {};
      const rPct = Math.round((s.ai_copilot_reading_prob || 0) * 100);
      const cPct = Math.round((s.off_camera_coaching_prob || 0) * 100);
      const ePct = Math.round((s.earpiece_whisper_prob || 0) * 100);
      const colOf = p => p >= 60 ? '#dc2626' : (p >= 35 ? '#d97706' : '#059669');
      const vPat = (ax.visual_pattern || '—').replace(/_/g, ' ');
      const sCat = (ax.speech_category || '—').replace(/_/g, ' ');
      return `
        <tr onclick="seekTo(${s.start_sec})">
          <td>${fmtTime(s.start_sec)}–${fmtTime(s.end_sec)}</td>
          <td style="font-weight:500;">${s.behavior_label || '—'}</td>
          <td style="color:${colOf(rPct)};font-weight:600;">${rPct}%</td>
          <td style="color:${colOf(cPct)};font-weight:600;">${cPct}%</td>
          <td style="color:${colOf(ePct)};font-weight:600;">${ePct}%</td>
          <td style="font-size:11.5px;color:var(--ink-2);">${vPat} · ${sCat}</td>
          <td class="flag-cell" style="color:var(--ink-2);">${s.evidence || '—'}</td>
        </tr>`;
    }).join('');
    document.getElementById('omniTranscript').textContent = oa.transcript || '';
  } else {
    oaEl.style.display = 'none';
  }
}

function toggleCurve(i) {
  if (!riskChart) return;
  const meta = riskChart.getDatasetMeta(i);
  meta.hidden = !meta.hidden;
  document.getElementById('ctog-' + i).classList.toggle('on', !meta.hidden);
  riskChart.update();
}

function exportJson() {
  if (!lastReport) return;
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([JSON.stringify(lastReport, null, 2)], { type: 'application/json' }));
  a.download = `sherlock_report_${Date.now()}.json`;
  a.click();
}

// Auto-load specific run (?run=<id>), latest report (?view=latest), or history tab (?tab=history)
(async function checkAutoLoadLatest() {
  try {
    const params = new URLSearchParams(window.location.search);
    if (params.get('run')) {
      await openHistoryRun(params.get('run'));
    } else if (params.get('tab') === 'history') {
      activeHistoryFolder = params.get('folder') || null;
      setTab('history');
    } else if (params.get('view') === 'latest') {
      const r = await fetch('/api/report/latest');
      if (r.ok) {
        const d = await r.json();
        lastReport = d;
        document.getElementById('liveSection').style.display = 'none';
        document.getElementById('uploadSection').style.display = 'none';
        document.getElementById('historySection').style.display = 'none';
        renderReport(d);
      }
    }
  } catch (e) {}
})();
</script>
</body>
</html>"""


@app.on_event("startup")
def _warmup_engine_on_startup() -> None:
    try:
        get_engine()
        print("[SherlockServer] Engine 1 + Engine 2 pre-loaded and warm!", flush=True)
    except Exception as exc:
        print(f"[SherlockServer] Startup warmup deferred: {exc}", flush=True)


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return DASHBOARD_HTML


@app.get("/health")
def health() -> JSONResponse:
    import urllib.request
    vllm_ok = False
    try:
        with urllib.request.urlopen("http://127.0.0.1:8000/v1/models", timeout=1.5) as r:
            vllm_ok = (r.status == 200)
    except Exception:
        vllm_ok = False
    return JSONResponse({
        "status": "ok",
        "checkpoint_exists": Path(CKPT_PATH).exists(),
        "checkpoint": CKPT_PATH,
        "engine_loaded": _engine is not None,
        "engine2_vllm_ready": vllm_ok,
    })


def _safe_run_id(run_id: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9_\-.]", "", run_id or "")
    if not s or ".." in s:
        raise HTTPException(status_code=400, detail="Invalid run_id")
    return s


def _safe_folder_name(folder: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9_\- .]", "", (folder or "").strip())
    s = re.sub(r"\s+", " ", s).strip(" .")
    return s[:48]


@app.get("/api/history")
def list_history() -> JSONResponse:
    HISTORY_DIR.mkdir(parents=True, exist_ok=True)
    items = []
    for d in sorted(HISTORY_DIR.iterdir(), key=lambda p: p.name, reverse=True):
        rp = d / "report.json"
        if not rp.exists():
            continue
        try:
            data = json.loads(rp.read_text())
            items.append({
                "run_id": data.get("run_id", d.name),
                "created_at": data.get("created_at", ""),
                "source_name": data.get("source_name", d.name),
                "folder": data.get("folder", ""),
                "duration_sec": data.get("duration_sec", 0.0),
                "inference_sec": data.get("inference_sec", 0.0),
                "risk_tier": data.get("risk_tier", "LOW"),
                "overall_risk_score": data.get("overall_risk_score", 0.0),
                "channel_peak_probs": data.get("channel_peak_probs", {}),
                "forensic_summary": data.get("forensic_summary", ""),
            })
        except Exception:
            continue
    return JSONResponse(items)


@app.patch("/api/history/{run_id}/folder")
def update_history_folder(run_id: str, body: dict = Body(...)) -> JSONResponse:
    rid = _safe_run_id(run_id)
    rp = HISTORY_DIR / rid / "report.json"
    if not rp.exists():
        raise HTTPException(status_code=404, detail="Run not found")
    folder_clean = _safe_folder_name(str(body.get("folder", "")))
    data = json.loads(rp.read_text())
    data["folder"] = folder_clean
    rp.write_text(json.dumps(data, indent=2))
    return JSONResponse({"run_id": rid, "folder": folder_clean})


@app.get("/api/history/{run_id}")
def get_history_run(run_id: str) -> JSONResponse:
    rid = _safe_run_id(run_id)
    rp = HISTORY_DIR / rid / "report.json"
    if not rp.exists():
        raise HTTPException(status_code=404, detail="Run not found")
    return JSONResponse(json.loads(rp.read_text()))


@app.get("/api/history/{run_id}/video")
def get_history_video(run_id: str) -> FileResponse:
    rid = _safe_run_id(run_id)
    vp = HISTORY_DIR / rid / "synced.mp4"
    if not vp.exists():
        raise HTTPException(status_code=404, detail="Video not found for this run")
    return FileResponse(str(vp), media_type="video/mp4")


@app.delete("/api/history/{run_id}")
def delete_history_run(run_id: str) -> JSONResponse:
    rid = _safe_run_id(run_id)
    target = HISTORY_DIR / rid
    if target.exists() and target.is_dir():
        shutil.rmtree(target, ignore_errors=True)
    return JSONResponse({"deleted": rid})


@app.get("/api/report/latest")
def latest_report() -> JSONResponse:
    p = LAST_RUN_DIR / "last_report.json"
    if not p.exists():
        raise HTTPException(status_code=404, detail="No report available yet")
    return JSONResponse(json.loads(p.read_text()))


@app.get("/api/media/latest")
def latest_media() -> FileResponse:
    p = LAST_RUN_DIR / "latest_synced.mp4"
    if not p.exists():
        raise HTTPException(status_code=404, detail="No synced media available")
    return FileResponse(str(p), media_type="video/mp4")


@app.get("/api/interviewer/audio/{filename}")
def interviewer_audio_file(filename: str) -> FileResponse:
    safe = Path(filename).name
    p = ASSETS_DIR / "interviewer_audio" / safe
    if not p.exists():
        # Graceful fallback if 1-on-1 requested sarah variant of a marcus clip
        alt = ASSETS_DIR / "interviewer_audio" / safe.replace("_sarah.mp3", "_marcus.mp3")
        if alt.exists():
            p = alt
        else:
            raise HTTPException(status_code=404, detail=f"Audio not found: {safe}")
    return FileResponse(str(p), media_type="audio/mpeg")


@app.get("/api/interviewer/video/{filename}")
def interviewer_video_file(filename: str) -> FileResponse:
    safe = Path(filename).name
    p = ASSETS_DIR / "interviewer_video" / safe
    if not p.exists():
        raise HTTPException(status_code=404, detail=f"Video not found: {safe}")
    return FileResponse(str(p), media_type="video/mp4")


@app.post("/api/analyze")
async def analyze(
    video: UploadFile = File(...),
    screen: Optional[UploadFile] = File(None),
    stride_sec: float = Form(2.0),
    folder: str = Form(""),
) -> JSONResponse:
    t0 = time.time()
    try:
        eng = get_engine()
    except Exception as e:
        raise HTTPException(status_code=503, detail=str(e))

    LAST_RUN_DIR.mkdir(parents=True, exist_ok=True)
    HISTORY_DIR.mkdir(parents=True, exist_ok=True)
    raw_name = video.filename or "input.webm"
    folder_clean = _safe_folder_name(folder)
    raw_bytes = await video.read()
    scr_bytes = await screen.read() if screen is not None else None
    scr_name = (screen.filename or "screen.mp4") if screen is not None else None

    # Create a UNIQUE run directory & unique video file BEFORE transcoding so EVERY history run
    # owns its own independent synced.mp4 inode (never overwritten by later runs!)
    run_id = f"{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f')[:19]}_{re.sub(r'[^a-zA-Z0-9]+', '_', Path(raw_name).stem).strip('_')[:28] or 'interview'}"
    run_dir = HISTORY_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    hist_vid = run_dir / "synced.mp4"

    def _run_pipeline():
        with tempfile.TemporaryDirectory() as tmp:
            vid_path = Path(tmp) / raw_name
            vid_path.write_bytes(raw_bytes)
            scr_path = None
            if scr_bytes is not None:
                scr_path = Path(tmp) / (scr_name or "screen.mp4")
                scr_path.write_bytes(scr_bytes)

            def _transcode_playback() -> bool:
                nvenc_cmd = [
                    "ffmpeg", "-y", "-v", "error", "-threads", "0", "-fflags", "+genpts", "-i", str(vid_path),
                    "-map", "0:v:0?", "-map", "0:a:0?",
                    "-vf", "fps=25", "-vsync", "cfr",
                    "-c:v", "h264_nvenc", "-preset", "p1", "-cq", "22", "-pix_fmt", "yuv420p",
                    "-af", "aresample=async=1:first_pts=0", "-ar", "16000", "-ac", "1",
                    "-c:a", "aac", "-b:a", "128k",
                    "-movflags", "+faststart",
                    str(hist_vid),
                ]
                r = subprocess.run(nvenc_cmd, capture_output=True)
                if r.returncode != 0 or not hist_vid.exists() or hist_vid.stat().st_size <= 1000:
                    cpu_cmd = [
                        "ffmpeg", "-y", "-v", "error", "-threads", "0", "-fflags", "+genpts", "-i", str(vid_path),
                        "-map", "0:v:0?", "-map", "0:a:0?",
                        "-vf", "fps=25", "-vsync", "cfr",
                        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "22", "-pix_fmt", "yuv420p",
                        "-af", "aresample=async=1:first_pts=0", "-ar", "16000", "-ac", "1",
                        "-c:a", "aac", "-b:a", "128k",
                        "-movflags", "+faststart",
                        str(hist_vid),
                    ]
                    r = subprocess.run(cpu_cmd, capture_output=True)
                return r.returncode == 0 and hist_vid.exists() and hist_vid.stat().st_size > 1000

            with ThreadPoolExecutor(max_workers=1) as pb_ex:
                pb_fut = pb_ex.submit(_transcode_playback)
                report = eng.analyze_video(
                    video_path=str(vid_path),
                    screen_video_path=str(scr_path) if scr_path else None,
                    window_sec=4.0,
                    stride_sec=stride_sec,
                )
                playback_ok = pb_fut.result()

            payload = eng.to_dict(report)
            payload["inference_sec"] = round(time.time() - t0, 2)
            payload["run_id"] = run_id
            payload["created_at"] = datetime.now(timezone.utc).isoformat()
            payload["source_name"] = raw_name
            payload["folder"] = folder_clean

            if playback_ok and hist_vid.exists():
                latest_link = LAST_RUN_DIR / "latest_synced.mp4"
                try:
                    if latest_link.exists() or latest_link.is_symlink():
                        latest_link.unlink()
                    os.symlink(str(hist_vid), str(latest_link))
                except Exception:
                    shutil.copy2(str(hist_vid), str(latest_link))
                payload["playback_url"] = f"/api/history/{run_id}/video"

            # Persist complete report + per-window raw diagnostic telemetry for instant forensic audit
            diag_payload = dict(payload)
            diag_payload["window_debug"] = getattr(eng, "last_window_debug", [])
            try:
                (LAST_RUN_DIR / "last_report.json").write_text(json.dumps(diag_payload, indent=2))
                (run_dir / "report.json").write_text(json.dumps(diag_payload, indent=2))
            except Exception:
                pass
            return payload

    payload = await asyncio.to_thread(_run_pipeline)
    return JSONResponse(payload)


def main() -> None:
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8081")))


if __name__ == "__main__":
    main()
