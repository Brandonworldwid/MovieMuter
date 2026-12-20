# Contributing to MovieMuter Pro

Thank you for your interest in contributing to **MovieMuter Pro**!

## Development Setup

1. Install **Python 3.10+** (64-bit), **Node.js 20+**, and **FFmpeg** (`winget install Gyan.FFmpeg`).
2. Clone the repository and install Python dependencies:
   ```powershell
   git clone https://github.com/Brandonworldwid/MovieMuter.git
   cd MovieMuter
   python -m venv venv
   .\venv\Scripts\activate
   pip install -r requirements.txt
   ```
3. Build the React frontend:
   ```powershell
   cd frontend
   npm ci
   npm run build
   cd ..
   ```
4. Run the desktop app (`pywebview` + FastAPI):
   ```powershell
   python app.py
   ```
   *(Or run headless web mode via `python app.py --server --host 127.0.0.1 --port 8765`.)*

## Code Quality & Testing Checklist

Before opening a pull request, please verify:

1. **Zero lint warnings:**
   ```powershell
   python -m pyflakes app.py *.py backend\*.py
   ```
2. **All tests pass:**
   ```powershell
   python tests/test_backend_api.py
   python tests/test_v3_regressions.py
   python tests/test_fuzzy_hardening.py
   python tests/test_v32_features.py --ci
   ```
3. **Frontend compiles cleanly:**
   ```powershell
   cd frontend
   npm run build
   ```
4. **Version sync check** (if touching `version.json` or `MovieMuter_Setup.iss`):
   ```powershell
   python sync_version.py --check
   ```
5. **No personal paths or secrets:** Never commit `settings.json`, `Logs/`, local drive paths, media files, API keys, or webhooks.

## Architecture Overview

- `app.py` — Desktop (`pywebview` / Edge WebView2) and headless (`--server`) entrypoint.
- `backend/` — FastAPI REST + WebSocket server (`api.py`), background `JobManager` (`jobs.py`), OS dialog bridge (`native_bridge.py`), and Pydantic schemas (`schemas.py`).
- `frontend/` — React + TypeScript + Tailwind CSS v4 + Wavesurfer.js single-page UI (compiled to static assets bundled inside the installer).
- `main_muter.py`, `step1_extract.py`, `step2_transcribe.py`, `step3_mute.py` — Core 4-step audio extraction, GPU-batched Whisper transcription, word matching, FFmpeg mute/remux, and verification pipeline.
- `demucs_worker.py` & `vocal_separator.py` — Isolated HTDemucs streaming vocal extraction & multi-version vocal-only muting.
- `subtitle_*.py` — Subtitle generation, censoring, and RANSAC timing alignment.
- `smart_renamer.py`, `watch_folder.py`, `engine_shared.py` — Media renaming, watch-folder filtering, and shared cross-module utilities.

## Licensing

By contributing to MovieMuter Pro, you agree that your contributions will be licensed under the **PolyForm Noncommercial License 1.0.0** ([LICENSE](LICENSE)), and that the project maintainer may also relicense them if needed.
