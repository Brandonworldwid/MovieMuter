<div align="center">

<img src="Logo.png" alt="MovieMuter Pro Logo" width="120" />

# MovieMuter Pro

**Local AI-Powered Movie & TV Profanity Filter, Vocal-Only Censor, Subtitle Suite & Media Organizer**

[![Version](https://img.shields.io/badge/version-4.0.2-0a84ff?style=flat-square)](version.json)
[![License: PolyForm Noncommercial 1.0.0](https://img.shields.io/badge/License-PolyForm%20Noncommercial%201.0.0-f59e0b.svg?style=flat-square)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![Platform](https://img.shields.io/badge/Platform-Windows%2064--bit-0078D6?style=flat-square&logo=windows&logoColor=white)](#installation)

</div>

---

**MovieMuter Pro v4.0** pairs a fast **React + TypeScript + Tailwind + Wavesurfer.js** interface (wrapped natively in **`pywebview` / Edge WebView2**) with a local **FastAPI + WebSocket** backend and GPU-accelerated AI pipeline.

Everything runs **100% locally on your PC** — preserving background music, sound effects, surround sound (5.1 / 7.1), video quality (zero video re-encoding), and synced subtitles. No subscriptions, no cloud uploads, no tracking.

---

## Features

### AI Detection & Vocal-Only Censoring
- **GPU-Batched Whisper AI (`faster-whisper` + CTranslate2):** Transcribes a full 2-hour movie in **~4–5 minutes** on CUDA GPUs using `large-v3` (or **~90 seconds** on `large-v3-turbo`), with chunked STFT extraction so long movies never run out of RAM.
- **HTDemucs AI Vocal-Only Mute:** Uses Meta's **HTDemucs** stem separation to strip *only* spoken profanity (including L/R surround reverb bleed) while leaving music, ambience, and sound effects untouched — including **5.1 / 7.1 surround preservation**.
- **Censor Modes:** Vocal Silence, Reverse-Vocal Scramble, 350 Hz Low-Pass Vocal Muffle, 1 kHz Classic Bleep, Soft Chime, or Custom `.WAV`.
- **Multi-Version Output Tracks:** Render multiple clean editions (e.g., *Clean*, *DreamClean*, custom presets) into a single MKV/MP4 with single-pass GPU stem reuse.
- **Smart Matching & Allowlists:** Handles inflections, hyphenated/self-censored tokens, fuzzy matching guards, hybrid subtitle cross-checks, and allowlist phrases across audio, subtitles, and clip-only verification.

### Modern Studio UI (`pywebview` + FastAPI + React)
- **Verify Studio (`Wavesurfer.js`):** Interactive waveform with **draggable start/end mute handles**, instant **Cleaned vs. Original A/B toggle (`Tab`)**, rapid keyboard shortcuts (`Space`, `Enter`, `Delete`, `[` / `]`), manual range entry, and **Full-Movie Transcript Search** to add missed words with 1 click.
- **Subtitles Suite:** 3 integrated tabs — **AI Generate** (`SRT` / `VTT` / `ASS` + optional embed), **Censor Subtitles** (editable mappings + auto-suggest + video remux), and **Sync & Align** (RANSAC Whisper auto-sync + manual offset/FPS stretch).
- **Smart Renamer:** Movie (iTunes/IMDb) & TV (TVMaze) lookup with posters, batch auto-match, subfolder organization, and **1-Click Undo Last Rename**.
- **Automation & Headless Mode:** Watch Folder auto-queue, Plex/Jellyfin refresh, Discord webhooks, `.edl` + `_CleanReport.md` exports, and **`--server` mode** for LAN/browser access.

---

## Requirements

| Requirement | Minimum | Recommended |
| :--- | :--- | :--- |
| **OS** | Windows 10 (64-bit, Edge WebView2) | Windows 11 (64-bit) |
| **GPU** | Any CPU (runs slower in `int8`) | NVIDIA RTX GPU with 6 GB+ VRAM (CUDA 12) |
| **RAM** | 8 GB | 16 GB+ |
| **External Tools** | [FFmpeg](https://ffmpeg.org/) (`ffmpeg`, `ffprobe`, `ffplay` in `PATH`) | Install via `winget install Gyan.FFmpeg` |
| **Optional (HTDemucs)** | Python 3.10–3.12 installed locally | ~3.5 GB free disk space for PyTorch CUDA + Demucs |

---

## Installation

### Option A — Windows Installer (Recommended)
1. Install **FFmpeg**:
   ```powershell
   winget install Gyan.FFmpeg
   ```
2. Download **`MovieMuter_Setup.exe`** from [Releases](https://github.com/Brandonworldwid/MovieMuter/releases/latest) and run it.
3. Launch **MovieMuter Pro** — the First-Run Wizard guides you through picking a Whisper model and installing optional CUDA / HTDemucs acceleration.

### Option B — Run From Source
```powershell
git clone https://github.com/Brandonworldwid/MovieMuter.git
cd MovieMuter

python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt

cd frontend
npm ci
npm run build
cd ..

# Desktop window (pywebview / Edge WebView2)
python app.py

# Optional headless web server mode
python app.py --server --host 127.0.0.1 --port 8765
```

---

## How AI Models & Components Are Downloaded

| Component | Source | Typical Size | Local Storage Location |
| :--- | :--- | :---: | :--- |
| **Whisper Models** (`base.en`, `medium.en`, `large-v3`, `large-v3-turbo`) | Downloaded on first run via `huggingface_hub` (`Systran/faster-whisper-*`, `deepdml/faster-whisper-large-v3-turbo-ct2`) | 145 MB – 3.1 GB | `%USERPROFILE%\.cache\huggingface\hub` (or `HF_HOME` / `model_cache_dir`) |
| **HTDemucs Vocal Weights** (`955717e8.safetensors`) | Downloaded on first HTDemucs run from `adefossez/HTDemucs` | ~84 MB | `%USERPROFILE%\.cache\huggingface\hub` (or `htdemucs_cache_dir`) |
| **HTDemucs PyTorch Runtime** *(Optional)* | In-app 1-Click Installer (`torch`, `torchaudio`, `demucs==4.1.0`, `safetensors`, `scipy`) | ~2.5–3.2 GB | `%LOCALAPPDATA%\MovieMuter\ai_runtime` |
| **CUDA 12 / cuDNN 9 Libraries** *(Optional, NVIDIA)* | Official PyPI NVIDIA wheels with SHA-256 + PE header verification | ~1.2 GB download | `%LOCALAPPDATA%\MovieMuter\cuda_libs` |
| **Settings, Logs & Transcript Cache** | Generated locally | Varies | `%LOCALAPPDATA%\MovieMuter\` |

---

## Building & Testing From Source

```powershell
.\venv\Scripts\python.exe -m pyflakes app.py *.py backend\*.py
.\venv\Scripts\python.exe tests\test_backend_api.py
.\venv\Scripts\python.exe tests\test_v3_regressions.py
.\venv\Scripts\python.exe tests\test_fuzzy_hardening.py
.\venv\Scripts\python.exe tests\test_v32_features.py --ci
.\venv\Scripts\python.exe sync_version.py --check

cd frontend && npm run build && cd ..
.\venv\Scripts\python.exe -m PyInstaller gui_muter.spec --noconfirm --clean
iscc MovieMuter_Setup.iss
```

---

## Privacy, Security & License

- **100% Local AI Processing:** Media never leaves your machine.
- **Session-Protected Local API:** The loopback FastAPI backend binds to `127.0.0.1` on an ephemeral port and enforces a per-session `X-MM-Token` across all REST and WebSocket endpoints.
- See [SECURITY.md](SECURITY.md) for vulnerability reporting.
- Licensed under the **PolyForm Noncommercial License 1.0.0** ([LICENSE](LICENSE)) — free for personal and non-commercial use; **selling and commercial use are not permitted** without separate permission from the author. See [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) for third-party attributions.
- `Required Notice: Copyright (c) 2026 Brandonworldwid (https://github.com/Brandonworldwid/MovieMuter)`
