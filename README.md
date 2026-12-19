<div align="center">

<img src="Logo.png" alt="MovieMuter Pro Logo" width="120" />

# MovieMuter Pro

**Local AI-Powered Movie & TV Profanity Filter, Vocal-Only Censor, Subtitle Suite & Media Organizer for Windows**

[![Version](https://img.shields.io/badge/version-3.3.0-0a84ff?style=flat-square)](version.json)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg?style=flat-square)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![Platform](https://img.shields.io/badge/Platform-Windows%2064--bit-0078D6?style=flat-square&logo=windows&logoColor=white)](#installation)

</div>

---

**MovieMuter Pro** automatically transcribes movies and TV episodes **100% locally on your PC**, detects profanity with word-level timestamps, and removes or censors it — **preserving background music, sound effects, surround sound (5.1 / 7.1), video quality (zero video re-encoding), and synced subtitles**.

No subscriptions, no cloud uploads, no tracking.

---

## Features

### AI Detection & Vocal-Only Censoring
- **GPU-Batched Whisper AI (`faster-whisper` + CTranslate2):** Transcribes a full 2-hour movie in **~4–5 minutes** on CUDA GPUs using `large-v3` (or **~1.5 minutes** on `large-v3-turbo`), with chunked STFT extraction so long movies never run out of RAM.
- **HTDemucs AI Vocal-Only Mute:** Uses Meta's **HTDemucs** stem separation to strip *only* the spoken profanity (including L/R surround reverb bleed) while leaving music, ambience, and sound effects untouched — including full **5.1 / 7.1 surround preservation**.
- **Multiple Censor Modes:** Clean Vocal Silence, 350 Hz Low-Pass Vocal Muffle, 1 kHz Classic Bleep, Soft Chime, or Custom `.WAV` audio replacement.
- **Multi-Version Output Tracks:** Render multiple clean editions (e.g., *Clean*, *DreamClean*, *Family*) into a single MKV/MP4 using single-pass GPU stem reuse.
- **Smart Word Matching & Allowlist:** Handles inflections, hyphenated/self-censored tokens, fuzzy matching with strict false-positive guards, and context allowlist phrases (e.g., `"God bless"`, `"cockpit"`).
- **Hybrid Subtitle Cross-Check & Fast Clip-Only Verification:** Cross-checks embedded/sidecar subtitles and verifies muted windows post-render (~60× faster than re-transcribing the full movie).

### Interactive Review, Subtitles & Automation
- **Verify Mutes Dialog:** Interactive audio waveform display with async clip playback, manual mute additions, and millisecond boundary tweaking.
- **1-Click Auto-Censored Subtitles:** Automatically extracts, censors (preserving HTML/ASS tags and allowlists), and remuxes embedded text subtitles (`SRT` / `VTT` / `ASS`).
- **AI Subtitle Generator & Aligner:** Generate synced `.srt` / `.vtt` / `.ass` subtitles with Whisper or auto-align drifted external subtitles against the cached transcript.
- **Smart Renamer:** Batch-renames movies and TV series into Plex / Jellyfin / Kodi naming conventions (`Movie (Year)`, `Show S01E02 - Title`).
- **Watch Folder, Batch Queue & Server Hooks:** Automatically processes new videos in a watched folder, exports `.edl` + `_CleanReport.md` summaries, triggers Plex/Jellyfin library refreshes, and sends optional Discord webhook notifications.

---

## Requirements

| Requirement | Minimum | Recommended |
| :--- | :--- | :--- |
| **OS** | Windows 10 (64-bit) | Windows 11 (64-bit) |
| **GPU** | Any CPU (runs slower in `int8`) | NVIDIA RTX GPU with 6 GB+ VRAM (CUDA 12) |
| **RAM** | 8 GB | 16 GB+ |
| **External Tools** | [FFmpeg](https://ffmpeg.org/) (`ffmpeg`, `ffprobe`, `ffplay` in `PATH`) | Install via `winget install Gyan.FFmpeg` |
| **Optional (HTDemucs)** | Python 3.10–3.12 installed locally | ~3.5 GB free disk space for PyTorch CUDA + Demucs |

---

## Installation

### Option A — Windows Installer (Recommended)
1. Install **FFmpeg** (required for audio/video processing):
   ```powershell
   winget install Gyan.FFmpeg
   ```
2. Download the latest **`MovieMuter_Setup.exe`** from the [Releases](https://github.com/Brandonworldwid/MovieMuter/releases/latest) page and run it.
3. Launch **MovieMuter Pro** — the First-Run Wizard will guide you through:
   - Choosing your default Whisper model (`large-v3`, `large-v3-turbo`, `medium.en`, etc.)
   - Installing CUDA/cuDNN GPU acceleration (for NVIDIA GPUs)
   - Optionally installing the **HTDemucs AI Vocal-Only Engine**

### Option B — Run From Source
```powershell
git clone https://github.com/Brandonworldwid/MovieMuter.git
cd MovieMuter

python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt

python gui_muter.py
```

---

## How AI Models & Components Are Downloaded

MovieMuter Pro keeps its installer lightweight (~68 MB) by downloading AI models and optional GPU runtimes **on demand** into standard user directories — never bundled into Git:

| Component | Source | Typical Size | Local Storage Location |
| :--- | :--- | :---: | :--- |
| **Whisper Models** (`base.en`, `medium.en`, `large-v3`, `large-v3-turbo`) | Downloaded automatically on first run via `huggingface_hub` (`Systran/faster-whisper-*`, `deepdml/faster-whisper-large-v3-turbo-ct2`) | 145 MB – 3.1 GB | `%USERPROFILE%\.cache\huggingface\hub` (or custom `HF_HOME` / `model_cache_dir`) |
| **HTDemucs Vocal Weights** (`955717e8.safetensors`) | Downloaded automatically on first HTDemucs run from `adefossez/HTDemucs` on Hugging Face Hub | ~84 MB | `%USERPROFILE%\.cache\huggingface\hub` (or `htdemucs_cache_dir`) |
| **HTDemucs PyTorch Runtime** *(Optional)* | Installed via the in-app **1-Click HTDemucs Installer** (`torch`, `torchaudio`, `demucs==4.1.0`, `safetensors`, `scipy`) | ~2.5–3.2 GB | `%LOCALAPPDATA%\MovieMuter\ai_runtime` |
| **CUDA 12 / cuDNN 9 Libraries** *(Optional, NVIDIA GPUs)* | Installed via the in-app GPU Acceleration installer | ~840 MB | `%LOCALAPPDATA%\MovieMuter\cuda_libs` |
| **Settings, Logs & Transcript Cache** | Generated locally during use | Varies | `%LOCALAPPDATA%\MovieMuter\` |

> **Tip:** Set the `HF_HOME` environment variable (or configure `model_cache_dir` in Settings) if you prefer storing large AI models on a secondary drive.

---

## Quick Start

1. **Drop a movie or TV folder** onto the main window (or click **Browse**).
2. Choose your **Audio Track** and **Audio Mode**:
   - **HTDemucs Vocal-Only (Recommended):** Mutes only profanity vocals while preserving music and surround sound.
   - **Standard FFmpeg Mute:** Fast CPU/FFmpeg mute with configurable fade/bleep/muffle modes.
3. Click **Analyze** to transcribe the timeline (cached automatically so future re-edits are instant).
4. Pick a preset (*Clean*, *DreamClean*, or custom word list) and click **Mute Movie**.
5. *(Optional)* Open **Verify Mutes** to audition muted clips on the waveform and fine-tune timestamps.

---

## Building & Testing From Source

```powershell
# Run lint check
.\venv\Scripts\python.exe -m pyflakes *.py

# Run test suite
.\venv\Scripts\python.exe -m unittest discover -s tests -v

# Verify version.json <-> MovieMuter_Setup.iss sync
.\venv\Scripts\python.exe sync_version.py --check

# Build standalone Windows bundle with PyInstaller
.\venv\Scripts\python.exe -m PyInstaller gui_muter.spec --noconfirm --clean

# Compile Inno Setup installer (requires Inno Setup 6)
iscc MovieMuter_Setup.iss
```

---

## Privacy & Security

- **100% Local AI Processing:** All audio extraction, Whisper transcription, HTDemucs stem separation, and video remuxing happen strictly on your machine.
- **Optional Network Calls Only:** Network requests are only made when you explicitly download AI models/updates, look up movie/TV metadata in Smart Renamer, or configure Plex/Jellyfin/Discord webhooks.
- See [SECURITY.md](SECURITY.md) for vulnerability reporting.

---

## License & Attributions

MovieMuter Pro is licensed under the **GNU General Public License v3.0 (GPL-3.0)** — see [LICENSE](LICENSE) for full terms.

See [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) for attributions and licenses of open-source libraries and AI models used by MovieMuter Pro (including PyQt5, faster-whisper, OpenAI Whisper, Meta Demucs/HTDemucs, PyTorch, and FFmpeg).
