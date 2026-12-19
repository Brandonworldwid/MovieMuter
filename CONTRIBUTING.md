# Contributing to MovieMuter Pro

Thank you for your interest in contributing to **MovieMuter Pro**!

## Development Setup

1. Install **Python 3.10+** (64-bit) and **FFmpeg** (`winget install Gyan.FFmpeg`).
2. Clone the repository and create a virtual environment:
   ```powershell
   git clone https://github.com/Brandonworldwid/MovieMuter.git
   cd MovieMuter
   python -m venv venv
   .\venv\Scripts\activate
   pip install -r requirements.txt
   pip install pyflakes
   ```
3. Run the application from source:
   ```powershell
   python gui_muter.py
   ```

## Code Quality & Testing Checklist

Before opening a pull request, please verify:

1. **Zero lint warnings:**
   ```powershell
   python -m pyflakes *.py
   ```
2. **All tests pass:**
   ```powershell
   python -m unittest discover -s tests -v
   ```
   *(GPU/HTDemucs integration tests auto-skip when CUDA or local HTDemucs weights are unavailable.)*
3. **Version sync check** (if touching `version.json` or `MovieMuter_Setup.iss`):
   ```powershell
   python sync_version.py --check
   ```
4. **No personal paths or secrets:** Never commit `settings.json`, `Logs/`, local drive paths, media files, API keys, or webhooks.

## Architecture Overview

- `gui_muter.py` — Main PyQt5 application, Verify Mutes dialog, Batch/Watch Folder UI, and Smart Renamer UI.
- `main_muter.py` — End-to-end 4-step pipeline orchestrator (Extract → Transcribe → Mute/Remux → Clip Verification).
- `step1_extract.py` — FFmpeg audio extraction with PTS sync and surround center-channel validation.
- `step2_transcribe.py` — Isolated CUDA/CPU `faster-whisper` (`BatchedInferencePipeline`) worker with chunked STFT.
- `step3_mute.py` — Word hunting, fuzzy/allowlist engine, FFmpeg filtergraph builder, and subtitle auto-censoring.
- `demucs_worker.py` & `vocal_separator.py` — Isolated HTDemucs streaming vocal extraction & multi-version vocal-only muting.
- `subtitle_*.py` — Subtitle generation, censoring, and transcript-based timing alignment.
- `engine_shared.py` — Shared cross-module utilities, FFmpeg/CUDA path resolution, and process management.

## Licensing

By contributing to MovieMuter Pro, you agree that your contributions will be licensed under the **GNU General Public License v3.0** ([LICENSE](LICENSE)).
