# Engineering Spec: Local AI Voice-Clone Dubbing Studio

- **Branch:** `feat/voice-clone-dubbing`
- **Target Version:** post-`v4.2.0` (do not bump until approved)
- **Status:** Approved by user

## 1. Goal & Non-Goals

### Goal
Add a **Dubbing** tab inside MovieMuter Pro that locally dubs any video file into any of **Chatterbox Multilingual's 23 supported languages** (`ar, da, de, el, en, es, fi, fr, he, hi, it, ja, ko, ms, nl, no, pl, pt, ru, sv, sw, tr, zh`) using zero-shot per-line voice cloning from isolated dialogue stems, preserves music and sound effects, adds a **30-second Preview Clip** before committing to a full movie, and remuxes the dubbed audio as an additional stream with lossless `-c:v copy`.

### Non-Goals (Out of Scope for v1)
- Clean-word profanity overdubbing inside the Muter workflow (separate follow-up reusing this engine).
- Video lip-sync re-rendering (Wav2Lip / MuseTalk).
- Multi-scene speaker diarization clustering (v1 clones each line dynamically from its own isolated dialogue clip, borrowing the nearest >= 2.0s dialogue cue when a cue is shorter than 2.0s).
- Cloud TTS or translation APIs.
- Automatic background installation of PyTorch or Chatterbox without an explicit user click.

## 2. Dynamic Active-Model-First Fallback Rule

Across `vocal_separator.py` and Dubbing Studio, whenever a requested separation model is not cached locally, resolution follows this exact priority order:
1. Requested model (if cached locally).
2. User's active configured `vocal_separator_engine` from `settings.json` (if valid, different from requested, and cached locally).
3. First remaining locally cached model in `("bandit_dnr", "dbs_tiger_dnr", "bs_roformer", "mel_band_roformer", "htdemucs")`.
4. Built-in `htdemucs` baseline only when no separator checkpoint is cached locally.

All backend log messages and UI fallback notices must name the **actual resolved fallback engine**, not hardcode `"HTDemucs"`. Dubbing also defaults to the user's active `vocal_separator_engine` and active `whisper_model`.

## 3. Architecture & File Map

### Existing Files Modified
- `vocal_separator.py`: active-model-first `resolve_separator_engine()` + windowed `separate_stems()` API.
- `demucs_worker.py`: `separate_stems` mode decoding 44.1 kHz stereo `f32le` via FFmpeg and writing 16-bit stereo `dialogue.wav` and `bed.wav`.
- `model_manager.py`: add `nllb_200_600m_ct2` (`kind: "translator"`) for 1-click download/delete.
- `step2_transcribe.py`: add `--translate-nllb <job.json>` CLI dispatch so frozen builds can translate via `transcribe_worker.exe` without bundling `ctranslate2` into `gui_muter.exe`.
- `backend/schemas.py`: dubbing setting defaults and `DubbingRunRequest` schema.
- `backend/jobs.py`: `start_dubbing_install()` and `start_dubbing_job()` with cooperative cancel and live progress.
- `backend/api.py`: `dubbing` status in `/api/health` and `/api/runtime/status`, plus `/api/dubbing/languages`, `/api/dubbing/install`, `/api/dubbing/preview`, `/api/dubbing/run`, and `/api/dubbing/preview-audio`.
- `gui_muter.spec`: bundle `dubbing_worker.py` under `workers/` and add `dubbing_engine` + `nllb_translator` to `hiddenimports`.
- `frontend/src/lib/types.ts`: `DubbingRuntimeStatus`, `DubbingLanguage`, `translator` model kind, dubbing settings keys.
- `frontend/src/App.tsx`: `Dubbing` sidebar item and event routing for `dubbing_install`, `dubbing_preview`, and `dubbing_run`.
- `frontend/src/pages/SettingsPage.tsx`: `translator` model group and Chatterbox Dubbing Runtime card.
- `frontend/src/pages/MuterPage.tsx`: dynamic fallback model name in the separator warning notice.
- `tests/test_backend_api.py` and `.github/workflows/ci.yml`: API coverage and CI test execution.

### New Files Created
- `docs/specs/voice-clone-dubbing.md`: this spec.
- `nllb_translator.py`: offline CTranslate2 + `tokenizers` batch translator using `JustFrederik/nllb-200-distilled-600M-ct2-int8` (~615 MB total, public HF repo).
- `dubbing_engine.py`: pure cue/reference/`atempo`/RMS/output-path domain helpers, isolated `%LOCALAPPDATA%\MovieMuter\dubbing_venv` manager, FFmpeg audio assembler, lossless remuxer, and `run_dubbing_pipeline()` orchestrator.
- `dubbing_worker.py`: standalone PyTorch worker executing `ChatterboxMultilingualTTS` inside `dubbing_venv`.
- `frontend/src/pages/DubbingPage.tsx`: Dubbing Studio UI covering all 6 UI states and WCAG 2.2 AA controls.
- `tests/test_dubbing.py`: unit, dynamic-fallback, and synthetic FFmpeg `lavfi` integration tests.

## 4. Runtime, Translation, & Media Contracts

- **Isolated TTS Runtime:** `%LOCALAPPDATA%\MovieMuter\dubbing_venv` created from local Python 3.12 (fallback 3.11/3.10) with `torch==2.6.0`, `torchaudio==2.6.0`, `chatterbox-tts==0.1.7 --no-deps`, and its required inference dependencies (`numpy`, `librosa==0.11.0`, `s3tokenizer`, `transformers==5.2.0`, `diffusers==0.29.0`, `resemble-perth>=1.0.0`, `conformer==0.3.2`, `safetensors>=0.5.3`, `spacy-pkuseg`, `pykakasi==2.3.0`, `pyloudnorm`, `omegaconf`, `soundfile`, `scipy`), skipping `gradio`. Global Python 3.12 CUDA (`torch 2.5.1+cu121`) remains untouched.
- **Script Sources:**
  1. External `.srt` file or embedded text subtitle stream.
  2. Built-in Whisper `task="translate"` (any source language -> English).
  3. Optional offline NLLB-200 CT2 INT8 (any -> any of the 23 Chatterbox languages).
- **Stem Separation:** Optional `[start_sec, end_sec]` windowing so a 30s preview processes only the requested window.
- **Timing & Loudness:** Merge continuation cues separated by `<= 0.25s` (max `12.0s`, skipped when previous cue ends in `.!?`); borrow nearest `>= 2.0s` cue as reference for short cues; clamp FFmpeg `atempo` to `[0.82, 1.38]` (deadband `[0.97, 1.03]`); match cue RMS loudness clamped to `[-12.0, +12.0]` dB; apply 15 ms cosine fades; duck bed by `-3 dB` while dubbed speech plays; limit peaks to `0.98`.
- **Remux & Security:**
  - Write output to `<stem>.tmp<ext>` (extension last) with `-nostdin -protocol_whitelist file,pipe -c:v copy -map 0:v:0? -map 0:a? -map 1:a:0 -map 0:s? -map_metadata 0 -map_chapters 0`, verify exit code `0` and non-zero size, then atomically `os.replace()`.
  - `GET /api/dubbing/preview-audio` enforces `os.path.realpath` containment inside `%LOCALAPPDATA%\MovieMuter\dub_previews\` and rejects traversal or non-`.wav` paths with HTTP `400`.
- **All 6 UI States (`DubbingPage.tsx`):** Populated, Loading/Running (live progress + ETA + Cancel), Empty (no file selected), Error (actionable message + retry), Disabled (while another job runs), and Dirty/Missing Runtime (1-click install CTA for `dubbing_venv` or Settings link for `NLLB-200`).

## 5. Failure Modes & Recovery

- **Per-cue synthesis error:** Log warning with cue index and continue so a single bad line never aborts a full movie.
- **Cancel or crash:** Terminate active subprocesses via `engine_shared.register_active_process`, delete temp working directories in `finally:`, and leave the source movie untouched.
- **Missing translation model:** Report actionable error pointing to Settings -> AI & Runtimes (`nllb_200_600m_ct2`), while Whisper any->EN continues to work offline.
- **Longer translated phrasing:** Clamp `atempo` to `1.38x` and spill into trailing silence up to `next_cue.start - 0.04s` rather than clipping pitch.

## 6. Acceptance Criteria (Given / When / Then)

- [ ] **Given** `bandit_dnr` is not cached and the user's active cached engine is `dbs_tiger_dnr`, **when** `resolve_separator_engine("bandit_dnr")` is called, **then** it returns `dbs_tiger_dnr` and `fallback_note` mentions `DBS-TIGER` (not `HTDemucs`).
- [ ] **Given** `model_manager.list_model_catalog()` is called, **when** inspecting catalog entries, **then** `nllb_200_600m_ct2` is present with `kind == "translator"` and `nllb_translator.CHATTERBOX_LANGUAGES` contains exactly 23 unique ISO codes mapped to valid FLORES-200 tags.
- [ ] **Given** a 0.6s cue next to a 3.2s cue, **when** `prepare_dub_cues()` and `select_reference_windows()` run, **then** the short cue borrows the 3.2s cue's window for voice cloning.
- [ ] **Given** a 2s synthetic FFmpeg `lavfi` MKV and dubbed cue WAV, **when** `assemble_dubbed_audio()` and `remux_dubbed_video()` run, **then** the output WAV has peak `<= 1.0`, and `ffprobe` confirms the output MKV preserves original video + original audio + new dubbed audio stream with language metadata.
- [ ] **Given** a `GET /api/dubbing/preview-audio?path=../../secret.wav` request, **when** handled by the backend API, **then** it returns HTTP `400` without reading outside `dub_previews`.
- [ ] **Given** the completed branch changes, **when** running `tsc --noEmit`, `npm run build`, `pyflakes`, `python_audit.py`, `media_pipeline_audit.py`, `js_ts_audit.py`, `ui_a11y_audit.py`, `test_quality_audit.py`, and all regression test suites, **then** all checks pass with zero new HIGH findings.

## 7. Checkpoint Commit Plan

1. Save & audit `docs/specs/voice-clone-dubbing.md`.
2. Add active-model-first fallback + `separate_stems` to `vocal_separator.py` and `demucs_worker.py`.
3. Add `nllb_translator.py`, register `nllb_200_600m_ct2` in `model_manager.py`, add `--translate-nllb` to `step2_transcribe.py`.
4. Add `dubbing_engine.py` Layer 1 (pure domain core).
5. Add `dubbing_engine.py` Layer 2 (`dubbing_venv` manager, assembler, lossless remux, orchestrator).
6. Add `dubbing_worker.py` and update `gui_muter.spec`.
7. Wire Dubbing schemas, background jobs, and REST endpoints in `backend/`.
8. Add `DubbingPage.tsx`, nav/settings/Muter dynamic-fallback updates, `tests/test_dubbing.py`, API tests, and CI wiring.
