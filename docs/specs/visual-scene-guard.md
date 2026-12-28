# Visual Scene Guard Specification

## 1. Goal & Non-Goals

### Goal
Add **Visual Scene Guard** to MovieMuter Pro so users can scan local video files completely offline for:
1. **Nudity / Explicit regions** (bounding-box detection via NudeNet v3 ONNX `320n.onnx` / `640m.onnx`).
2. **Graphic Violence & Gore** (frame classification via `onnx-community/vit-base-violence-detection-ONNX` INT8).
3. **Photosensitive Flashing / Strobe Lights** (deterministic ITU-R BT.1702 / WCAG 2.3.1 luminance and saturated-red flash detection in pure `numpy`, zero download).

Users review flagged scenes in a dedicated **Scene Guard** page with privacy-blurred thumbnails (click-to-peek) and choose per-scene actions: **Smart Region Blur**, **Full-Frame Blur**, **Blackout** (mutes audio by default), **Cut / Skip** (auto-shifts sidecar `.srt` subtitles), **EDL / Chapter Only** (lossless, zero video re-encode), or **Dismiss**.

### Non-Goals
- No cloud APIs, external uploads, or telemetry.
- No live streaming / DRM-protected app hooking (Netflix, Disney+, etc.).
- No real-time playback filter inside third-party video players.
- No changes to existing audio muting or dubbing pipelines.

---

## 2. Architecture & Verified Integration Points

- **Reuse existing runtimes (zero installer bloat):** Runs inside `transcribe_worker.exe --scene-guard <job.json>` (or `.\venv\Scripts\python.exe step2_transcribe.py --scene-guard <job.json>` in dev) using the already-bundled `onnxruntime`, `numpy`, and `ffmpeg`.
- **Existing files to extend:**
  - `model_manager.py` — register `nudenet_320n`, `nudenet_640m`, and `vit_violence_int8` under `kind: "vision"`, recognize `.onnx` files in cache scans, and expose `resolve_vision_model_path(model_id)`.
  - `step2_transcribe.py` — add `--scene-guard` CLI dispatch mirroring `--translate-nllb`.
  - `backend/schemas.py`, `backend/jobs.py`, `backend/api.py` — add Scene Guard schemas, background scan/apply jobs, route registration, and `scene_guard` status in `/api/health` and `/api/runtime/status`.
  - `gui_muter.spec` — bundle `scene_guard_detectors`, `scene_guard_worker` in `transcribe_worker.exe` and `scene_guard_detectors`, `scene_guard_render`, `scene_guard_engine`, `backend.routes_scene_guard` in `gui_muter.exe`.
  - `frontend/src/lib/types.ts`, `frontend/src/lib/api.ts`, `frontend/src/components/ModelCacheManagerCard.tsx`, `frontend/src/App.tsx` — add TypeScript contracts, thumbnail URL helper, `"vision"` model cache group, and sidebar nav item.
  - `tests/test_sep_engines.py`, `tests/test_backend_api.py`, `.github/workflows/ci.yml` — update catalog count assertion, add API/security checks, and wire CI.
- **New files to add:**
  - `scene_guard_detectors.py` — pure `numpy` preprocessing, NudeNet YOLOv8 NMS decoding, ViT softmax decoding, deterministic strobe detector, sensitivity presets, and temporal span merger.
  - `scene_guard_worker.py` — FFmpeg RGB frame piping, ONNX Runtime inference, thumbnail extraction, scan JSON cache persistence, and CLI worker entrypoint.
  - `scene_guard_render.py` — subtitle `.srt` shifter for cuts, `.edl` & FFMETADATA MKV chapter writers, keyframe-aligned **Smart Segment Re-Encode** (NVENC `h264_nvenc`/`hevc_nvenc` with `libx264`/`libx265` fallback, lossless `-c:v copy` for untouched GOPs), Cut/Skip renderer, and atomic `.tmp.mkv` output swap.
  - `scene_guard_engine.py` — lightweight coordinator spawning `transcribe_worker.exe --scene-guard` (keeps `onnxruntime` out of `gui_muter.exe`), plus safe thumbnail path validation.
  - `backend/routes_scene_guard.py` — REST endpoints under `/api/scene-guard/*` with zero reverse imports of `backend.api`.
  - `frontend/src/components/SceneReviewCard.tsx` and `frontend/src/pages/SceneGuardPage.tsx` — privacy-safe scene review cards and full 6-state **Scene Guard** page.
  - `tests/test_scene_guard.py` — unit and real FFmpeg end-to-end tests.

---

## 3. Data Contracts & Persistence

- **Scan cache location:** `%LOCALAPPDATA%\MovieMuter\scene_guard_cache\<fingerprint>.json` (computed via `engine_shared.get_file_fingerprint(video_path)`).
- **Thumbnail location:** `%LOCALAPPDATA%\MovieMuter\scene_guard_cache\thumbs\<fingerprint>_<scene_id>.jpg` (320px JPEG extracted at `peak_time`).
- **Scene record schema:**
  ```json
  {
    "id": "sg_001",
    "category": "nudity",
    "label": "FEMALE_BREAST_EXPOSED",
    "start": 124.0,
    "end": 131.5,
    "peak_time": 127.0,
    "confidence": 0.84,
    "boxes": [[0.32, 0.24, 0.18, 0.22]],
    "thumb_file": "abc123_sg_001.jpg",
    "action": "box_blur",
    "mute_audio": false
  }
  ```
- **API endpoints (all protected by `X-MM-Token` auth middleware):**
  - `GET /api/scene-guard/status`
  - `GET /api/scene-guard/scan-cache?path=<video_path>`
  - `POST /api/scene-guard/scan`
  - `POST /api/scene-guard/apply`
  - `GET /api/scene-guard/thumb/{filename}`

---

## 4. Security, Privacy & Failure Modes

- **Privacy-safe review UI:** Every scene thumbnail renders with `blur-xl scale-105` by default. Users click the explicit **Peek / Hide** (`Eye` / `EyeOff`) button per card to reveal a frame.
- **Path-traversal protection:** `GET /api/scene-guard/thumb/{filename}` accepts strict basename characters only (`[A-Za-z0-9._-]+.jpg`), rejects `..`/separators with HTTP 400, and verifies `os.path.commonpath([thumbs_dir, resolved]) == thumbs_dir`.
- **Dynamic nudity model fallback:** If `nudenet_640m` is requested but not cached, fall back to cached `nudenet_320n` (and vice versa), logging the resolved model clearly. If no ONNX model is cached for a category, skip that category with a warning while still running deterministic strobe detection or other cached categories.
- **Cancellation & atomicity:** Subprocess workers register with `engine_shared.register_active_process`. All JSON caches, `.srt` outputs, and `.mkv` renders write to `.tmp` files (keeping the real media extension `.tmp.mkv`) before atomic `os.replace`.
- **Concat safety:** If GOP-aligned Smart Segment Re-Encode concat fails on an exotic container, automatically fall back to single-pass NVENC/x264 encoding with exact timestamps.
- **Zero-hit / edge cases:** Zero detected scenes return an empty list and clear status message; overlapping cuts merge cleanly before shifting sidecar `.srt` cues; cues wholly inside a cut are dropped and partial overlaps are trimmed.

---

## 5. Acceptance Criteria

- [ ] **Given** `model_manager.MODEL_CATALOG` is loaded **When** listing catalog models **Then** `nudenet_320n`, `nudenet_640m`, and `vit_violence_int8` appear under `kind == "vision"` with valid repo IDs, benchmarks, pros, and cons.
- [ ] **Given** a synthetic `[1, 22, 2100]` NudeNet YOLOv8 tensor with overlapping detections **When** `decode_nudenet_output` runs **Then** boxes are un-letterboxed into normalized `[0, 1]` coordinates, class-aware NMS removes duplicates, and `strict` / `balanced` / `mild` presets filter classes and thresholds accurately.
- [ ] **Given** alternating dark/bright RGB frames at >= 3 flashes/sec **When** `detect_strobe_events` runs **Then** the flash burst is flagged with exact start/end timestamps while steady or slow-fade sequences produce zero events.
- [ ] **Given** a synthetic 6s MKV with H.264 video, tone audio, and a sidecar `.srt` **When** `apply_scene_guard` runs with `edl_chapter` only **Then** a valid `.edl` and lossless chapter-marked MKV are produced without re-encoding video.
- [ ] **Given** a synthetic 6s MKV **When** `apply_scene_guard` runs with `blackout` (`mute_audio=True`), `full_blur`, and `box_blur` **Then** Smart Segment Re-Encode outputs a playable MKV preserving duration within 0.25s and muting audio inside the blackout window (RMS drop > 30 dB).
- [ ] **Given** a synthetic 6s MKV with a sidecar `.srt` containing cues before, inside, and after `[2.0, 4.0]` **When** `apply_scene_guard` cuts `[2.0, 4.0]` **Then** the output MKV duration is ~4.0s, the inside cue is dropped, and the post-cut cue shifts left by 2.0s.
- [ ] **Given** a request to `GET /api/scene-guard/thumb/..%2Fsecret.jpg` **When** sent with a valid `X-MM-Token` **Then** the API returns HTTP 400 or 404 without reading outside `scene_guard_cache/thumbs`.
- [ ] **Given** the Scene Guard UI renders with detected scenes **When** first loaded **Then** all thumbnails are CSS-blurred until the user activates the card's Peek button, and `ui_a11y_audit.py` reports 0 HIGH, 0 MEDIUM, 0 LOW.

---

## 6. Implementation Checkpoint Plan

1. **Checkpoint 0:** Branch `feat/visual-scene-guard` + audited `docs/specs/visual-scene-guard.md`.
2. **Checkpoint 1:** `model_manager.py` vision catalog entries + `scene_guard_detectors.py` pure detectors.
3. **Checkpoint 2:** `scene_guard_worker.py` + `step2_transcribe.py` `--scene-guard` CLI hook + `gui_muter.spec`.
4. **Checkpoint 3:** `scene_guard_render.py` + `scene_guard_engine.py` coordinator + `gui_muter.spec`.
5. **Checkpoint 4:** `backend/routes_scene_guard.py` + `schemas.py` / `jobs.py` / `api.py` wiring.
6. **Checkpoint 5:** Frontend types/API/ModelCacheManagerCard + `SceneReviewCard.tsx` + `SceneGuardPage.tsx` + `App.tsx` nav.
7. **Checkpoint 6:** `tests/test_scene_guard.py` + API/security tests in `tests/test_backend_api.py` + CI wiring + full audit & 11-suite regression verification.
