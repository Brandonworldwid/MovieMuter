# Auto Movie Trailer Generator Specification

## 1. Goal & Non-Goals

### Goal
Add **Trailer Studio** (Auto Movie Trailer Generator) to MovieMuter Pro so users can turn any local movie or video into a punchy, spoiler-safe theatrical trailer completely offline with **0 MB extra model downloads**:
1. **3 Hollywood Pacing Styles:** `epic_action`, `dramatic_story`, and `fast_teaser` across target lengths `30s`, `60s`, `90s`, and `120s`.
2. **3-Act Structure:** Act 1 Slow Hook -> Act 2 Rising Dialogue & Tension -> Act 3 Rapid-Fire Montage Climax + Title Card.
3. **Spoiler-Safe Guard:** Skips the final 15% of the movie by default (toggleable).
4. **Editable Clip Storyboard:** Cached clip thumbnails with reorder (Up/Down), start/end trim, remove, insert/edit Title Cards, and per-item cinematic SFX selector (`none` / `boom` / `riser` / `whoosh`).
5. **Cinematic Sound Design & Music Bed:** Pure-Python 48 kHz synthesized booms, risers, and whooshes, UTF-8 `textfile`-backed fade-to-black title cards, and optional background music (`.mp3`/`.wav`/`.flac`) auto-ducked under dialogue via FFmpeg `sidechaincompress`.

### Non-Goals
- No cloud APIs, uploads, or extra AI model downloads.
- No `numpy`, `cv2`, `PIL`, or `onnxruntime` dependencies in `gui_muter.exe` trailer modules (keeps desktop packaging lean).
- No mixing of `-c:v copy` chunks with re-encoded chunks during assembly (avoids SPS/PPS mismatch, frozen frames, and timestamp drift).
- No changes to existing audio muting, dubbing, or Visual Scene Guard pipelines.

---

## 2. Architecture & Verified Integration Points

- **Zero-download reuse:** Reuses FFmpeg/FFprobe (`engine_shared.resolve_ffmpeg` / `resolve_ffprobe`), `scene_guard_render.probe_video_stream_info`, `scene_guard_render.choose_video_encoder`, `scene_guard_render._run_ffmpeg`, `subtitle_aligner.find_cached_transcript_for_movie`, `express_mode.find_subtitle_source`, and `subtitle_censor.load_subtitle_file`.
- **New backend/engine modules:**
  - `trailer_planner.py` — pure Python stdlib pacing styles, dialogue utterance grouping & hook scoring, spoiler-safe windowing, 3-act storyboard planner, and 48 kHz mono 16-bit PCM WAV SFX synthesizer (`boom`, `riser`, `whoosh`).
  - `trailer_engine.py` — FFmpeg downscaled grayscale frame-diff motion scanner, `8000 Hz` mono s16le RMS audio scanner, dialogue cue loader (Whisper cache -> sidecar subtitles -> embedded subtitles), thumbnail extraction, JSON storyboard caching, and traversal-safe thumbnail path validation.
  - `trailer_render.py` — uniform NVENC/x264 segment encoder (`30 fps`, `yuv420p`, even canvas preserving landscape/portrait orientation, `48 kHz` stereo AAC), `drawtext` `textfile` fade-to-black title cards, `concat` demuxer assembly, delayed SFX + `sidechaincompress` ducked music mastering, live `-progress pipe:1`, and atomic `.tmp.mp4` / `.tmp.mkv` output swap.
  - `backend/routes_trailer.py` — REST routes under `/api/trailer/*` with zero reverse imports of `backend.api`.
- **Existing files to extend:**
  - `backend/schemas.py`, `backend/jobs.py`, `backend/api.py` — request schemas, `trailer_analyze` / `trailer_render` background jobs, and route registration.
  - `gui_muter.spec` — bundle `trailer_planner`, `trailer_engine`, `trailer_render`, and `backend.routes_trailer` in `gui_muter.exe`.
  - `frontend/src/lib/types.ts`, `frontend/src/lib/api.ts`, `frontend/src/App.tsx` — TypeScript contracts, `getTrailerThumbUrl`, and **Trailer Studio** sidebar tab.
- **New frontend files:**
  - `frontend/src/components/TrailerControls.tsx` — source picker, pacing style selector, target length, Spoiler-Safe toggle, title/tagline, SFX, optional music bed + volume, format selector.
  - `frontend/src/components/TrailerClipCard.tsx` — editable video clip or title card row with Act badge, thumbnail, trim controls, SFX selector, reorder, and remove.
  - `frontend/src/pages/TrailerPage.tsx` — full 6-state Trailer Studio page.
- **Tests & CI:** `tests/test_trailer.py`, API/security checks in `tests/test_backend_api.py`, and `.github/workflows/ci.yml`.

---

## 3. Data Contracts & Persistence

- **Storyboard cache location:** `%LOCALAPPDATA%\MovieMuter\trailer_cache\<fingerprint>.json`.
- **Thumbnail cache location:** `%LOCALAPPDATA%\MovieMuter\trailer_cache\thumbs\<fingerprint>_<clip_id>.jpg` (`320px` wide JPEG at clip midpoint).
- **Storyboard item schema:**
  ```json
  {
    "id": "tr_001",
    "kind": "clip",
    "act": 1,
    "act_label": "Act 1 · Hook",
    "start": 12.0,
    "end": 16.5,
    "duration": 4.5,
    "score": 0.78,
    "reason": "Dialogue hook",
    "quote": "Wait until you see what happens next.",
    "thumb_file": "abc123_tr_001.jpg",
    "title_text": "",
    "subtitle_text": "",
    "sfx": "none"
  }
  ```
- **API endpoints (protected by `X-MM-Token` middleware):**
  - `GET /api/trailer/cache?path=<video_path>`
  - `POST /api/trailer/analyze`
  - `POST /api/trailer/render`
  - `GET /api/trailer/thumb/{filename}`

---

## 4. Security, Reliability & Failure Modes

- **Path-traversal protection:** `GET /api/trailer/thumb/{filename}` accepts strict basename characters (`^[A-Za-z0-9._-]+\.jpg$`), rejects `..` and separators with HTTP 400, and checks `os.path.commonpath([thumbs_root, resolved]) == thumbs_root`.
- **FFmpeg filter safety:** Title card text is written to UTF-8 temp files referenced via escaped `textfile=...` paths (colon escaped on Windows) so quotes, colons, apostrophes, and Unicode never break `drawtext` parsing.
- **Uniform segment encoding:** Every clip and title card encodes to identical codec (`h264_nvenc` or `libx264`), even canvas size (`<= 1920x1080` landscape or `<= 1080x1920` portrait), `yuv420p`, `30 fps` CFR, and `48 kHz` stereo AAC before concatenation.
- **Cancellation & atomicity:** Subprocesses register via `engine_shared.register_active_process` and respect `engine_shared.is_cancelled()`. JSON caches, WAV SFX files, and final `.mp4`/`.mkv` renders write to temp files preserving media extensions (`.tmp.mp4` / `.tmp.mkv`) before `os.replace`.
- **Edge cases:**
  - Short videos (< `target_duration`): scale effective trailer budget to `max(6.0, usable_dur * 0.85)` and relax non-overlap gaps cleanly.
  - Missing audio track: zero-filled audio energy curve and `anullsrc` stereo 48 kHz segment audio.
  - Missing subtitles/Whisper cache: motion + audio energy scoring alone (`dialogue_source: "none"`).
  - Portrait video: preserves `height > width` orientation in `_compute_canvas_size`.
  - Invalid/missing custom music path: HTTP 404 before launching render job.
  - Empty storyboard clips list: HTTP 400 before launching render job.

---

## 5. Acceptance Criteria

- [ ] **Given** `duration = 1200.0` and `spoiler_safe = True` **When** `plan_trailer_storyboard` runs for each of `epic_action`, `dramatic_story`, and `fast_teaser` **Then** every video clip is non-overlapping and ends at or before `1020.05s` (85% cutoff), across Acts 1, 2, and 3.
- [ ] **Given** `duration = 1200.0` and `spoiler_safe = False` with peak motion/audio near `1150s` **When** `plan_trailer_storyboard` runs **Then** clips past 85% are eligible and selected.
- [ ] **Given** Whisper word dicts and noisy subtitle lines (`[music]`, `Subtitles by ...`, punchy dramatic question) **When** `extract_dialogue_cues_from_words` and `score_dialogue_cue` run **Then** sound captions/credits score `0.0` and dramatic utterances rank highest.
- [ ] **Given** `kind` in `("boom", "riser", "whoosh")` **When** `synthesize_sfx_wav` writes a WAV file **Then** it produces a valid 48 kHz mono 16-bit PCM WAV with expected duration and non-zero RMS energy.
- [ ] **Given** a request to `GET /api/trailer/thumb/..%2F..%2Fetc%2Fpasswd` or `bad.txt` with valid `X-MM-Token` **When** served by FastAPI **Then** it returns HTTP 400 or 404 without reading outside `trailer_cache/thumbs`.
- [ ] **Given** a synthetic 20s H.264+AAC MKV with a sidecar `.srt` and a 3s WAV music bed **When** `analyze_movie_for_trailer` and `render_trailer` run with `sfx_enabled = True` and a Title Card **Then** thumbnails exist on disk, Spoiler-Safe cutoff holds, and the rendered `.mp4` probes via `ffprobe` as valid H.264 + 48 kHz stereo AAC with non-silent audio and duration within `1.5s` of storyboard total.
- [ ] **Given** a portrait `360x640` video and a silent video without audio **When** rendered by `trailer_render.render_trailer` **Then** canvas preserves `height > width` and rendering completes cleanly with stereo AAC audio.
- [ ] **Given** the **Trailer Studio** frontend components **When** `ui_a11y_audit.py` and `js_ts_audit.py` run **Then** UI audit reports `0H/0M/0L` and JS/TS audit reports `0H/0M`.

---

## 6. Implementation Checkpoint Plan

1. **Checkpoint 1:** `docs/specs/trailer-generator.md` audited (`0H/0M/0L`).
2. **Checkpoint 2:** `trailer_planner.py` pure planner + SFX synthesizer.
3. **Checkpoint 3:** `trailer_engine.py` motion/audio/dialogue analyzer + cache + safe thumb resolver.
4. **Checkpoint 4:** `trailer_render.py` uniform FFmpeg renderer + `gui_muter.spec` bundling.
5. **Checkpoint 5:** `backend/routes_trailer.py` + `schemas.py` / `jobs.py` / `api.py` wiring.
6. **Checkpoint 6:** Frontend types/API + `TrailerControls.tsx` + `TrailerClipCard.tsx`.
7. **Checkpoint 7:** `TrailerPage.tsx` + `App.tsx` navigation wiring.
8. **Checkpoint 8:** `tests/test_trailer.py` + `tests/test_backend_api.py` + `.github/workflows/ci.yml` + full audits and 12-suite verification + push.
