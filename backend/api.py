"""FastAPI application serving MovieMuter Pro v4.0 REST API, WebSockets, and static UI."""

import asyncio
import io
import json
import math
import os
import secrets
import shutil
import struct
import subprocess
import tempfile
import urllib.request
import wave
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

import cuda_manager
import dubbing_engine
import engine_shared
import express_mode
import main_muter
import model_manager
import phoneme_aligner
import smart_renamer
import subtitle_aligner
import subtitle_censor
import update_checker
import vocal_separator
from backend.jobs import EventHub, JobManager, load_settings_dict, save_settings_dict, send_discord_async
from backend.schemas import (
    AnalyzeRequest,
    DiscordTestRequest,
    DubbingRunRequest,
    MediaProbeRequest,
    MediaServerTestRequest,
    ModelDeleteRequest,
    ModelDownloadRequest,
    MuteRequest,
    OpenPathRequest,
    PresetSaveRequest,
    RenamerApplyRequest,
    RenamerAutoMatchRequest,
    RenamerEpisodesRequest,
    RenamerPreviewItem,
    RenamerSearchRequest,
    ScanFolderRequest,
    SettingsUpdateRequest,
    SubtitleAlignAutoRequest,
    SubtitleAlignPreviewRequest,
    SubtitleAlignSaveRequest,
    SubtitleCensorRequest,
    SubtitleGenerateRequest,
    SubtitlePresetSaveRequest,
    TranscriptSearchRequest,
    UpdateDownloadRequest,
    VerifyApproveRequest,
)

VIDEO_EXTS = {".mp4", ".mkv", ".avi", ".mov", ".m4v", ".ts", ".wmv"}


def _rename_history_path() -> str:
    return os.path.join(engine_shared.get_appdata_dir(), "rename_history.json")


def _list_cached_whisper_models() -> List[Dict[str, Any]]:
    models = []
    seen = set()
    for d in engine_shared.get_whisper_cache_search_dirs():
        if not os.path.isdir(d):
            continue
        for entry in sorted(os.listdir(d)):
            if not entry.startswith("models--") or "whisper" not in entry.lower():
                continue
            repo_dir = os.path.join(d, entry)
            snaps = os.path.join(repo_dir, "snapshots")
            if not os.path.isdir(snaps):
                continue
            size_bytes = 0
            has_bin = False
            for r, _, fnames in os.walk(repo_dir):
                for fn in fnames:
                    fp = os.path.join(r, fn)
                    if fn == "model.bin":
                        has_bin = True
                    try:
                        size_bytes += os.path.getsize(fp)
                    except OSError:
                        pass
            if not has_bin:
                continue
            key = entry.lower()
            if key in seen:
                continue
            seen.add(key)
            models.append({
                "id": entry.replace("models--", "").replace("--", "/"),
                "path": repo_dir,
                "size_mb": round(size_bytes / (1024 * 1024), 1),
            })
    return models


def _format_duration(dur_sec: float) -> str:
    if dur_sec <= 0:
        return "Unknown"
    hrs = int(dur_sec // 3600)
    mins = int((dur_sec % 3600) // 60)
    secs = int(dur_sec % 60)
    return f"{hrs}h {mins}m {secs}s" if hrs > 0 else f"{mins}m {secs}s"


def _synthesize_censor_preview_wav(effect: str, bleep_style: str = "1000hz") -> bytes:
    """Generate a short 44.1 kHz mono 16-bit PCM WAV sample for built-in censor effects."""
    sr = 44100
    eff = (effect or "bleep").strip().lower()
    bs = (bleep_style or "1000hz").strip().lower()
    if eff == "bleep" and bs == "soft_chime":
        eff = "soft_chime"

    if eff in ("bleep", "1000hz"):
        dur = 0.55
        n = int(sr * dur)
        fade = max(1, int(sr * 0.008))
        samples = []
        for i in range(n):
            t = i / sr
            env = 1.0
            if i < fade:
                env = 0.5 - 0.5 * math.cos(math.pi * i / fade)
            elif i >= n - fade:
                env = 0.5 - 0.5 * math.cos(math.pi * (n - 1 - i) / fade)
            val = 0.25 * env * math.sin(2.0 * math.pi * 1000.0 * t)
            samples.append(max(-32767, min(32767, int(round(val * 32767.0)))))
    elif eff == "soft_chime":
        dur = 0.65
        n = int(sr * dur)
        fade = max(1, int(sr * 0.010))
        samples = []
        for i in range(n):
            t = i / sr
            env = math.exp(-3.2 * t)
            if i < fade:
                env *= 0.5 - 0.5 * math.cos(math.pi * i / fade)
            val = env * (
                0.22 * math.sin(2.0 * math.pi * 528.0 * t)
                + 0.11 * math.sin(2.0 * math.pi * 792.0 * t)
            )
            samples.append(max(-32767, min(32767, int(round(val * 32767.0)))))
    elif eff == "muffle":
        dur = 0.65
        n = int(sr * dur)
        fade = max(1, int(sr * 0.015))
        samples = []
        for i in range(n):
            t = i / sr
            env = 1.0
            if i < fade:
                env = 0.5 - 0.5 * math.cos(math.pi * i / fade)
            elif i >= n - fade:
                env = 0.5 - 0.5 * math.cos(math.pi * (n - 1 - i) / fade)
            mod = 0.72 + 0.28 * math.sin(2.0 * math.pi * 4.5 * t)
            val = 0.22 * env * mod * (
                0.75 * math.sin(2.0 * math.pi * 220.0 * t)
                + 0.25 * math.sin(2.0 * math.pi * 330.0 * t)
            )
            samples.append(max(-32767, min(32767, int(round(val * 32767.0)))))
    elif eff == "reverse":
        dur = 0.65
        n = int(sr * dur)
        fade = max(1, int(sr * 0.012))
        forward = []
        phase = 0.0
        for i in range(n):
            frac = i / max(1, n - 1)
            freq = 280.0 - 110.0 * frac
            phase += 2.0 * math.pi * freq / sr
            env = math.exp(-3.6 * frac)
            if i < fade:
                env *= 0.5 - 0.5 * math.cos(math.pi * i / fade)
            val = 0.22 * env * (
                0.65 * math.sin(phase)
                + 0.25 * math.sin(2.0 * phase)
                + 0.10 * math.sin(3.0 * phase)
            )
            forward.append(max(-32767, min(32767, int(round(val * 32767.0)))))
        samples = list(reversed(forward))
    elif eff == "silence":
        n = int(sr * 0.40)
        samples = [0] * n
    else:
        raise ValueError(f"Unknown censor effect: {effect}")

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(struct.pack(f"<{len(samples)}h", *samples))
    return buf.getvalue()


_ALLOWED_PREVIEW_EXTS = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac"}


def _format_resolution(vs: Dict[str, Any]) -> str:
    w, h = vs.get("width"), vs.get("height")
    if not w or not h:
        return "Unknown"
    if w >= 3800 or h >= 2100:
        return f"4K UHD ({w}×{h})"
    if w >= 1900 or h >= 1000:
        return f"1080p FHD ({w}×{h})"
    if w >= 1200 or h >= 700:
        return f"720p HD ({w}×{h})"
    return f"SD ({w}×{h})"


def create_app(frontend_dist: Optional[str] = None, auth_token: Optional[str] = None) -> FastAPI:
    token = auth_token if auth_token is not None else secrets.token_urlsafe(32)
    hub = EventHub()
    jobs = JobManager(hub)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        hub.bind_loop(asyncio.get_running_loop())
        yield

    app = FastAPI(title="MovieMuter Pro API", version=update_checker.CURRENT_VERSION, lifespan=lifespan)
    app.state.auth_token = token
    app.state.hub = hub
    app.state.jobs = jobs

    app.add_middleware(
        CORSMiddleware,
        allow_origin_regex=r"^https?://(127\.0\.0\.1|localhost)(:\d+)?$",
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def _auth_middleware(request: Request, call_next):
        path = request.url.path
        if token and path.startswith("/api/") and request.method != "OPTIONS":
            hdr = request.headers.get("X-MM-Token") or request.query_params.get("token") or ""
            if not secrets.compare_digest(hdr, token):
                return JSONResponse(status_code=401, content={"detail": "Unauthorized"})
        return await call_next(request)

    # ── Health & Runtime ────────────────────────────────────────────────────
    @app.get("/api/health")
    def health():
        ff = engine_shared.check_ffmpeg_available()
        if isinstance(ff, (list, tuple)) and len(ff) >= 2:
            ff_ok = bool(ff[0] and ff[1])
            ff_path, fp_path = ff[0], ff[1]
        else:
            ff_ok = bool(ff)
            ff_path, fp_path = "", ""
        demucs_st = vocal_separator.get_status(force_refresh=False)
        return {
            "version": update_checker.CURRENT_VERSION,
            "ffmpeg": ff_ok,
            "ffmpeg_path": ff_path or "",
            "ffprobe_path": fp_path or "",
            "cuda_installed": cuda_manager.is_cuda_installed(),
            "htdemucs": demucs_st,
            "phoneme_aligner": phoneme_aligner.get_status(force_refresh=False),
            "dubbing": dubbing_engine.get_dubbing_status(force_refresh=False),
            "busy": jobs.busy,
        }

    @app.get("/api/runtime/status")
    def runtime_status(refresh: bool = Query(False)):
        demucs_st = vocal_separator.get_status(force_refresh=refresh)
        return {
            "cuda_installed": cuda_manager.is_cuda_installed(),
            "cuda_dir": cuda_manager.get_cuda_dir(),
            "htdemucs": demucs_st,
            "phoneme_aligner": phoneme_aligner.get_status(force_refresh=refresh),
            "dubbing": dubbing_engine.get_dubbing_status(force_refresh=refresh),
            "separator_engines": vocal_separator.SEPARATOR_ENGINES,
            "whisper_models": _list_cached_whisper_models(),
            "hf_cache_dirs": engine_shared.get_whisper_cache_search_dirs(),
        }

    @app.post("/api/runtime/cuda/install")
    def runtime_cuda_install():
        if not jobs.start_cuda_install():
            raise HTTPException(status_code=409, detail="Another job is currently running.")
        return {"started": True}

    @app.post("/api/runtime/htdemucs/install")
    def runtime_htdemucs_install():
        if not jobs.start_htdemucs_install():
            raise HTTPException(status_code=409, detail="Another job is currently running.")
        return {"started": True}

    @app.get("/api/dubbing/languages")
    def dubbing_languages():
        return {"languages": list(dubbing_engine.SUPPORTED_LANGUAGES)}

    @app.post("/api/dubbing/install")
    def dubbing_install():
        if not jobs.start_dubbing_install():
            raise HTTPException(status_code=409, detail="Another job is currently running.")
        return {"started": True}

    @app.post("/api/dubbing/preview")
    def dubbing_preview(req: DubbingRunRequest):
        if not req.movie or not os.path.isfile(req.movie):
            raise HTTPException(status_code=404, detail="Video file not found.")
        payload = req.model_dump()
        if payload.get("preview_start_sec") is None:
            payload["preview_start_sec"] = 0.0
        if not jobs.start_dubbing_job(payload, is_preview=True):
            raise HTTPException(status_code=409, detail="Another job is currently running.")
        return {"started": True}

    @app.post("/api/dubbing/run")
    def dubbing_run(req: DubbingRunRequest):
        if not req.movie or not os.path.isfile(req.movie):
            raise HTTPException(status_code=404, detail="Video file not found.")
        if not jobs.start_dubbing_job(req.model_dump(), is_preview=False):
            raise HTTPException(status_code=409, detail="Another job is currently running.")
        return {"started": True}

    @app.get("/api/dubbing/preview-audio")
    def dubbing_preview_audio(path: str = Query("")):
        raw = (path or "").strip()
        if not raw or "\x00" in raw or not raw.lower().endswith(".wav"):
            raise HTTPException(status_code=400, detail="Invalid preview audio path.")
        root_real = os.path.realpath(dubbing_engine.get_dubbing_previews_dir())
        target_real = os.path.realpath(raw)
        try:
            in_root = os.path.commonpath([root_real, target_real]) == root_real and target_real != root_real
        except ValueError:
            in_root = False
        if not in_root:
            raise HTTPException(status_code=400, detail="Preview path must stay inside dub_previews.")
        if not os.path.isfile(target_real):
            raise HTTPException(status_code=404, detail="Preview clip not found.")
        return FileResponse(target_real, media_type="audio/wav")

    @app.get("/api/models/catalog")
    def models_catalog():
        return model_manager.list_model_catalog()

    @app.post("/api/models/download")
    def models_download(req: ModelDownloadRequest):
        if not model_manager.get_model_spec(req.model_id):
            raise HTTPException(status_code=400, detail=f"Unknown model id: {req.model_id}")
        if not jobs.start_model_download(req.model_id, cache_dir=req.cache_dir):
            raise HTTPException(status_code=409, detail="Another job is currently running.")
        return {"started": True}

    @app.post("/api/models/delete")
    def models_delete(req: ModelDeleteRequest):
        if jobs.busy:
            raise HTTPException(status_code=409, detail="Cannot delete models while a job is running.")
        try:
            res = model_manager.delete_cached_model(model_id=req.model_id, path=req.path)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        if not res.get("deleted"):
            raise HTTPException(status_code=404, detail="Cached model not found.")
        return {"ok": True, **res, "catalog": model_manager.list_model_catalog()}

    @app.post("/api/runtime/benchmark")
    def runtime_benchmark():
        if not jobs.start_hardware_benchmark():
            raise HTTPException(status_code=409, detail="Another job is currently running.")
        return {"started": True}

    # ── Media Probe & Folder Scan ───────────────────────────────────────────
    @app.post("/api/media/probe")
    def probe_media(req: MediaProbeRequest):
        path = req.path.strip()
        if not path or not os.path.isfile(path):
            raise HTTPException(status_code=404, detail="Video file not found.")
        media = engine_shared.probe_media(path)
        tracks = media.get("audio_tracks") or []
        v_streams = media.get("video_streams") or []
        dur_sec = float(media.get("duration") or 0.0)
        size_mb = 0.0
        try:
            size_mb = round(os.path.getsize(path) / (1024 * 1024), 1)
        except OSError:
            pass

        clean_title = engine_shared.clean_movie_name(os.path.basename(path))
        movie_id = engine_shared.get_movie_id(path)
        has_cache = False
        cached_counts: Dict[str, int] = {}
        transcript_is_express = False
        transcript_is_sniper = False
        t_json = subtitle_aligner.find_cached_transcript_for_movie(path)
        if t_json and os.path.isfile(t_json):
            has_cache = True
            try:
                with open(t_json, "r", encoding="utf-8") as _tf:
                    _traw = json.load(_tf)
                if isinstance(_traw, dict):
                    transcript_is_express = bool(_traw.get("express_mode"))
                    transcript_is_sniper = bool(_traw.get("sniper_mode"))
            except (OSError, json.JSONDecodeError, ValueError):
                pass
            try:
                cached_counts = main_muter.get_word_counts(t_json, engine_shared.get_settings_path())
            except (OSError, json.JSONDecodeError, ValueError, KeyError):
                pass

        cfg = load_settings_dict()
        rec_track = engine_shared.select_best_audio_track(tracks, cfg.get("language", "en"))
        exp_info = express_mode.has_eligible_text_subtitle(
            path,
            lang_code=cfg.get("language", "en"),
            pre_probed_subs=media.get("subtitle_streams"),
        )

        return {
            "path": path,
            "filename": os.path.basename(path),
            "clean_title": clean_title,
            "movie_id": movie_id,
            "video_res": _format_resolution(v_streams[0]) if v_streams else "Unknown",
            "video_codec": (v_streams[0].get("codec_name") or "Unknown").upper() if v_streams else "Unknown",
            "duration_sec": dur_sec,
            "duration_str": _format_duration(dur_sec),
            "size_mb": size_mb,
            "audio_tracks": tracks,
            "recommended_track": rec_track,
            "subtitle_streams": media.get("subtitle_streams") or [],
            "has_cached_transcript": has_cache,
            "cached_word_counts": cached_counts,
            "express_eligible": exp_info["available"],
            "express_sub_source": exp_info["source"],
            "express_sub_label": exp_info["label"],
            "transcript_is_express": transcript_is_express,
            "transcript_is_sniper": transcript_is_sniper,
        }

    @app.post("/api/media/scan")
    def scan_folder(req: ScanFolderRequest):
        folder = req.folder.strip()
        if not folder or not os.path.isdir(folder):
            raise HTTPException(status_code=404, detail="Folder not found.")
        files: List[str] = []
        for root, _, fnames in os.walk(folder):
            for fn in sorted(fnames):
                fp = os.path.join(root, fn)
                if os.path.splitext(fn)[1].lower() in VIDEO_EXTS and not engine_shared.is_already_cleaned_filename(fp):
                    files.append(fp)
        return {"folder": folder, "files": files}

    # ── Pipeline Jobs ───────────────────────────────────────────────────────
    @app.get("/api/jobs/state")
    def jobs_state():
        return jobs.snapshot()

    @app.post("/api/jobs/analyze")
    def jobs_analyze(req: AnalyzeRequest):
        missing = [p for p in req.movies if not os.path.isfile(p)]
        if missing:
            raise HTTPException(status_code=404, detail=f"File not found: {missing[0]}")
        started = jobs.start_analyze(
            movies=req.movies,
            audio_track_index=req.audio_track_index,
            whisper_model=req.whisper_model,
            series_info=req.series_info,
            force_reanalyze=req.force_reanalyze,
            express_mode=req.express_mode,
            sniper_mode=req.sniper_mode,
        )
        if not started:
            raise HTTPException(status_code=409, detail="Another job is currently running.")
        return {"started": True}

    @app.post("/api/jobs/mute")
    def jobs_mute(req: MuteRequest):
        if not os.path.isfile(req.movie):
            raise HTTPException(status_code=404, detail="Movie file not found.")
        cmutes = (
            [(float(m.start), float(m.end), m.word) for m in req.custom_mutes]
            if req.custom_mutes is not None
            else None
        )
        vtracks = [v.model_dump() for v in req.version_tracks] if req.version_tracks else None
        started = jobs.start_mute(
            movie=req.movie,
            audio_track_index=req.audio_track_index,
            whisper_model=req.whisper_model,
            words=req.words,
            edition=req.edition,
            series_info=req.series_info,
            custom_mutes=cmutes,
            version_tracks=vtracks,
            backup_audio=req.backup_audio,
            batch_movies=req.batch_movies,
            express_mode=req.express_mode,
            sniper_mode=req.sniper_mode,
        )
        if not started:
            raise HTTPException(status_code=409, detail="Another job is currently running.")
        return {"started": True}

    @app.post("/api/jobs/cancel")
    def jobs_cancel():
        jobs.cancel()
        return {"cancelled": True}

    # ── Verify Studio ───────────────────────────────────────────────────────
    @app.get("/api/verify/queue")
    def verify_queue():
        return {"items": jobs.load_verification_queue()}

    @app.post("/api/verify/approve")
    def verify_approve(req: VerifyApproveRequest):
        items = jobs.load_verification_queue()
        found = False
        for it in items:
            if it.get("movie") == req.movie:
                it["approved"] = req.approved
                found = True
        jobs.save_verification_queue(items)
        return {"ok": found}

    @app.post("/api/verify/transcript/search")
    def verify_transcript_search(req: TranscriptSearchRequest):
        query = req.query.strip().lower()
        if not query:
            return {"matches": []}
        t_json = subtitle_aligner.find_cached_transcript_for_movie(req.movie)
        if not t_json or not os.path.isfile(t_json):
            return {"matches": [], "error": "No cached transcript found for this movie."}
        with open(t_json, "r", encoding="utf-8") as f:
            raw = json.load(f)
        words = raw.get("words", []) if isinstance(raw, dict) else raw
        q_tokens = [t for t in engine_shared.clean_token(query).split() if t]
        if not q_tokens:
            return {"matches": []}
        w_tokens = [engine_shared.clean_token(w.get("word", "")) for w in words]
        matches = []
        n_q = len(q_tokens)
        for i in range(0, len(words) - n_q + 1):
            if w_tokens[i:i + n_q] == q_tokens:
                ctx_lo = max(0, i - 5)
                ctx_hi = min(len(words), i + n_q + 5)
                context = " ".join(str(w.get("word", "")).strip() for w in words[ctx_lo:ctx_hi])
                matches.append({
                    "word": query,
                    "start": round(float(words[i].get("start", 0.0)), 3),
                    "end": round(float(words[i + n_q - 1].get("end", 0.0)), 3),
                    "context": context,
                })
                if len(matches) >= 200:
                    break
        return {"matches": matches, "transcript_words": len(words)}

    @app.get("/api/verify/clip")
    def verify_clip(
        path: str = Query(...),
        start: float = Query(0.0, ge=0.0),
        end: float = Query(5.0, gt=0.0),
        audio_index: int = Query(0, ge=0),
    ):
        if not os.path.isfile(path):
            raise HTTPException(status_code=404, detail="Media file not found.")
        dur = max(0.5, min(30.0, end - start))
        ffmpeg = engine_shared.resolve_ffmpeg()
        tmp_dir = tempfile.mkdtemp(prefix="mm_clip_")
        wav_path = os.path.join(tmp_dir, "clip.wav")
        try:
            cmd = [
                ffmpeg, "-y", "-loglevel", "error",
                "-ss", f"{start:.3f}",
                "-t", f"{dur:.3f}",
                "-i", path,
                "-map", f"0:a:{audio_index}?",
                "-vn", "-ac", "2", "-ar", "44100", "-acodec", "pcm_s16le",
                wav_path,
            ]
            proc = subprocess.run(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                timeout=30, creationflags=engine_shared.SUBPROCESS_FLAGS,
            )
            if proc.returncode != 0 or not os.path.isfile(wav_path):
                raise HTTPException(status_code=500, detail="Could not extract audio clip.")
            with open(wav_path, "rb") as f:
                data = f.read()
            return Response(content=data, media_type="audio/wav", headers={"Cache-Control": "no-store"})
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    @app.get("/api/audio/censor-preview")
    def audio_censor_preview(
        effect: str = Query("bleep"),
        bleep_style: str = Query("1000hz"),
        custom_wav: str = Query(""),
    ):
        eff = (effect or "bleep").strip().lower()
        bs = (bleep_style or "1000hz").strip().lower()
        if eff == "custom_wav" or (eff == "bleep" and bs == "custom_wav"):
            wav_path = (custom_wav or "").strip() or (load_settings_dict().get("custom_bleep_wav") or "").strip()
            if not wav_path:
                raise HTTPException(status_code=404, detail="Select a custom .WAV file first.")
            ext = os.path.splitext(wav_path)[1].lower()
            if ext not in _ALLOWED_PREVIEW_EXTS:
                raise HTTPException(status_code=400, detail=f"Unsupported audio file type: {ext or 'none'}")
            if not os.path.isfile(wav_path):
                raise HTTPException(status_code=404, detail="Custom audio file not found.")

            # Fast path for standard 16-bit PCM .wav <= 10 MB (capped to 10s)
            if ext == ".wav" and os.path.getsize(wav_path) <= 10 * 1024 * 1024:
                try:
                    with wave.open(wav_path, "rb") as wf_in:
                        ch = wf_in.getnchannels()
                        sw = wf_in.getsampwidth()
                        sr = wf_in.getframerate()
                        n_frames = wf_in.getnframes()
                        if sw == 2 and ch in (1, 2) and sr > 0:
                            raw = wf_in.readframes(min(n_frames, sr * 10))
                            buf = io.BytesIO()
                            with wave.open(buf, "wb") as wf_out:
                                wf_out.setnchannels(ch)
                                wf_out.setsampwidth(2)
                                wf_out.setframerate(sr)
                                wf_out.writeframes(raw)
                            return Response(
                                content=buf.getvalue(),
                                media_type="audio/wav",
                                headers={"Cache-Control": "no-store"},
                            )
                except (OSError, wave.Error, ValueError):
                    pass

            ffmpeg = engine_shared.resolve_ffmpeg()
            tmp_dir = tempfile.mkdtemp(prefix="mm_cprev_")
            out_wav = os.path.join(tmp_dir, "preview.wav")
            try:
                cmd = [
                    ffmpeg, "-y", "-loglevel", "error",
                    "-i", wav_path,
                    "-t", "10",
                    "-vn", "-ac", "2", "-ar", "44100", "-acodec", "pcm_s16le",
                    out_wav,
                ]
                proc = subprocess.run(
                    cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                    timeout=20, creationflags=engine_shared.SUBPROCESS_FLAGS,
                )
                if proc.returncode != 0 or not os.path.isfile(out_wav):
                    raise HTTPException(status_code=500, detail="Could not decode custom audio file.")
                with open(out_wav, "rb") as f:
                    data = f.read()
                return Response(content=data, media_type="audio/wav", headers={"Cache-Control": "no-store"})
            finally:
                shutil.rmtree(tmp_dir, ignore_errors=True)

        if eff not in ("bleep", "1000hz", "soft_chime", "muffle", "reverse", "silence"):
            raise HTTPException(status_code=400, detail=f"Unknown censor effect: {effect}")
        return Response(
            content=_synthesize_censor_preview_wav(eff, bs),
            media_type="audio/wav",
            headers={"Cache-Control": "no-store"},
        )

    # ── Subtitles ───────────────────────────────────────────────────────────
    @app.post("/api/subtitles/streams")
    def sub_streams(req: MediaProbeRequest):
        if not os.path.isfile(req.path):
            raise HTTPException(status_code=404, detail="Video file not found.")
        streams = subtitle_censor.find_subtitle_streams(req.path)
        return {"streams": streams}

    @app.get("/api/subtitles/presets")
    def sub_presets_get():
        return {"presets": subtitle_censor.all_censor_presets()}

    @app.post("/api/subtitles/presets")
    def sub_presets_save(req: SubtitlePresetSaveRequest):
        subtitle_censor.save_censor_presets(req.presets)
        return {"ok": True, "presets": subtitle_censor.all_censor_presets()}

    @app.get("/api/subtitles/suggest")
    def sub_suggest(word: str = Query(...)):
        return {"word": word, "suggested": subtitle_censor.suggest_censor(word)}

    @app.post("/api/subtitles/generate")
    def sub_generate(req: SubtitleGenerateRequest):
        if not jobs.start_subtitle_generate(req.model_dump()):
            raise HTTPException(status_code=409, detail="Another job is currently running.")
        return {"started": True}

    @app.post("/api/subtitles/censor")
    def sub_censor(req: SubtitleCensorRequest):
        if not jobs.start_subtitle_censor(req.model_dump()):
            raise HTTPException(status_code=409, detail="Another job is currently running.")
        return {"started": True}

    @app.get("/api/subtitles/fps-presets")
    def sub_fps_presets():
        return {"presets": [{"label": lbl, "scale": val} for lbl, val in subtitle_aligner.FPS_PRESETS]}

    @app.post("/api/subtitles/align/preview")
    def sub_align_preview(req: SubtitleAlignPreviewRequest):
        try:
            segs = subtitle_aligner.load_subtitle_cues(req.sub_path)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        aligned = subtitle_aligner.apply_alignment(segs, offset_sec=req.offset_sec, scale=req.scale)
        step = max(1, len(aligned) // 150)
        indices = list(range(0, len(aligned), step))[:150]
        rows = [
            {
                "index": i + 1,
                "orig_start": subtitle_aligner._fmt_ts(segs[i]["start"]),
                "orig_end": subtitle_aligner._fmt_ts(segs[i]["end"]),
                "new_start": subtitle_aligner._fmt_ts(aligned[i]["start"]),
                "new_end": subtitle_aligner._fmt_ts(aligned[i]["end"]),
                "text": (segs[i].get("text") or "").replace("\n", " / "),
            }
            for i in indices
        ]
        return {"total_cues": len(segs), "rows": rows}

    @app.post("/api/subtitles/align/auto")
    def sub_align_auto(req: SubtitleAlignAutoRequest):
        try:
            return subtitle_aligner.auto_align_file(req.sub_path, req.movie_path, allow_scale=req.allow_scale)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/subtitles/align/save")
    def sub_align_save(req: SubtitleAlignSaveRequest):
        try:
            return subtitle_aligner.save_aligned_subtitle(
                req.sub_path, req.out_path, offset_sec=req.offset_sec, scale=req.scale
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    # ── Smart Renamer (+ 1-Click Undo) ──────────────────────────────────────
    @app.post("/api/renamer/search")
    def renamer_search(req: RenamerSearchRequest):
        results = smart_renamer.search_movie(req.query) if req.is_movie else smart_renamer.search_tv_show(req.query)
        return {"results": results}

    @app.post("/api/renamer/episodes")
    def renamer_episodes(req: RenamerEpisodesRequest):
        return {"episodes": smart_renamer.get_episodes(req.show_id)}

    @app.post("/api/renamer/auto-match")
    def renamer_auto_match(req: RenamerAutoMatchRequest):
        matches = []
        for fp in req.files:
            base = os.path.basename(fp)
            if req.is_movie:
                query = smart_renamer.clean_movie_filename_for_search(base)
                hits = smart_renamer.search_movie(query) if query else []
                best = hits[0] if hits else None
                proposed = smart_renamer.generate_new_name(fp, best, is_movie=True) if best else ""
                folder = smart_renamer.generate_folder_name(best, is_movie=True) if best else ""
                matches.append({
                    "path": fp,
                    "query": query,
                    "match": best,
                    "candidates": hits[:6],
                    "proposed": proposed,
                    "folder_name": folder,
                })
            else:
                matches.append({"path": fp, "query": base, "match": None, "candidates": [], "proposed": "", "folder_name": ""})
        return {"matches": matches}

    @app.post("/api/renamer/preview")
    def renamer_preview(items: List[RenamerPreviewItem]):
        out = []
        for it in items:
            proposed = smart_renamer.generate_new_name(
                it.path, it.show_info,
                episodes_map=it.episodes_map,
                target_season=it.target_season,
                is_movie=it.is_movie,
            )
            folder = smart_renamer.generate_folder_name(it.show_info, is_movie=it.is_movie)
            out.append({"path": it.path, "proposed": proposed, "folder_name": folder})
        return {"items": out}

    @app.post("/api/renamer/apply")
    def renamer_apply(req: RenamerApplyRequest):
        history: List[Dict[str, str]] = []
        renamed = []
        errors = []
        for it in req.items:
            if not os.path.exists(it.src):
                errors.append({"src": it.src, "error": "Source file missing"})
                continue
            parent = os.path.dirname(it.src)
            safe_name = engine_shared.sanitize_filename(os.path.splitext(it.dst_name)[0]) + os.path.splitext(it.dst_name)[1]
            dst_dir = parent
            if req.create_subfolders and it.folder_name:
                safe_dir = engine_shared.sanitize_filename(it.folder_name)
                if safe_dir:
                    dst_dir = os.path.join(parent, safe_dir)
                    os.makedirs(dst_dir, exist_ok=True)
            dst = os.path.join(dst_dir, safe_name)
            try:
                if os.path.abspath(it.src) != os.path.abspath(dst):
                    os.rename(it.src, dst)
                    history.append({"old": it.src, "new": dst})
                renamed.append({"old": it.src, "new": dst})
            except Exception as exc:
                errors.append({"src": it.src, "error": str(exc)})
        if history:
            try:
                with open(_rename_history_path(), "w", encoding="utf-8") as f:
                    json.dump(history, f, indent=2)
            except OSError:
                pass
        return {"renamed": renamed, "errors": errors, "can_undo": len(history) > 0}

    @app.post("/api/renamer/undo")
    def renamer_undo():
        hp = _rename_history_path()
        if not os.path.isfile(hp):
            raise HTTPException(status_code=404, detail="No previous rename batch to undo.")
        with open(hp, "r", encoding="utf-8") as f:
            history = json.load(f)
        restored = []
        errors = []
        for entry in reversed(history):
            cur, orig = entry.get("new", ""), entry.get("old", "")
            try:
                if cur and orig and os.path.exists(cur) and not os.path.exists(orig):
                    os.makedirs(os.path.dirname(orig), exist_ok=True)
                    os.rename(cur, orig)
                    restored.append({"from": cur, "to": orig})
            except Exception as exc:
                errors.append({"from": cur, "error": str(exc)})
        try:
            os.remove(hp)
        except OSError:
            pass
        return {"restored": restored, "errors": errors}

    # ── Settings & Presets ──────────────────────────────────────────────────
    @app.get("/api/settings")
    def get_settings():
        cfg = load_settings_dict()
        presets = {
            "Clean": cfg.get("clean_words", []),
            "DreamClean": cfg.get("dreamclean_words", []),
        }
        for k, v in (cfg.get("custom_presets") or {}).items():
            presets[k] = v
        return {"settings": cfg, "presets": presets}

    @app.put("/api/settings")
    def update_settings(req: SettingsUpdateRequest):
        updated = save_settings_dict(req.updates)
        if "watch_folder" in req.updates or "watch_folder_enabled" in req.updates:
            jobs.sync_watch_folder()
        return {"settings": updated}

    @app.post("/api/settings/presets")
    def save_preset(req: PresetSaveRequest):
        name = req.name.strip()
        if not name:
            raise HTTPException(status_code=400, detail="Preset name is required.")
        cfg = load_settings_dict()
        if name == "Clean":
            cfg["clean_words"] = req.words
        elif name == "DreamClean":
            cfg["dreamclean_words"] = req.words
        else:
            cp = dict(cfg.get("custom_presets") or {})
            cp[name] = req.words
            cfg["custom_presets"] = cp
        save_settings_dict(cfg)
        return {"ok": True}

    @app.delete("/api/settings/presets/{name}")
    def delete_preset(name: str):
        if name in ("Clean", "DreamClean"):
            raise HTTPException(status_code=400, detail="Built-in presets cannot be deleted.")
        cfg = load_settings_dict()
        cp = dict(cfg.get("custom_presets") or {})
        cp.pop(name, None)
        cfg["custom_presets"] = cp
        save_settings_dict(cfg)
        return {"ok": True}

    @app.post("/api/settings/test-discord")
    def test_discord(req: DiscordTestRequest):
        url = req.webhook_url.strip()
        valid_prefixes = (
            "https://discord.com/api/webhooks/",
            "https://discordapp.com/api/webhooks/",
            "https://ptb.discord.com/api/webhooks/",
            "https://canary.discord.com/api/webhooks/",
        )
        if not url.startswith(valid_prefixes):
            raise HTTPException(status_code=400, detail="URL does not look like a valid Discord webhook.")
        send_discord_async(url, "MovieMuter Pro — Test Notification", "Your Discord webhook is connected!")
        return {"sent": True}

    @app.post("/api/settings/test-media-server")
    def test_media_server(req: MediaServerTestRequest):
        base = req.url.strip().rstrip("/")
        if not base:
            raise HTTPException(status_code=400, detail="Server URL is required.")
        if not base.startswith(("http://", "https://")):
            base = "http://" + base
        tok = req.token.strip()
        try:
            if req.server_type == "plex":
                r = urllib.request.Request(f"{base}/identity", headers={"X-Plex-Token": tok, "Accept": "application/json"})
            elif req.server_type == "jellyfin":
                r = urllib.request.Request(f"{base}/System/Info/Public", headers={"X-Emby-Token": tok})
            else:
                raise HTTPException(status_code=400, detail="Unsupported server_type.")
            with urllib.request.urlopen(r, timeout=5) as resp:
                return {"ok": resp.status < 400, "status": resp.status}
        except Exception as exc:
            raise HTTPException(status_code=502, detail=str(exc))

    # ── Updates & Logs & Shell ──────────────────────────────────────────────
    @app.get("/api/updates/check")
    def updates_check():
        return update_checker.check_for_updates()

    @app.post("/api/updates/download")
    def updates_download(req: UpdateDownloadRequest):
        if not jobs.start_update_download(req.url, sha256=req.sha256):
            raise HTTPException(status_code=409, detail="Another job is currently running.")
        return {"started": True}

    @app.post("/api/updates/launch")
    def updates_launch(req: OpenPathRequest):
        if not os.path.isfile(req.path):
            raise HTTPException(status_code=404, detail="Installer not found.")
        update_checker.launch_installer(req.path)
        return {"launched": True}

    @app.get("/api/logs/session")
    def get_session_log():
        p = os.path.join(engine_shared.get_logs_dir(), "last_session.log")
        if not os.path.isfile(p):
            return {"content": ""}
        with open(p, "r", encoding="utf-8", errors="replace") as f:
            lines = f.readlines()[-400:]
        return {"content": "".join(lines), "path": p}

    @app.post("/api/shell/open")
    def shell_open(req: OpenPathRequest):
        target = req.path.strip()
        if not target or not os.path.exists(target):
            raise HTTPException(status_code=404, detail="Path does not exist.")
        if req.reveal and os.name == "nt":
            subprocess.Popen(["explorer", "/select,", os.path.normpath(target)], creationflags=engine_shared.SUBPROCESS_FLAGS)
        elif hasattr(os, "startfile"):
            os.startfile(target)
        return {"ok": True}

    # ── WebSocket Live Events ───────────────────────────────────────────────
    @app.websocket("/ws/events")
    async def ws_events(websocket: WebSocket):
        if token:
            q_tok = websocket.query_params.get("token") or websocket.headers.get("X-MM-Token") or ""
            if not secrets.compare_digest(q_tok, token):
                await websocket.close(code=1008)
                return
        await websocket.accept()
        q = hub.subscribe()
        try:
            await websocket.send_json({"type": "snapshot", **jobs.snapshot()})
            while True:
                msg = await q.get()
                await websocket.send_json(msg)
        except WebSocketDisconnect:
            pass
        finally:
            hub.unsubscribe(q)

    # ── Frontend Static SPA Mounting ────────────────────────────────────────
    dist_dir = frontend_dist or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "frontend", "dist")
    if os.path.isdir(dist_dir):
        assets_dir = os.path.join(dist_dir, "assets")
        if os.path.isdir(assets_dir):
            app.mount("/assets", StaticFiles(directory=assets_dir), name="assets")

        @app.get("/", response_class=HTMLResponse)
        def serve_index():
            idx = os.path.join(dist_dir, "index.html")
            if not os.path.isfile(idx):
                return HTMLResponse("<h1>MovieMuter Pro frontend not built yet.</h1>")
            with open(idx, "r", encoding="utf-8") as f:
                html = f.read()
            meta = f'<meta name="mm-token" content="{token}">'
            if "</head>" in html:
                html = html.replace("</head>", f"  {meta}\n  </head>", 1)
            return HTMLResponse(html)

        @app.get("/{full_path:path}")
        def serve_spa(full_path: str):
            if full_path.startswith(("api/", "ws/")):
                raise HTTPException(status_code=404, detail="Not found")
            cand = os.path.realpath(os.path.join(dist_dir, full_path))
            root_real = os.path.realpath(dist_dir)
            if cand.startswith(root_real + os.sep) and os.path.isfile(cand):
                return FileResponse(cand)
            return serve_index()

    return app
