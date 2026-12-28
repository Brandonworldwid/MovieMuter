"""Video analyzer, thumbnail generator, and storyboard cache for Trailer Studio."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import subprocess
import tempfile
import threading
import time
from array import array
from typing import Any

import engine_shared
import express_mode
import scene_guard_render
import subtitle_aligner
import subtitle_censor
import trailer_planner

_SAFE_THUMB_RE = re.compile(r"^[A-Za-z0-9._-]+\.jpg$")
_BRACKET_TAG_RE = re.compile(r"\[MovieMuterID-[^\]]+\]|\{edition-[^}]+\}", re.IGNORECASE)
_RELEASE_CUT_RE = re.compile(
    r"\b(?:2160p|1080p|720p|480p|4k|uhd|bluray|blu-ray|bdrip|brrip|web-dl|webdl|"
    r"webrip|hdrip|dvdrip|remux|x264|x265|h264|h265|hevc|av1|aac|eac3|ac3|dts|"
    r"atmos|hdr10\+?|hdr|dv|proper|repack)\b",
    re.IGNORECASE,
)


def get_trailer_cache_dir() -> str:
    d = os.path.join(engine_shared.get_appdata_dir(), "trailer_cache")
    os.makedirs(d, exist_ok=True)
    return d


def get_thumbs_dir() -> str:
    d = os.path.join(get_trailer_cache_dir(), "thumbs")
    os.makedirs(d, exist_ok=True)
    return d


def _video_fingerprint(video_path: str) -> str:
    st = os.stat(video_path)
    raw = f"{os.path.abspath(video_path)}|{st.st_size}|{int(st.st_mtime)}".encode("utf-8")
    return hashlib.sha1(raw, usedforsecurity=False).hexdigest()[:12]


def resolve_safe_thumb_path(filename: str) -> str | None:
    """Return validated path strictly inside thumbs_dir, or None on invalid/traversal name."""
    name = str(filename or "").strip()
    if not name or ".." in name or "/" in name or "\\" in name or not _SAFE_THUMB_RE.match(name):
        return None
    thumbs_root = os.path.realpath(get_thumbs_dir())
    cand = os.path.realpath(os.path.join(thumbs_root, name))
    try:
        return cand if os.path.commonpath([thumbs_root, cand]) == thumbs_root else None
    except ValueError:
        return None


def derive_default_title(video_path: str) -> str:
    """Extract a clean display title from a movie filename."""
    stem = os.path.splitext(os.path.basename(video_path or ""))[0]
    cleaned = re.sub(r"[._]+", " ", _BRACKET_TAG_RE.sub(" ", stem))
    m = _RELEASE_CUT_RE.search(cleaned)
    if m and m.start() >= 2:
        cleaned = cleaned[: m.start()]
    cleaned = re.sub(r"\(\s*\d{4}\s*\)|\[\s*\]|\(\s*\)", " ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip(" -_.") or "FEATURE PRESENTATION"


def _read_exact(stream: Any, size: int) -> bytes:
    chunks: list[bytes] = []
    got = 0
    while got < size:
        part = stream.read(size - got)
        if not part:
            break
        chunks.append(part)
        got += len(part)
    return b"".join(chunks)


def _drain_stderr(stream: Any) -> threading.Thread:
    def _sink() -> None:
        try:
            for _ in stream or ():
                pass
        except OSError:
            pass

    t = threading.Thread(target=_sink, daemon=True)
    t.start()
    return t


def _emit_pct(lo: int, hi: int, frac: float, last_pct: int) -> int:
    pct = lo + int(max(0.0, min(1.0, frac)) * (hi - lo))
    if pct > last_pct:
        print(f"[PROGRESS] {pct}", flush=True)
        return pct
    return last_pct


def load_dialogue_cues_for_movie(video_path: str) -> tuple[list[dict[str, Any]], str]:
    """Load dialogue cues from Whisper cache, sidecar subtitles, or embedded text track."""
    t_json = subtitle_aligner.find_cached_transcript_for_movie(video_path)
    if t_json and os.path.isfile(t_json):
        try:
            with open(t_json, "r", encoding="utf-8") as f:
                raw = json.load(f)
            words = raw.get("words", []) if isinstance(raw, dict) else raw
            if isinstance(words, list) and words:
                cues = trailer_planner.extract_dialogue_cues_from_words(words)
                if cues:
                    return cues, "whisper_cache"
        except (OSError, json.JSONDecodeError, ValueError):
            pass

    try:
        sub_src = express_mode.find_subtitle_source(video_path)
    except (OSError, ValueError, RuntimeError):
        sub_src = None
    if not sub_src:
        return [], "none"

    if sub_src.get("kind") == "sidecar":
        try:
            cues = subtitle_censor.load_subtitle_file(sub_src["path"])
            return (cues, "sidecar_subtitles") if cues else ([], "none")
        except (OSError, ValueError):
            return [], "none"
    if sub_src.get("kind") == "embedded":
        s_idx = int(sub_src.get("stream_index") or 0)
        fd, tmp_srt = tempfile.mkstemp(prefix="mm_tr_sub_", suffix=".srt")
        os.close(fd)
        try:
            cmd = [engine_shared.resolve_ffmpeg(), "-nostdin", "-v", "error", "-y", "-i", video_path, "-map", f"0:s:{s_idx}", tmp_srt]
            res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=60, creationflags=engine_shared.SUBPROCESS_FLAGS)
            if res.returncode == 0 and os.path.isfile(tmp_srt) and os.path.getsize(tmp_srt) > 0:
                cues = subtitle_censor.load_subtitle_file(tmp_srt)
                if cues:
                    return cues, "embedded_subtitles"
        except (OSError, subprocess.SubprocessError, ValueError):
            return [], "none"
        finally:
            if os.path.isfile(tmp_srt):
                os.remove(tmp_srt)
    return [], "none"


def scan_motion_energy(video_path: str, duration: float, progress_range: tuple[int, int] = (5, 45)) -> list[float]:
    """Compute per-sample frame-difference motion energy using low-res grayscale piping."""
    dur = max(0.0, float(duration or 0.0))
    if dur <= 0.0:
        return []
    scan_fps = 1.0 if dur <= 2700.0 else 0.5
    frame_size = 160 * 90
    cmd = [engine_shared.resolve_ffmpeg(), "-nostdin", "-v", "error", "-i", video_path, "-vf", f"fps={scan_fps},scale=160:90,format=gray", "-f", "rawvideo", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=engine_shared.SUBPROCESS_FLAGS)
    engine_shared.register_active_process(proc)
    err_t = _drain_stderr(proc.stderr)
    scores: list[float] = []
    prev: bytes | None = None
    expected = max(1, int(math.ceil(dur * scan_fps)))
    lo, hi = progress_range
    last_pct = lo - 1
    try:
        while not engine_shared.is_cancelled():
            buf = _read_exact(proc.stdout, frame_size)
            if len(buf) < frame_size:
                break
            cur = buf[::8]
            scores.append(0.0 if prev is None else round((sum(abs(a - b) for a, b in zip(cur, prev)) / max(1, len(cur))) / 255.0, 5))
            prev = cur
            last_pct = _emit_pct(lo, hi, len(scores) / expected, last_pct)
        if engine_shared.is_cancelled():
            proc.terminate()
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)
    finally:
        engine_shared.clear_active_process(proc)
        err_t.join(timeout=2.0)
    return scores


def scan_audio_energy(video_path: str, duration: float, has_audio: bool, progress_range: tuple[int, int] = (45, 75)) -> list[float]:
    """Compute per-second subsampled RMS energy from an 8 kHz mono PCM FFmpeg pipe."""
    n_sec = max(1, int(math.ceil(max(0.0, float(duration or 0.0)))))
    if not has_audio or duration <= 0.0:
        return [0.0] * n_sec
    cmd = [engine_shared.resolve_ffmpeg(), "-nostdin", "-v", "error", "-i", video_path, "-vn", "-ac", "1", "-ar", "8000", "-f", "s16le", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=engine_shared.SUBPROCESS_FLAGS)
    engine_shared.register_active_process(proc)
    err_t = _drain_stderr(proc.stderr)
    scores: list[float] = []
    lo, hi = progress_range
    last_pct = lo - 1
    try:
        while not engine_shared.is_cancelled():
            raw = _read_exact(proc.stdout, 16000)
            if len(raw) < 2:
                break
            arr = array("h")
            arr.frombytes(raw[: len(raw) & ~1])
            sub = arr[::8]
            scores.append(round(math.sqrt(sum(s * s for s in sub) / max(1, len(sub))) / 32768.0, 5))
            last_pct = _emit_pct(lo, hi, len(scores) / n_sec, last_pct)
        if engine_shared.is_cancelled():
            proc.terminate()
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)
    finally:
        engine_shared.clear_active_process(proc)
        err_t.join(timeout=2.0)
    return scores


def extract_storyboard_thumbnails(video_path: str, fingerprint: str, items: list[dict[str, Any]], progress_range: tuple[int, int] = (75, 95)) -> None:
    """Extract 320px midpoint JPEG thumbnails for every video clip item."""
    clips = [it for it in items if it.get("kind") == "clip"]
    if not clips:
        return
    thumbs_dir, ffmpeg = get_thumbs_dir(), engine_shared.resolve_ffmpeg()
    lo, hi = progress_range
    last_pct = lo - 1
    for i, it in enumerate(clips, start=1):
        if engine_shared.is_cancelled():
            break
        mid = max(0.0, 0.5 * (float(it.get("start") or 0.0) + float(it.get("end") or 0.0)))
        fname = f"{fingerprint}_{it['id']}.jpg"
        dst = os.path.join(thumbs_dir, fname)
        tmp = f"{dst}.tmp.jpg"
        cmd = [ffmpeg, "-nostdin", "-v", "error", "-y", "-ss", f"{mid:.3f}", "-i", video_path, "-frames:v", "1", "-vf", "scale=320:-2", "-q:v", "5", tmp]
        try:
            res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=20, creationflags=engine_shared.SUBPROCESS_FLAGS)
            if res.returncode == 0 and os.path.isfile(tmp) and os.path.getsize(tmp) > 0:
                os.replace(tmp, dst)
                it["thumb_file"] = fname
        except (OSError, subprocess.SubprocessError):
            pass
        finally:
            if os.path.isfile(tmp):
                try:
                    os.remove(tmp)
                except OSError:
                    pass
        last_pct = _emit_pct(lo, hi, i / len(clips), last_pct)


def load_cached_storyboard(video_path: str) -> dict[str, Any] | None:
    if not video_path or not os.path.isfile(video_path):
        return None
    p = os.path.join(get_trailer_cache_dir(), f"{_video_fingerprint(video_path)}.json")
    if not os.path.isfile(p):
        return None
    try:
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError, ValueError):
        return None


def save_cached_storyboard(video_path: str, payload: dict[str, Any]) -> str:
    p = os.path.join(get_trailer_cache_dir(), f"{_video_fingerprint(video_path)}.json")
    tmp = f"{p}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp, p)
    return p


def analyze_movie_for_trailer(cfg: dict[str, Any]) -> dict[str, Any]:
    """Analyze motion, audio, and dialogue cues to build and cache a trailer storyboard."""
    video_path = str(cfg.get("video_path") or "")
    if not video_path or not os.path.isfile(video_path):
        return {"ok": False, "error": "Video file not found."}
    info = scene_guard_render.probe_video_stream_info(video_path)
    duration = float(info.get("duration") or 0.0)
    if duration < 1.0:
        return {"ok": False, "error": "Video duration is too short to build a trailer."}

    style = str(cfg.get("style") or "epic_action")
    target_duration = int(cfg.get("target_duration") or 60)
    spoiler_safe = bool(cfg.get("spoiler_safe", True))
    title_text = str(cfg.get("title_text") or "").strip() or derive_default_title(video_path)
    tagline_text = str(cfg.get("tagline_text") or "COMING SOON").strip()
    fp = _video_fingerprint(video_path)

    print("[PROGRESS] 2", flush=True)
    motion = scan_motion_energy(video_path, duration, (5, 45))
    if engine_shared.is_cancelled():
        return {"ok": False, "error": "Cancelled."}
    audio = scan_audio_energy(video_path, duration, bool(info.get("has_audio")), (45, 75))
    if engine_shared.is_cancelled():
        return {"ok": False, "error": "Cancelled."}
    cues, dial_src = load_dialogue_cues_for_movie(video_path)

    clips = trailer_planner.plan_trailer_storyboard(
        duration, motion, audio, cues, style=style, target_duration=target_duration,
        spoiler_safe=spoiler_safe, title_text=title_text, tagline_text=tagline_text,
        include_title_cards=bool(cfg.get("include_title_cards", True)),
        sfx_enabled=bool(cfg.get("sfx_enabled", True)),
    )
    extract_storyboard_thumbnails(video_path, fp, clips, (75, 95))
    if engine_shared.is_cancelled():
        return {"ok": False, "error": "Cancelled."}

    notes: list[str] = []
    if spoiler_safe:
        notes.append(f"Spoiler-Safe Guard skipped the final 15% (after {duration * 0.85:.1f}s).")
    notes.append(
        "No cached Whisper transcript or subtitles found — scored via motion & audio energy."
        if dial_src == "none"
        else f"Loaded {len(cues)} dialogue cue(s) from {dial_src.replace('_', ' ')}."
    )
    result = {
        "ok": True, "video_path": video_path, "fingerprint": fp,
        "duration": round(duration, 3), "width": int(info.get("width") or 1280),
        "height": int(info.get("height") or 720), "has_audio": bool(info.get("has_audio")),
        "style": style, "target_duration": target_duration, "spoiler_safe": spoiler_safe,
        "title_text": title_text, "tagline_text": tagline_text,
        "dialogue_source": dial_src, "notes": notes, "clips": clips,
        "analyzed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    save_cached_storyboard(video_path, result)
    print("[PROGRESS] 100", flush=True)
    return result
