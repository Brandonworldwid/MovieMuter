"""Desktop coordinator for Visual Scene Guard (keeps onnxruntime out of gui_muter.exe)."""

from __future__ import annotations

import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
from typing import Any

import engine_shared
import model_manager
import scene_guard_render

_SAFE_THUMB_RE = re.compile(r"^[A-Za-z0-9._-]+\.jpg$")


def get_scan_cache_dir() -> str:
    d = os.path.join(engine_shared.get_appdata_dir(), "scene_guard_cache")
    os.makedirs(d, exist_ok=True)
    return d


def get_thumbs_dir() -> str:
    d = os.path.join(get_scan_cache_dir(), "thumbs")
    os.makedirs(d, exist_ok=True)
    return d


def _video_fingerprint(video_path: str) -> str:
    if hasattr(engine_shared, "get_file_fingerprint"):
        return str(engine_shared.get_file_fingerprint(video_path))
    import hashlib
    st = os.stat(video_path)
    raw = f"{os.path.abspath(video_path)}|{st.st_size}|{int(st.st_mtime)}".encode("utf-8")
    return hashlib.sha1(raw, usedforsecurity=False).hexdigest()[:12]


def resolve_safe_thumb_path(filename: str) -> str | None:
    """Return validated path strictly inside thumbs_dir, or None on traversal/invalid name."""
    name = str(filename or "").strip()
    if not name or ".." in name or "/" in name or "\\" in name or not _SAFE_THUMB_RE.match(name):
        return None
    thumbs_root = os.path.realpath(get_thumbs_dir())
    cand = os.path.realpath(os.path.join(thumbs_root, name))
    try:
        if os.path.commonpath([thumbs_root, cand]) != thumbs_root:
            return None
    except ValueError:
        return None
    return cand


def get_status() -> dict[str, Any]:
    """Report Scene Guard ONNX runtime, vision model cache status, and encoder."""
    has_ort = importlib.util.find_spec("onnxruntime") is not None
    if not has_ort and getattr(sys, "frozen", False):
        worker_exe = os.path.join(os.path.dirname(sys.executable), "transcribe_worker.exe")
        has_ort = os.path.isfile(worker_exe)
    p320 = model_manager.resolve_vision_model_path("nudenet_320n")
    p640 = model_manager.resolve_vision_model_path("nudenet_640m")
    pvit = model_manager.resolve_vision_model_path("vit_violence_int8")
    enc_name, _ = scene_guard_render.choose_video_encoder("h264")
    return {
        "onnx_available": has_ort,
        "video_encoder": enc_name,
        "models": {
            "nudenet_320n": {"available": bool(p320), "path": p320},
            "nudenet_640m": {"available": bool(p640), "path": p640},
            "vit_violence_int8": {"available": bool(pvit), "path": pvit},
            "strobe": {"available": True, "path": None},
        },
        "active_nudity_model": "nudenet_320n" if p320 else ("nudenet_640m" if p640 else ""),
    }


def load_cached_scan(video_path: str) -> dict[str, Any] | None:
    if not video_path or not os.path.isfile(video_path):
        return None
    p = os.path.join(get_scan_cache_dir(), f"{_video_fingerprint(video_path)}.json")
    if not os.path.isfile(p):
        return None
    try:
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError, ValueError):
        return None


def update_cached_scene_actions(video_path: str, scenes: list[dict[str, Any]]) -> None:
    cached = load_cached_scan(video_path)
    if not cached:
        return
    cached["scenes"] = scenes
    p = os.path.join(get_scan_cache_dir(), f"{_video_fingerprint(video_path)}.json")
    tmp = f"{p}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(cached, f, indent=2)
    os.replace(tmp, p)


def _worker_cmd(cfg_path: str) -> list[str]:
    if getattr(sys, "frozen", False):
        worker_exe = os.path.join(os.path.dirname(sys.executable), "transcribe_worker.exe")
        if os.path.isfile(worker_exe):
            return [worker_exe, "--scene-guard", cfg_path]
    script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "step2_transcribe.py")
    return [sys.executable, script, "--scene-guard", cfg_path]


def run_scene_guard_scan(cfg: dict[str, Any]) -> dict[str, Any]:
    """Run Scene Guard scan in isolated worker subprocess with cancel support."""
    fd, cfg_path = tempfile.mkstemp(prefix="mm_sg_cfg_", suffix=".json")
    out_fd, out_json = tempfile.mkstemp(prefix="mm_sg_out_", suffix=".json")
    os.close(out_fd)
    job_cfg = dict(cfg)
    job_cfg["output_json"] = out_json
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(job_cfg, f)
        proc = subprocess.Popen(
            _worker_cmd(cfg_path),
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", bufsize=1,
            creationflags=engine_shared.SUBPROCESS_FLAGS,
        )
        engine_shared.register_active_process(proc)
        try:
            for line in proc.stdout or ():
                print(line, end="", flush=True)
            proc.wait()
        finally:
            engine_shared.clear_active_process(proc)
        if engine_shared.is_cancelled():
            return {"ok": False, "cancelled": True, "scenes": []}
        if proc.returncode == 0 and os.path.isfile(out_json):
            with open(out_json, "r", encoding="utf-8") as f:
                return json.load(f)
        return {"ok": False, "error": f"Scene Guard worker exited with code {proc.returncode}."}
    finally:
        for p in (cfg_path, out_json):
            try:
                if os.path.exists(p):
                    os.remove(p)
            except OSError:
                pass


def run_scene_guard_apply(
    video_path: str,
    scenes: list[dict[str, Any]],
    output_dir: str | None = None,
    export_edl: bool = True,
    shift_subtitles: bool = True,
) -> dict[str, Any]:
    update_cached_scene_actions(video_path, scenes)
    return scene_guard_render.apply_scene_guard(
        video_path, scenes,
        output_dir=output_dir,
        export_edl=export_edl,
        shift_subtitles=shift_subtitles,
    )
