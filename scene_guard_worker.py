"""ONNX + deterministic strobe video scanner worker for Visual Scene Guard.

Runs inside transcribe_worker.exe --scene-guard <cfg.json> (or venv Python in
dev) using bundled onnxruntime, numpy, and ffmpeg.
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import time
from typing import Any

import numpy as np

import engine_shared
import model_manager
import scene_guard_detectors as det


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
    st = os.stat(video_path)
    import hashlib
    return hashlib.sha1(f"{os.path.abspath(video_path)}|{st.st_size}|{int(st.st_mtime)}".encode("utf-8"), usedforsecurity=False).hexdigest()[:12]


def get_scan_cache_path(video_path: str) -> str:
    return os.path.join(get_scan_cache_dir(), f"{_video_fingerprint(video_path)}.json")


def load_cached_scan(video_path: str) -> dict[str, Any] | None:
    if not video_path or not os.path.isfile(video_path):
        return None
    p = get_scan_cache_path(video_path)
    if not os.path.isfile(p):
        return None
    try:
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError, ValueError):
        return None


def save_cached_scan(video_path: str, payload: dict[str, Any]) -> str:
    p = get_scan_cache_path(video_path)
    tmp = f"{p}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp, p)
    return p


def _resolve_nudity_model(preferred: str = "nudenet_320n") -> tuple[str | None, int, str, str]:
    """Return (onnx_path, input_size, resolved_id, fallback_note)."""
    pref = "nudenet_640m" if str(preferred or "").lower() == "nudenet_640m" else "nudenet_320n"
    alt = "nudenet_320n" if pref == "nudenet_640m" else "nudenet_640m"
    p_pref = model_manager.resolve_vision_model_path(pref)
    if p_pref:
        return p_pref, (640 if pref == "nudenet_640m" else 320), pref, ""
    p_alt = model_manager.resolve_vision_model_path(alt)
    if p_alt:
        note = f"Requested {pref} not cached; falling back to {alt}."
        return p_alt, (640 if alt == "nudenet_640m" else 320), alt, note
    return None, 320, "", "No NudeNet ONNX model cached."


def get_scene_guard_status() -> dict[str, Any]:
    """Report Scene Guard runtime and vision model availability."""
    has_ort = importlib.util.find_spec("onnxruntime") is not None
    if not has_ort and getattr(sys, "frozen", False):
        worker_exe = os.path.join(os.path.dirname(sys.executable), "transcribe_worker.exe")
        has_ort = os.path.isfile(worker_exe)
    p320 = model_manager.resolve_vision_model_path("nudenet_320n")
    p640 = model_manager.resolve_vision_model_path("nudenet_640m")
    pvit = model_manager.resolve_vision_model_path("vit_violence_int8")
    return {
        "onnx_available": has_ort,
        "models": {
            "nudenet_320n": {"available": bool(p320), "path": p320},
            "nudenet_640m": {"available": bool(p640), "path": p640},
            "vit_violence_int8": {"available": bool(pvit), "path": pvit},
            "strobe": {"available": True, "path": None},
        },
        "active_nudity_model": "nudenet_320n" if p320 else ("nudenet_640m" if p640 else ""),
    }


def _open_frame_pipe(video_path: str, fps: float, width: int, height: int) -> subprocess.Popen[bytes]:
    cmd = [
        engine_shared.resolve_ffmpeg(), "-nostdin", "-v", "error",
        "-i", video_path, "-an", "-sn", "-dn",
        "-vf", f"fps={fps},scale={width}:{height}",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, creationflags=engine_shared.SUBPROCESS_FLAGS)
    engine_shared.register_active_process(proc)
    return proc


def _stop_proc(proc: subprocess.Popen[bytes]) -> None:
    try:
        if proc.stdout:
            proc.stdout.close()
    except OSError:
        pass
    if proc.poll() is None:
        try:
            proc.terminate()
            proc.wait(timeout=3)
        except (OSError, subprocess.SubprocessError):
            try:
                proc.kill()
                proc.wait(timeout=2)
            except (OSError, subprocess.SubprocessError):
                pass
    engine_shared.clear_active_process(proc)


def _load_ort_session(model_path: str) -> Any:
    import onnxruntime as ort
    avail = ort.get_available_providers()
    providers = [p for p in ("CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider") if p in avail]
    return ort.InferenceSession(model_path, providers=providers or ["CPUExecutionProvider"])


def _probe_video_dims(video_path: str) -> tuple[int, int]:
    """Return auto-rotated (width, height) via ffprobe."""
    cmd = [
        engine_shared.resolve_ffprobe(), "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height:stream_tags=rotate:stream_side_data=rotation",
        "-of", "json", video_path,
    ]
    try:
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, timeout=15, creationflags=engine_shared.SUBPROCESS_FLAGS)
        data = json.loads(res.stdout or "{}") if res.returncode == 0 else {}
        st = (data.get("streams") or [{}])[0]
        w, h = int(st.get("width") or 1280), int(st.get("height") or 720)
        rot = 0
        if (st.get("tags") or {}).get("rotate") is not None:
            rot = int(round(float(st["tags"]["rotate"])))
        for sd in (st.get("side_data_list") or []):
            if sd.get("rotation") is not None:
                rot = int(round(float(sd["rotation"])))
        return (h, w) if abs(rot) % 180 == 90 else (w, h)
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError, ValueError):
        return 1280, 720


def compute_scan_size(orig_w: int, orig_h: int, max_side: int) -> tuple[int, int]:
    """Compute even aspect-preserving (width, height) fitting inside max_side."""
    ow = max(2, int(orig_w or 1280))
    oh = max(2, int(orig_h or 720))
    scale = float(max_side) / float(max(ow, oh))
    w = max(16, int(round(ow * scale)) & ~1)
    h = max(16, int(round(oh * scale)) & ~1)
    return w, h


def _run_onnx_scan_pass(
    video_path: str,
    duration: float,
    sample_fps: float,
    preset: dict[str, Any],
    nudity_sess: Any,
    nudity_size: int,
    violence_sess: Any,
    prog_range: tuple[int, int],
    orig_dims: tuple[int, int] = (1280, 720),
) -> tuple[list[dict[str, Any]], int]:
    """Single FFmpeg RGB pipe pass running NudeNet and/or ViT Violence ONNX."""
    max_side = 640 if nudity_size >= 640 else 384
    w, h = compute_scan_size(orig_dims[0], orig_dims[1], max_side)
    frame_bytes = w * h * 3
    hits: list[dict[str, Any]] = []
    n_in = nudity_sess.get_inputs()[0].name if nudity_sess else ""
    v_in = violence_sess.get_inputs()[0].name if violence_sess else ""
    total_est = max(1, int(round(duration * sample_fps))) if duration > 0 else 1
    proc = _open_frame_pipe(video_path, sample_fps, w, h)
    idx = 0
    last_pct = -1
    try:
        while not engine_shared.is_cancelled():
            buf = bytearray()
            while len(buf) < frame_bytes:
                chunk = proc.stdout.read(frame_bytes - len(buf)) if proc.stdout else b""
                if not chunk:
                    break
                buf.extend(chunk)
            if len(buf) < frame_bytes:
                break
            t_sec = round(idx / float(sample_fps), 2)
            rgb = np.frombuffer(buf, dtype=np.uint8).reshape((h, w, 3))
            if nudity_sess is not None:
                ten, scale, px, py = det.preprocess_nudenet(rgb, nudity_size)
                raw = nudity_sess.run(None, {n_in: ten})[0]
                boxes = det.decode_nudenet_output(raw, w, h, nudity_size, scale, px, py, preset["nudity_classes"], preset["nudity_conf"])
                if boxes:
                    hits.append({
                        "time": t_sec, "category": "nudity", "label": boxes[0]["label"],
                        "confidence": boxes[0]["score"], "boxes": [b["box"] for b in boxes],
                    })
            if violence_sess is not None:
                vten = det.preprocess_vit_violence(rgb, 224)
                logits = violence_sess.run(None, {v_in: vten})[0]
                v_prob = det.decode_vit_violence_output(logits, violence_idx=1)
                if v_prob >= float(preset["violence_conf"]):
                    hits.append({"time": t_sec, "category": "violence", "label": "VIOLENCE_GORE", "confidence": v_prob, "boxes": []})
            idx += 1
            pct = prog_range[0] + int(min(1.0, idx / float(total_est)) * (prog_range[1] - prog_range[0]))
            if pct != last_pct:
                last_pct = pct
                print(f"[PROGRESS] {pct}", flush=True)
    finally:
        _stop_proc(proc)
    return hits, idx


def _run_strobe_pass(video_path: str, duration: float, preset: dict[str, Any], prog_range: tuple[int, int]) -> list[dict[str, Any]]:
    """Fast 10 fps 96x54 luminance/red flash pass evaluated in 5s overlapping windows."""
    fps, w, h = 10.0, 96, 54
    frame_bytes = w * h * 3
    total_est = max(1, int(round(duration * fps))) if duration > 0 else 1
    proc = _open_frame_pipe(video_path, fps, w, h)
    buf_frames: list[tuple[float, np.ndarray]] = []
    hits: list[dict[str, Any]] = []
    idx = 0
    last_pct = -1
    try:
        while not engine_shared.is_cancelled():
            buf = bytearray()
            while len(buf) < frame_bytes:
                chunk = proc.stdout.read(frame_bytes - len(buf)) if proc.stdout else b""
                if not chunk:
                    break
                buf.extend(chunk)
            if len(buf) < frame_bytes:
                break
            rgb = np.frombuffer(buf, dtype=np.uint8).reshape((h, w, 3)).copy()
            buf_frames.append((idx / fps, rgb))
            idx += 1
            if len(buf_frames) >= 50:
                hits.extend(det.detect_strobe_events(buf_frames, min_flashes_per_sec=int(preset["strobe_flashes_per_sec"])))
                buf_frames = buf_frames[-12:]
            pct = prog_range[0] + int(min(1.0, idx / float(total_est)) * (prog_range[1] - prog_range[0]))
            if pct != last_pct:
                last_pct = pct
                print(f"[PROGRESS] {pct}", flush=True)
        if buf_frames and not engine_shared.is_cancelled():
            hits.extend(det.detect_strobe_events(buf_frames, min_flashes_per_sec=int(preset["strobe_flashes_per_sec"])))
    finally:
        _stop_proc(proc)
    return hits


def _extract_scene_thumbnails(video_path: str, scenes: list[dict[str, Any]], thumbs_dir: str, fp: str) -> None:
    ffmpeg = engine_shared.resolve_ffmpeg()
    for sc in scenes:
        if engine_shared.is_cancelled():
            break
        fname = f"{fp}_{sc['id']}.jpg"
        out_path = os.path.join(thumbs_dir, fname)
        cmd = [
            ffmpeg, "-nostdin", "-y", "-v", "error",
            "-ss", f"{max(0.0, float(sc['peak_time'])):.3f}", "-i", video_path,
            "-frames:v", "1", "-vf", "scale=320:-2", "-q:v", "4", out_path,
        ]
        try:
            res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15, creationflags=engine_shared.SUBPROCESS_FLAGS)
            if res.returncode == 0 and os.path.isfile(out_path):
                sc["thumb_file"] = fname
        except (OSError, subprocess.SubprocessError):
            pass


def run_scene_scan_in_worker(cfg: dict[str, Any]) -> dict[str, Any]:
    """Scan a movie for nudity, violence/gore, and/or flashing strobe lights."""
    video_path = str(cfg.get("video_path") or "")
    if not os.path.isfile(video_path):
        raise FileNotFoundError(f"Video file not found: {video_path}")
    probe = engine_shared.probe_media(video_path)
    duration = float(probe.get("duration") or 0.0)
    sample_fps = max(0.25, min(4.0, float(cfg.get("sample_fps") or 1.0)))
    preset_name = str(cfg.get("sensitivity") or "balanced").lower()
    preset = det.get_sensitivity_preset(preset_name)
    default_action = str(cfg.get("default_action") or "auto")
    notes: list[str] = []

    nudity_sess = None
    nudity_size = 320
    nudity_used = ""
    if cfg.get("detect_nudity", True):
        np_path, nudity_size, nudity_used, note = _resolve_nudity_model(str(cfg.get("nudity_model") or "nudenet_320n"))
        if note:
            notes.append(note)
            print(f"INFO: {note}", flush=True)
        if np_path:
            nudity_sess = _load_ort_session(np_path)

    violence_sess = None
    if cfg.get("detect_violence", True):
        vp = model_manager.resolve_vision_model_path("vit_violence_int8")
        if vp:
            violence_sess = _load_ort_session(vp)
        else:
            msg = "ViT violence model not cached; skipping violence detection."
            notes.append(msg)
            print(f"INFO: {msg}", flush=True)

    hits: list[dict[str, Any]] = []
    frames_scanned = 0
    if nudity_sess is not None or violence_sess is not None:
        orig_dims = _probe_video_dims(video_path)
        print(f"INFO: Running ONNX visual scan at {sample_fps:.1f} fps...", flush=True)
        o_hits, frames_scanned = _run_onnx_scan_pass(video_path, duration, sample_fps, preset, nudity_sess, nudity_size, violence_sess, (5, 70), orig_dims=orig_dims)
        hits.extend(o_hits)
    if cfg.get("detect_strobe", True) and not engine_shared.is_cancelled():
        print("INFO: Running deterministic WCAG strobe flash scan (10 fps)...", flush=True)
        hits.extend(_run_strobe_pass(video_path, duration, preset, (70, 92) if (nudity_sess or violence_sess) else (5, 92)))

    if engine_shared.is_cancelled():
        return {"ok": False, "cancelled": True, "scenes": []}

    scenes = det.merge_frame_hits_to_scenes(hits, duration=duration, default_action=default_action)
    fp = _video_fingerprint(video_path)
    if scenes:
        print("[PROGRESS] 94", flush=True)
        _extract_scene_thumbnails(video_path, scenes, get_thumbs_dir(), fp)
    payload: dict[str, Any] = {
        "ok": True, "video_path": video_path, "fingerprint": fp, "duration": round(duration, 3),
        "sensitivity": preset_name, "nudity_model_used": nudity_used, "frames_scanned": frames_scanned,
        "notes": notes, "scanned_at": time.strftime("%Y-%m-%d %H:%M:%S"), "scenes": scenes,
    }
    save_cached_scan(video_path, payload)
    print("[PROGRESS] 100", flush=True)
    print(f"INFO: Scene Guard scan finished: {len(scenes)} flagged scene(s).", flush=True)
    return payload


def run_cli_worker(cfg_path: str) -> int:
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    res = run_scene_scan_in_worker(cfg)
    out_json = cfg.get("output_json")
    if out_json:
        tmp = f"{out_json}.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
        os.replace(tmp, out_json)
    return 0 if res.get("ok") else 1
