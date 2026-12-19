"""
HTDemucs AI Vocal Separation & Surgical Vocal-Only Muting coordinator.

Discovers:
  1. A Python runtime with PyTorch + Demucs 4.x + safetensors (preferring CUDA),
     checking the current Python, managed MovieMuter AI runtime, and local
     Python 3.10-3.13 installations so BOTH dev mode and frozen PyInstaller
     builds (`gui_muter.exe`) can run HTDemucs on GPU without bundling 2.5 GB
     of PyTorch inside the installer.
  2. Cached HTDemucs .safetensors checkpoints across `htdemucs_cache_dir`,
     `model_cache_dir`, `HF_HOME`, and the default HuggingFace hub cache.

Runs `demucs_worker.py` in an isolated subprocess with cooperative cancellation
via `engine_shared.register_active_process()` and real-time progress streaming.
"""

import glob
import json
import os
import subprocess
import sys
import tempfile
import threading
import engine_shared

_STATUS_LOCK = threading.Lock()
_CACHED_STATUS = None


def _get_worker_script_path():
    """Locate demucs_worker.py in dev mode or PyInstaller frozen bundle.

    In frozen builds, prefers the isolated `workers/demucs_worker.py` directory
    (which contains NO foreign Python 3.14 .pyd/.dll files).
    """
    candidates = []
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidates.append(os.path.join(meipass, "workers", "demucs_worker.py"))
        candidates.append(os.path.join(meipass, "demucs_worker.py"))
    if getattr(sys, "frozen", False):
        exe_dir = os.path.dirname(sys.executable)
        candidates.append(os.path.join(exe_dir, "_internal", "workers", "demucs_worker.py"))
        candidates.append(os.path.join(exe_dir, "workers", "demucs_worker.py"))
        candidates.append(os.path.join(exe_dir, "demucs_worker.py"))
        candidates.append(os.path.join(exe_dir, "_internal", "demucs_worker.py"))
    base_dir = os.path.dirname(os.path.abspath(__file__))
    candidates.append(os.path.join(base_dir, "demucs_worker.py"))
    for p in candidates:
        if os.path.isfile(p):
            return p
    return candidates[-1]


def _clean_subprocess_env():
    """Build a clean environment for spawning an external Python (e.g. Python 3.12 CUDA)
    from inside a frozen PyInstaller (Python 3.14) executable without DLL/sys.path contamination.
    """
    env = os.environ.copy()
    for bad_key in (
        "_MEIPASS2", "PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP",
        "TCL_LIBRARY", "TK_LIBRARY", "QT_PLUGIN_PATH", "QML2_IMPORT_PATH",
    ):
        env.pop(bad_key, None)

    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONSAFEPATH"] = "1"

    # Strip PyInstaller's _MEIPASS / _internal directories from PATH so Python 3.12
    # never picks up Python 3.14 DLLs when loading torch / ctypes / scipy.
    strip_dirs = set()
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        strip_dirs.add(os.path.normcase(os.path.abspath(meipass)))
    if getattr(sys, "frozen", False):
        exe_dir = os.path.dirname(sys.executable)
        strip_dirs.add(os.path.normcase(os.path.abspath(os.path.join(exe_dir, "_internal"))))

    if strip_dirs and "PATH" in env:
        cleaned_parts = []
        for part in env["PATH"].split(os.pathsep):
            if not part:
                continue
            norm_p = os.path.normcase(os.path.abspath(part))
            if norm_p in strip_dirs or any(norm_p.startswith(sd + os.sep) for sd in strip_dirs):
                continue
            cleaned_parts.append(part)
        env["PATH"] = os.pathsep.join(cleaned_parts)

    return env


def _load_user_cfg():
    try:
        with open(engine_shared.get_settings_path(), "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def get_htdemucs_cache_search_dirs():
    """Return existing HuggingFace hub cache directories to scan for HTDemucs checkpoints."""
    cfg = _load_user_cfg()
    candidates = []

    custom_ht = (cfg.get("htdemucs_cache_dir") or "").strip()
    if custom_ht:
        candidates.append(custom_ht)
        candidates.append(os.path.join(custom_ht, "hub"))

    for env_key in ("HUGGINGFACE_HUB_CACHE", "HF_HUB_CACHE"):
        val = (os.environ.get(env_key) or "").strip()
        if val:
            candidates.append(val)
    hf_home = (os.environ.get("HF_HOME") or "").strip()
    if hf_home:
        candidates.append(os.path.join(hf_home, "hub"))
        candidates.append(hf_home)

    custom_whisper = (cfg.get("model_cache_dir") or "").strip()
    if custom_whisper:
        candidates.append(custom_whisper)
        candidates.append(os.path.join(custom_whisper, "hub"))

    candidates.append(os.path.join(engine_shared.get_appdata_dir(), "models"))
    candidates.append(os.path.join(engine_shared.get_appdata_dir(), "models", "hub"))
    candidates.append(os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "hub"))

    seen = set()
    existing = []
    for p in candidates:
        if not p:
            continue
        ap = os.path.abspath(p)
        key = os.path.normcase(ap)
        if key not in seen and os.path.isdir(ap):
            seen.add(key)
            existing.append(ap)
    return existing


def find_htdemucs_models():
    """Locate locally cached HTDemucs & HTDemucs-ft .safetensors checkpoints.

    Returns dict:
      - base_model_path: 4-stem joint HTDemucs (955717e8.safetensors) — ideal for vocal removal
      - ft_vocals_model_path: fine-tuned vocals specialist (04573f0d.safetensors) — ideal for Step 1 extraction
      - cache_dir: directory containing the discovered models (or first valid cache dir)
    """
    dirs = get_htdemucs_cache_search_dirs()
    base_model_path = None
    ft_vocals_model_path = None
    best_cache_dir = dirs[0] if dirs else None

    for d in dirs:
        if not base_model_path:
            hits = glob.glob(os.path.join(d, "models--*--HTDemucs", "snapshots", "*", "955717e8.safetensors"))
            if not hits:
                hits = glob.glob(os.path.join(d, "models--*--HTDemucs", "snapshots", "*", "*.safetensors"))
            if hits:
                base_model_path = hits[0]
                best_cache_dir = d

        if not ft_vocals_model_path:
            hits = glob.glob(os.path.join(d, "models--*--HTDemucs-ft", "snapshots", "*", "04573f0d.safetensors"))
            if hits:
                ft_vocals_model_path = hits[0]
                best_cache_dir = d

        if base_model_path and ft_vocals_model_path:
            break

    return {
        "base_model_path": base_model_path,
        "ft_vocals_model_path": ft_vocals_model_path,
        "cache_dir": best_cache_dir,
    }


def _candidate_python_executables():
    """Return ordered list of candidate Python interpreters that may host PyTorch + Demucs."""
    cfg = _load_user_cfg()
    candidates = []

    custom_py = (cfg.get("demucs_python_path") or "").strip()
    if custom_py:
        candidates.append(custom_py)

    # Managed MovieMuter AI runtime (if installed)
    candidates.append(os.path.join(engine_shared.get_appdata_dir(), "ai_runtime", "Scripts", "python.exe"))

    # Current Python if running unfrozen
    if not getattr(sys, "frozen", False) and sys.executable:
        candidates.append(sys.executable)

    # Local Windows Python installs (3.12 / 3.11 / 3.13 / 3.10)
    local_app = os.environ.get("LOCALAPPDATA") or ""
    if local_app:
        for ver in ("Python312", "Python311", "Python313", "Python310"):
            candidates.append(os.path.join(local_app, "Programs", "Python", ver, "python.exe"))
        candidates.extend(glob.glob(os.path.join(local_app, "Python", "pythoncore-*", "python.exe")))

    for root in (r"C:\Python312", r"C:\Python311", r"C:\Python310", r"C:\Python313"):
        candidates.append(os.path.join(root, "python.exe"))

    # Query Windows py launcher if available
    try:
        res = subprocess.run(
            ["py", "-0p"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=3,
            creationflags=engine_shared.SUBPROCESS_FLAGS,
        )
        if res.returncode == 0 and res.stdout:
            for line in res.stdout.splitlines():
                parts = line.strip().split()
                if parts:
                    maybe_path = parts[-1]
                    if maybe_path.lower().endswith("python.exe"):
                        candidates.append(maybe_path)
    except Exception:
        pass

    seen = set()
    result = []
    for p in candidates:
        if not p:
            continue
        ap = os.path.abspath(p)
        key = os.path.normcase(ap)
        if key not in seen and os.path.isfile(ap):
            seen.add(key)
            result.append(ap)
    return result


def _probe_python_for_demucs(python_exe):
    """Probe a Python interpreter for torch + demucs + safetensors + scipy + CUDA."""
    probe_code = (
        "import json; "
        "import torch, demucs, safetensors, scipy; "
        "cuda = bool(torch.cuda.is_available()); "
        "gpu = torch.cuda.get_device_name(0) if cuda else ''; "
        "print(json.dumps({'ok': True, 'cuda': cuda, 'gpu': gpu, 'torch': torch.__version__}))"
    )
    try:
        res = subprocess.run(
            [python_exe, "-P", "-c", probe_code],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=_clean_subprocess_env(),
            timeout=15,
            creationflags=engine_shared.SUBPROCESS_FLAGS,
        )
        if res.returncode == 0 and res.stdout:
            for line in reversed(res.stdout.strip().splitlines()):
                line = line.strip()
                if line.startswith("{"):
                    data = json.loads(line)
                    if data.get("ok"):
                        return data
    except Exception:
        pass
    return None


def _get_probe_cache_path():
    return os.path.join(engine_shared.get_appdata_dir(), "htdemucs_probe_cache.json")


def _load_disk_probe_cache(worker_path):
    try:
        p = _get_probe_cache_path()
        if not os.path.isfile(p):
            return None
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict) or not data.get("available"):
            return None
        py_path = data.get("python_path") or ""
        if not py_path or not os.path.isfile(py_path):
            return None
        if not os.path.isfile(worker_path):
            return None
        models = find_htdemucs_models()
        data["worker_path"] = worker_path
        data["base_model_path"] = models["base_model_path"]
        data["ft_vocals_model_path"] = models["ft_vocals_model_path"]
        data["cache_dir"] = models["cache_dir"]
        return data
    except Exception:
        return None


def _save_disk_probe_cache(status):
    try:
        p = _get_probe_cache_path()
        tmp = p + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(status, f, indent=2)
        os.replace(tmp, p)
    except Exception:
        pass


def get_status(force_refresh=False):
    """Return cached HTDemucs availability & runtime/model details (uses disk cache for <2ms startup)."""
    global _CACHED_STATUS
    with _STATUS_LOCK:
        if _CACHED_STATUS is not None and not force_refresh:
            return dict(_CACHED_STATUS)

    worker_path = _get_worker_script_path()
    if not force_refresh:
        disk_cached = _load_disk_probe_cache(worker_path)
        if disk_cached is not None:
            with _STATUS_LOCK:
                _CACHED_STATUS = disk_cached
            return dict(disk_cached)

    models = find_htdemucs_models()
    best_py = None
    best_info = None

    if os.path.isfile(worker_path):
        for py_exe in _candidate_python_executables():
            info = _probe_python_for_demucs(py_exe)
            if info:
                if info.get("cuda"):
                    best_py = py_exe
                    best_info = info
                    break
                if best_py is None:
                    best_py = py_exe
                    best_info = info

    status = {
        "available": bool(best_py and os.path.isfile(worker_path)),
        "python_path": best_py,
        "has_cuda": bool(best_info.get("cuda")) if best_info else False,
        "gpu_name": (best_info.get("gpu") or "") if best_info else "",
        "torch_version": (best_info.get("torch") or "") if best_info else "",
        "worker_path": worker_path,
        "base_model_path": models["base_model_path"],
        "ft_vocals_model_path": models["ft_vocals_model_path"],
        "cache_dir": models["cache_dir"],
    }

    with _STATUS_LOCK:
        _CACHED_STATUS = status
    if status["available"]:
        _save_disk_probe_cache(status)
    return dict(status)


def clear_status_cache():
    global _CACHED_STATUS
    with _STATUS_LOCK:
        _CACHED_STATUS = None
    try:
        p = _get_probe_cache_path()
        if os.path.isfile(p):
            os.remove(p)
    except Exception:
        pass


def is_available():
    """Return True if an HTDemucs-capable Python runtime (torch + demucs + safetensors) is available."""
    return bool(get_status().get("available", False))


def _run_worker(job_cfg):
    """Execute demucs_worker.py in the discovered PyTorch+Demucs runtime with cancel support."""
    status = get_status()
    if not status.get("available"):
        print("WARNING: HTDemucs runtime not available (requires PyTorch + demucs).", flush=True)
        return False

    if engine_shared.is_cancelled():
        return False

    fd, cfg_path = tempfile.mkstemp(prefix="mm_demucs_", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(job_cfg, f)

        # Pass -P (safe path) + scrubbed environment so an external Python 3.12
        # runtime NEVER loads Python 3.14 .pyd/.dll files from PyInstaller's _internal dir!
        cmd = [status["python_path"], "-P", status["worker_path"], cfg_path]
        env = _clean_subprocess_env()

        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            env=env,
            creationflags=engine_shared.SUBPROCESS_FLAGS,
        )
        engine_shared.register_active_process(proc)
        try:
            for line in proc.stdout:
                print(line, end="", flush=True)
            proc.wait()
        finally:
            engine_shared.clear_active_process(proc)

        if engine_shared.is_cancelled():
            print("INFO: HTDemucs task cancelled by user.", flush=True)
            return False

        return proc.returncode == 0
    except Exception as e:
        print(f"WARNING: HTDemucs worker failed: {e}", flush=True)
        return False
    finally:
        try:
            if os.path.exists(cfg_path):
                os.remove(cfg_path)
        except Exception:
            pass


def separate_vocals(input_wav_path, output_wav_path, device="auto", target_sr=16000, progress_range=(6, 14)):
    """Isolate clean vocals from input_wav_path using HTDemucs (prefers HTDemucs-ft vocals
    specialist when cached) and write a mono target_sr (16 kHz) 16-bit PCM WAV.
    """
    status = get_status()
    if not status.get("available"):
        print("WARNING: HTDemucs unavailable (PyTorch + demucs not found). Using standard audio.", flush=True)
        return False

    if not os.path.exists(input_wav_path):
        print(f"ERROR: Vocal separation input not found: {input_wav_path}", flush=True)
        return False

    # Prefer HTDemucs-ft fine-tuned vocals specialist for maximum Whisper detection accuracy
    model_path = status.get("ft_vocals_model_path") or status.get("base_model_path")
    job_cfg = {
        "mode": "extract_vocals",
        "input_wav": input_wav_path,
        "output_wav": output_wav_path,
        "target_sr": int(target_sr),
        "device": device,
        "model_path": model_path,
        "cache_dir": status.get("cache_dir"),
        "progress_range": list(progress_range),
    }
    ok = _run_worker(job_cfg)
    return bool(ok and os.path.isfile(output_wav_path) and os.path.getsize(output_wav_path) > 44)


def separate_vocals_stream(
    input_media,
    output_wav_path,
    stream_index=0,
    dialogue_boost=False,
    audio_start_time=None,
    total_duration=0.0,
    fast_speech_gate=False,
    device="auto",
    target_sr=16000,
    progress_range=(6, 14),
):
    """Stream stereo audio directly from FFmpeg into batched FP16 HTDemucs (zero ~950 MB temp WAV!)."""
    status = get_status()
    if not status.get("available"):
        print("WARNING: HTDemucs unavailable (PyTorch + demucs not found). Using standard audio.", flush=True)
        return False
    if not input_media or not os.path.exists(input_media):
        print(f"ERROR: Vocal separation media not found: {input_media}", flush=True)
        return False

    model_path = status.get("ft_vocals_model_path") or status.get("base_model_path")
    job_cfg = {
        "mode": "extract_vocals_stream",
        "input_media": input_media,
        "stream_index": int(stream_index),
        "output_wav": output_wav_path,
        "target_sr": int(target_sr),
        "dialogue_boost": bool(dialogue_boost),
        "audio_start_time": audio_start_time,
        "total_duration": float(total_duration or 0.0),
        "fast_speech_gate": bool(fast_speech_gate),
        "device": device,
        "model_path": model_path,
        "cache_dir": status.get("cache_dir"),
        "ffmpeg_path": engine_shared.resolve_ffmpeg(),
        "progress_range": list(progress_range),
    }
    ok = _run_worker(job_cfg)
    return bool(ok and os.path.isfile(output_wav_path) and os.path.getsize(output_wav_path) > 44)


def mute_vocals_tracks_multi(
    input_media,
    stream_index,
    output_tracks,
    channels,
    sample_rate,
    channel_layout,
    encoder,
    bitrate,
    fade_duration=0.15,
    mute_mode="silence",
    bleep_style="1000hz",
    custom_bleep_wav=None,
    audio_start_time=None,
    total_duration=0.0,
    device="auto",
    progress_range=(75, 92),
):
    """Single-pass multi-version HTDemucs surgical vocal muting (1 decode + 1 model load for N version tracks!)."""
    status = get_status()
    if not status.get("available"):
        print("WARNING: HTDemucs unavailable for surgical vocal mute.", flush=True)
        return False
    if not output_tracks:
        return True
    if not any(t.get("mute_regions") for t in output_tracks):
        print("INFO: No mute regions provided for HTDemucs vocal muting; skipping worker.", flush=True)
        return False

    model_path = status.get("base_model_path") or status.get("ft_vocals_model_path")
    norm_tracks = [
        {
            "output_audio": t["output_audio"],
            "mute_regions": [[float(s), float(e), str(p)] for s, e, p in (t.get("mute_regions") or [])],
        }
        for t in output_tracks
    ]
    job_cfg = {
        "mode": "mute_vocals",
        "input_media": input_media,
        "stream_index": int(stream_index),
        "output_tracks": norm_tracks,
        "channels": int(channels),
        "sample_rate": int(sample_rate),
        "channel_layout": channel_layout or "",
        "encoder": encoder,
        "bitrate": int(bitrate) if bitrate else None,
        "fade_duration": float(fade_duration),
        "mute_mode": mute_mode or "silence",
        "bleep_style": bleep_style or "1000hz",
        "custom_bleep_wav": custom_bleep_wav or "",
        "audio_start_time": audio_start_time,
        "total_duration": float(total_duration or 0.0),
        "device": device,
        "model_path": model_path,
        "cache_dir": status.get("cache_dir"),
        "ffmpeg_path": engine_shared.resolve_ffmpeg(),
        "progress_range": list(progress_range),
    }
    ok = _run_worker(job_cfg)
    return bool(
        ok and all(
            os.path.isfile(t["output_audio"]) and os.path.getsize(t["output_audio"]) > 512
            for t in norm_tracks
        )
    )


def mute_vocals_track(
    input_media,
    stream_index,
    output_audio,
    channels,
    sample_rate,
    channel_layout,
    encoder,
    bitrate,
    mute_regions,
    fade_duration=0.15,
    mute_mode="silence",
    bleep_style="1000hz",
    custom_bleep_wav=None,
    audio_start_time=None,
    total_duration=0.0,
    device="auto",
    progress_range=(75, 92),
):
    """Surgically mute ONLY the vocals inside mute_regions across ALL channels using
    HTDemucs 4-stem joint separation + cross-channel Wiener suppression.
    """
    return mute_vocals_tracks_multi(
        input_media=input_media,
        stream_index=stream_index,
        output_tracks=[{"output_audio": output_audio, "mute_regions": mute_regions}],
        channels=channels,
        sample_rate=sample_rate,
        channel_layout=channel_layout,
        encoder=encoder,
        bitrate=bitrate,
        fade_duration=fade_duration,
        mute_mode=mute_mode,
        bleep_style=bleep_style,
        custom_bleep_wav=custom_bleep_wav,
        audio_start_time=audio_start_time,
        total_duration=total_duration,
        device=device,
        progress_range=progress_range,
    )


try:
    from PyQt5.QtCore import QThread as _QThread, pyqtSignal as _pyqtSignal
except Exception:
    _QThread = None
    _pyqtSignal = None

if _QThread is not None and _pyqtSignal is not None:
    class DemucsInstallThread(_QThread):
        """1-click installer creating %LOCALAPPDATA%\\MovieMuter\\ai_runtime with PyTorch + Demucs."""
        status = _pyqtSignal(str)
        progress = _pyqtSignal(int)
        install_finished = _pyqtSignal(bool, str)

        def _run_interruptible(self, cmd, env, timeout_sec=1200):
            """Run a pip/venv subprocess with cooperative cancellation polling."""
            import time as _t
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=env,
                creationflags=engine_shared.SUBPROCESS_FLAGS,
            )
            t0 = _t.time()
            while proc.poll() is None:
                if self.isInterruptionRequested() or (_t.time() - t0) > timeout_sec:
                    try:
                        proc.terminate()
                        proc.wait(timeout=3)
                    except Exception:
                        try:
                            proc.kill()
                        except Exception:
                            pass
                    return -1, "Cancelled or timed out."
                self.msleep(250)
            out = ""
            try:
                out = proc.stdout.read() or ""
            except Exception:
                pass
            return proc.returncode, out

        def _pick_base_python(self, rt_dir):
            """Prefer Python 3.12 / 3.11 / 3.10 (full PyTorch CUDA wheel support) and skip ai_runtime itself."""
            rt_norm = os.path.normcase(os.path.abspath(rt_dir))
            cands = [
                c for c in _candidate_python_executables()
                if os.path.isfile(c) and not os.path.normcase(os.path.abspath(c)).startswith(rt_norm)
            ]
            def _rank(p):
                pl = p.lower()
                for idx, tag in enumerate(("python312", "3.12", "python311", "3.11", "python310", "3.10", "python313", "3.13")):
                    if tag in pl:
                        return idx
                return 50
            cands.sort(key=_rank)
            return cands[0] if cands else None

        def run(self):
            try:
                rt_dir = os.path.join(engine_shared.get_appdata_dir(), "ai_runtime")
                rt_py = os.path.join(rt_dir, "Scripts", "python.exe")
                base_py = self._pick_base_python(rt_dir)
                if not base_py and not os.path.isfile(rt_py):
                    self.install_finished.emit(
                        False,
                        "No local Python 3.10–3.12 interpreter was found.\n"
                        "Install Python 3.12 from python.org (or winget install Python.Python.3.12) and retry.",
                    )
                    return

                env = _clean_subprocess_env()

                self.progress.emit(10)
                if not os.path.isfile(rt_py):
                    self.status.emit(f"Creating isolated AI runtime at {rt_dir}...")
                    rc, out = self._run_interruptible([base_py, "-m", "venv", rt_dir], env, timeout_sec=180)
                    if self.isInterruptionRequested():
                        self.install_finished.emit(False, "Cancelled.")
                        return
                    if rc != 0 or not os.path.isfile(rt_py):
                        self.install_finished.emit(False, f"Failed creating venv:\n{out[-400:]}")
                        return

                self.progress.emit(30)
                self.status.emit("Installing PyTorch CUDA (this may take a few minutes)...")
                rc, out = self._run_interruptible(
                    [
                        rt_py, "-m", "pip", "install", "--upgrade",
                        "torch", "torchaudio",
                        "--index-url", "https://download.pytorch.org/whl/cu128",
                    ],
                    env,
                    timeout_sec=1200,
                )
                if self.isInterruptionRequested():
                    self.install_finished.emit(False, "Cancelled.")
                    return
                if rc != 0:
                    self.status.emit("CUDA wheel unavailable for this Python; trying standard PyTorch...")
                    rc, out = self._run_interruptible(
                        [rt_py, "-m", "pip", "install", "--upgrade", "torch", "torchaudio"],
                        env,
                        timeout_sec=1200,
                    )
                    if self.isInterruptionRequested():
                        self.install_finished.emit(False, "Cancelled.")
                        return
                    if rc != 0:
                        self.install_finished.emit(False, f"PyTorch install failed:\n{out[-400:]}")
                        return

                self.progress.emit(75)
                self.status.emit("Installing Demucs 4.1.0, safetensors, and SciPy...")
                rc2, out2 = self._run_interruptible(
                    [rt_py, "-m", "pip", "install", "--upgrade", "demucs==4.1.0", "safetensors", "scipy"],
                    env,
                    timeout_sec=600,
                )
                if self.isInterruptionRequested():
                    self.install_finished.emit(False, "Cancelled.")
                    return
                if rc2 != 0:
                    self.install_finished.emit(False, f"Demucs install failed:\n{out2[-400:]}")
                    return

                self.progress.emit(95)
                self.status.emit("Verifying HTDemucs AI Engine...")
                clear_status_cache()
                st = get_status(force_refresh=True)
                self.progress.emit(100)
                if st.get("available"):
                    gpu_txt = f" ({st['gpu_name']})" if st.get("gpu_name") else " (CPU)"
                    self.install_finished.emit(True, f"HTDemucs AI Engine installed successfully{gpu_txt}!")
                else:
                    self.install_finished.emit(False, "Installation finished, but runtime verification failed.")
            except Exception as e:
                self.install_finished.emit(False, str(e))
