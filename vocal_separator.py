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


SEPARATOR_ENGINES = [
    {
        "id": "bandit_dnr",
        "name": "Cinema DnR — Bandit-64",
        "short_name": "Cinema DnR (Bandit-64)",
        "category": "cinema_dnr",
        "model_id": "bandit_dnr",
        "benchmark": "64-band DnR (Speech/FX/Music) · 142 MB",
        "recommended_for": "Best overall Movies & TV Shows",
        "description": "Trained directly on film/TV mixes to split Spoken Dialogue, Music, and Sound Effects.",
        "pros": [
            "Separates spoken dialogue from music & SFX so gunfire/explosions stay intact",
            "Distinguishes background sung lyrics from spoken profanity",
        ],
        "cons": [
            "Heavier than HTDemucs on full-movie extraction (still fast on mute windows)",
        ],
    },
    {
        "id": "dbs_tiger_dnr",
        "name": "Cinema DnR — DBS-TIGER",
        "short_name": "Cinema DnR (DBS-TIGER)",
        "category": "cinema_dnr",
        "model_id": "dbs_tiger_dnr",
        "benchmark": "15.90 dB Speech SI-SDR · 3.9 MB",
        "recommended_for": "Fastest Cinema Filtering / Express Mode / CPU",
        "description": "Ultra-light 1.0M-parameter Dynamic Band Splitting 3-stem cinema model.",
        "pros": [
            "Tiny 3.9 MB download with 15.90 dB dialogue isolation on DnR v2",
            "Runs fast even on older GPUs, laptops, or CPUs",
        ],
        "cons": [
            "Slightly lower music/SFX fidelity than Bandit-64 on dense orchestral mixes",
        ],
    },
    {
        "id": "bs_roformer",
        "name": "BS-RoFormer Vocals (viperx)",
        "short_name": "BS-RoFormer",
        "category": "music_vocal",
        "model_id": "bs_roformer",
        "benchmark": "12.97 dB Vocal SDR · 610 MB",
        "recommended_for": "Music/Song Muting, Musicals & Hardest Bleed",
        "description": "Top-tier band-split RoPE transformer trained for pure vocal isolation.",
        "pros": [
            "Highest raw vocal isolation (+3.8 dB SDR over HTDemucs)",
            "Removes faint reverberant speech echoes over loud soundtracks",
        ],
        "cons": [
            "610 MB download and higher VRAM/GPU compute",
            "Treats sung lyrics the same as spoken dialogue",
        ],
    },
    {
        "id": "mel_band_roformer",
        "name": "Mel-Band RoFormer Vocals (viperx)",
        "short_name": "Mel-Band RoFormer",
        "category": "music_vocal",
        "model_id": "mel_band_roformer",
        "benchmark": "11.43 dB Vocal SDR · 961 MB",
        "recommended_for": "Smooth Backing Music & Soundtrack Preservation",
        "description": "Perceptual overlapping mel-band transformer producing smooth instrumentals.",
        "pros": [
            "Smoothest, lowest-artifact music bed after removing vocals",
            "Strong vocal separation on dense pop/rock/film scores",
        ],
        "cons": [
            "Largest download (961 MB) and heaviest GPU memory use",
            "Treats sung lyrics the same as spoken dialogue",
        ],
    },
    {
        "id": "htdemucs",
        "name": "HTDemucs (4-Stem)",
        "short_name": "HTDemucs AI",
        "category": "htdemucs",
        "model_id": "htdemucs",
        "benchmark": "~9.0 dB Vocal SDR · 84 MB",
        "recommended_for": "Fast All-Rounder & Default Built-In Engine",
        "description": "Meta's fast hybrid 4-stem music separator (vocals/drums/bass/other).",
        "pros": [
            "Small 84 MB model and ~73x real-time on RTX 3060",
            "Uses HTDemucs-ft vocals specialist automatically when cached",
        ],
        "cons": [
            "Trained on music rather than film SFX (gunshots/explosions can bleed slightly)",
        ],
    },
]

_ENGINE_BY_ID = {e["id"]: e for e in SEPARATOR_ENGINES}


def get_separator_engine_info(engine_id):
    eid = (engine_id or "htdemucs").strip().lower()
    return dict(_ENGINE_BY_ID.get(eid, _ENGINE_BY_ID["htdemucs"]))


def _first_match(patterns):
    for pat in patterns:
        hits = sorted(glob.glob(pat))
        if hits:
            return hits[0]
    return None


def find_separator_models():
    """Locate locally cached checkpoints/configs for all 5 separation engines."""
    dirs = get_htdemucs_cache_search_dirs()
    ht = find_htdemucs_models()
    engines = {
        "htdemucs": {
            "available": bool(ht["base_model_path"] or ht["ft_vocals_model_path"]),
            "model_path": ht["base_model_path"] or ht["ft_vocals_model_path"],
            "ft_model_path": ht["ft_vocals_model_path"],
            "config_path": None,
        },
        "bandit_dnr": {"available": False, "model_path": None, "config_path": None},
        "dbs_tiger_dnr": {"available": False, "model_path": None, "config_path": None},
        "bs_roformer": {"available": False, "model_path": None, "config_path": None},
        "mel_band_roformer": {"available": False, "model_path": None, "config_path": None},
    }

    for d in dirs:
        if not engines["bandit_dnr"]["available"]:
            mp = _first_match([
                os.path.join(d, "models--kwatcharasupat--bandit-ojsp2023-musical64", "snapshots", "*", "model.safetensors"),
            ])
            if mp:
                cp = os.path.join(os.path.dirname(mp), "config.json")
                engines["bandit_dnr"] = {
                    "available": True,
                    "model_path": mp,
                    "config_path": cp if os.path.isfile(cp) else None,
                }

        if not engines["dbs_tiger_dnr"]["available"]:
            mp = _first_match([
                os.path.join(d, "models--JusperLee--DBS-TIGER-DnR", "snapshots", "*", "model.safetensors"),
            ])
            if mp:
                cp = os.path.join(os.path.dirname(mp), "config.json")
                engines["dbs_tiger_dnr"] = {
                    "available": True,
                    "model_path": mp,
                    "config_path": cp if os.path.isfile(cp) else None,
                }

        if not engines["bs_roformer"]["available"]:
            mp = _first_match([
                os.path.join(d, "models--AEmotionStudio--roformer-models", "snapshots", "*", "bs_roformer", "vocals_viperx", "model.safetensors"),
            ])
            if mp:
                cp = os.path.join(os.path.dirname(mp), "config.yaml")
                if os.path.isfile(cp):
                    engines["bs_roformer"] = {
                        "available": True,
                        "model_path": mp,
                        "config_path": cp,
                    }

        if not engines["mel_band_roformer"]["available"]:
            mp = _first_match([
                os.path.join(d, "models--AEmotionStudio--roformer-models", "snapshots", "*", "mel_band_roformer", "vocals_viperx", "model.safetensors"),
            ])
            if mp:
                cp = os.path.join(os.path.dirname(mp), "config.yaml")
                if os.path.isfile(cp):
                    engines["mel_band_roformer"] = {
                        "available": True,
                        "model_path": mp,
                        "config_path": cp,
                    }

    return engines


DEFAULT_FALLBACK_ORDER = ("bandit_dnr", "dbs_tiger_dnr", "bs_roformer", "mel_band_roformer", "htdemucs")


def _engine_model_paths(engine_id, eng_map, ht_info, for_extraction=False):
    if engine_id == "htdemucs":
        mp = (
            (ht_info.get("ft_vocals_model_path") or ht_info.get("base_model_path"))
            if for_extraction
            else (ht_info.get("base_model_path") or ht_info.get("ft_vocals_model_path"))
        )
        return mp, None
    entry = eng_map.get(engine_id) or {}
    if entry.get("available") and entry.get("model_path"):
        return entry["model_path"], entry.get("config_path")
    return None, None


def resolve_separator_engine(requested_engine=None, for_extraction=False, fallback_order=None):
    """Resolve requested separator engine with active-model-first dynamic fallback.

    Returns (engine_id, display_name, model_path, config_path, fallback_note).
    """
    user_active = (_load_user_cfg().get("vocal_separator_engine") or "htdemucs").strip().lower()
    if user_active not in _ENGINE_BY_ID:
        user_active = "htdemucs"
    req_id = user_active if requested_engine is None else (requested_engine or user_active).strip().lower()
    if req_id not in _ENGINE_BY_ID:
        req_id = user_active

    eng_map = find_separator_models()
    ht_info = find_htdemucs_models()

    req_mp, req_cp = _engine_model_paths(req_id, eng_map, ht_info, for_extraction=for_extraction)
    if req_mp:
        return req_id, _ENGINE_BY_ID[req_id]["short_name"], req_mp, req_cp, ""

    candidates = []
    for cid in (user_active, *(fallback_order or DEFAULT_FALLBACK_ORDER)):
        c_norm = (cid or "").strip().lower()
        if c_norm in _ENGINE_BY_ID and c_norm != req_id and c_norm not in candidates:
            candidates.append(c_norm)

    req_name = _ENGINE_BY_ID[req_id]["name"]
    for cid in candidates:
        c_mp, c_cp = _engine_model_paths(cid, eng_map, ht_info, for_extraction=for_extraction)
        if c_mp:
            c_short = _ENGINE_BY_ID[cid]["short_name"]
            note = (
                f"INFO: {req_name} is not downloaded yet; falling back to {c_short} "
                f"(download it in Settings → AI & Runtimes)."
            )
            return cid, c_short, c_mp, c_cp, note

    if req_id == "htdemucs":
        return "htdemucs", _ENGINE_BY_ID["htdemucs"]["short_name"], None, None, ""
    fallback_note = (
        f"INFO: {req_name} is not downloaded yet; falling back to HTDemucs "
        f"(download it in Settings → AI & Runtimes)."
    )
    return "htdemucs", _ENGINE_BY_ID["htdemucs"]["short_name"], None, None, fallback_note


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
    except (OSError, subprocess.SubprocessError):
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
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError, ValueError):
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
        data["engines"] = find_separator_models()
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
    except OSError:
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
        "engines": find_separator_models(),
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
    except OSError:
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
        except OSError:
            pass


def separate_vocals(input_wav_path, output_wav_path, device="auto", target_sr=16000, progress_range=(6, 14), engine=None):
    """Isolate clean vocals/dialogue from input_wav_path using the configured separation engine
    and write a mono target_sr (16 kHz) 16-bit PCM WAV.
    """
    status = get_status()
    if not status.get("available"):
        print("WARNING: AI vocal separation runtime unavailable (PyTorch + demucs not found). Using standard audio.", flush=True)
        return False

    if not os.path.exists(input_wav_path):
        print(f"ERROR: Vocal separation input not found: {input_wav_path}", flush=True)
        return False

    engine_id, _disp, model_path, config_path, fallback_note = resolve_separator_engine(engine, for_extraction=True)
    if fallback_note:
        print(fallback_note, flush=True)
    job_cfg = {
        "mode": "extract_vocals",
        "separator_engine": engine_id,
        "input_wav": input_wav_path,
        "output_wav": output_wav_path,
        "target_sr": int(target_sr),
        "device": device,
        "model_path": model_path,
        "config_path": config_path,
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
    engine=None,
):
    """Stream stereo audio directly from FFmpeg into the configured separation engine (zero ~950 MB temp WAV!)."""
    status = get_status()
    if not status.get("available"):
        print("WARNING: AI vocal separation runtime unavailable (PyTorch + demucs not found). Using standard audio.", flush=True)
        return False
    if not input_media or not os.path.exists(input_media):
        print(f"ERROR: Vocal separation media not found: {input_media}", flush=True)
        return False

    engine_id, _disp, model_path, config_path, fallback_note = resolve_separator_engine(engine, for_extraction=True)
    if fallback_note:
        print(fallback_note, flush=True)
    job_cfg = {
        "mode": "extract_vocals_stream",
        "separator_engine": engine_id,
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
        "config_path": config_path,
        "cache_dir": status.get("cache_dir"),
        "ffmpeg_path": engine_shared.resolve_ffmpeg(),
        "progress_range": list(progress_range),
    }
    ok = _run_worker(job_cfg)
    return bool(ok and os.path.isfile(output_wav_path) and os.path.getsize(output_wav_path) > 44)


def separate_stems(
    input_media,
    dialogue_wav,
    bed_wav,
    *,
    stream_index=0,
    start_sec=None,
    end_sec=None,
    audio_start_time=None,
    total_duration=0.0,
    device="auto",
    progress_range=(5, 35),
    engine=None,
):
    """Export stereo 44.1 kHz dialogue_wav and accompaniment bed_wav for dubbing."""
    status = get_status()
    if not status.get("available"):
        print("WARNING: AI stem separation runtime unavailable (PyTorch runtime not found).", flush=True)
        return False
    if not input_media or not os.path.exists(input_media):
        print(f"ERROR: Stem separation input not found: {input_media}", flush=True)
        return False

    engine_id, _disp, model_path, config_path, fallback_note = resolve_separator_engine(
        engine, for_extraction=False
    )
    if fallback_note:
        print(fallback_note, flush=True)
    job_cfg = {
        "mode": "separate_stems",
        "separator_engine": engine_id,
        "input_media": input_media,
        "stream_index": int(stream_index),
        "dialogue_wav": dialogue_wav,
        "bed_wav": bed_wav,
        "start_sec": float(start_sec) if start_sec is not None else None,
        "end_sec": float(end_sec) if end_sec is not None else None,
        "audio_start_time": audio_start_time,
        "total_duration": float(total_duration or 0.0),
        "device": device,
        "model_path": model_path,
        "config_path": config_path,
        "cache_dir": status.get("cache_dir"),
        "ffmpeg_path": engine_shared.resolve_ffmpeg(),
        "progress_range": list(progress_range),
    }
    ok = _run_worker(job_cfg)
    return bool(
        ok
        and os.path.isfile(dialogue_wav)
        and os.path.getsize(dialogue_wav) > 44
        and os.path.isfile(bed_wav)
        and os.path.getsize(bed_wav) > 44
    )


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
    engine=None,
):
    """Single-pass multi-version surgical vocal/dialogue muting (1 decode + 1 model load for N version tracks!)."""
    status = get_status()
    if not status.get("available"):
        print("WARNING: AI separation runtime unavailable for surgical vocal mute.", flush=True)
        return False
    if not output_tracks:
        return True
    if not any(t.get("mute_regions") for t in output_tracks):
        print("INFO: No mute regions provided for AI vocal muting; skipping worker.", flush=True)
        return False

    engine_id, _disp, model_path, config_path, fallback_note = resolve_separator_engine(engine, for_extraction=False)
    if fallback_note:
        print(fallback_note, flush=True)
    norm_tracks = [
        {
            "output_audio": t["output_audio"],
            "mute_regions": [[float(s), float(e), str(p)] for s, e, p in (t.get("mute_regions") or [])],
        }
        for t in output_tracks
    ]
    job_cfg = {
        "mode": "mute_vocals",
        "separator_engine": engine_id,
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
        "config_path": config_path,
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
    engine=None,
):
    """Surgically mute ONLY the vocals/dialogue inside mute_regions across ALL channels."""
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
        engine=engine,
    )


def _run_interruptible_cmd(cmd, env, is_cancelled, timeout_sec=1200):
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
        if is_cancelled() or (_t.time() - t0) > timeout_sec:
            try:
                proc.terminate()
                proc.wait(timeout=3)
            except (OSError, subprocess.SubprocessError):
                try:
                    proc.kill()
                except OSError:
                    pass
            return -1, "Cancelled or timed out."
        _t.sleep(0.25)
    out = ""
    try:
        out = proc.stdout.read() or ""
    except (OSError, ValueError):
        pass
    return proc.returncode, out


def _pick_base_python(rt_dir):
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


def install_htdemucs_runtime(on_progress=None, on_status=None, is_cancelled=None):
    """1-click installer creating %LOCALAPPDATA%\\MovieMuter\\ai_runtime with PyTorch + Demucs.

    Returns (ok: bool, message: str).
    """
    emit_prog = on_progress or (lambda _p: None)
    emit_stat = on_status or (lambda _m: None)
    cancelled = is_cancelled or (lambda: False)

    try:
        rt_dir = os.path.join(engine_shared.get_appdata_dir(), "ai_runtime")
        rt_py = os.path.join(rt_dir, "Scripts", "python.exe")
        base_py = _pick_base_python(rt_dir)
        if not base_py and not os.path.isfile(rt_py):
            return (
                False,
                "No local Python 3.10–3.12 interpreter was found.\n"
                "Install Python 3.12 from python.org (or winget install Python.Python.3.12) and retry.",
            )

        env = _clean_subprocess_env()

        emit_prog(10)
        if not os.path.isfile(rt_py):
            emit_stat(f"Creating isolated AI runtime at {rt_dir}...")
            rc, out = _run_interruptible_cmd([base_py, "-m", "venv", rt_dir], env, cancelled, timeout_sec=180)
            if cancelled():
                return False, "Cancelled."
            if rc != 0 or not os.path.isfile(rt_py):
                return False, f"Failed creating venv:\n{out[-400:]}"

        emit_prog(30)
        emit_stat("Installing PyTorch CUDA (this may take a few minutes)...")
        rc, out = _run_interruptible_cmd(
            [
                rt_py, "-m", "pip", "install", "--upgrade",
                "torch", "torchaudio",
                "--index-url", "https://download.pytorch.org/whl/cu128",
            ],
            env,
            cancelled,
            timeout_sec=1200,
        )
        if cancelled():
            return False, "Cancelled."
        if rc != 0:
            emit_stat("CUDA wheel unavailable for this Python; trying standard PyTorch...")
            rc, out = _run_interruptible_cmd(
                [rt_py, "-m", "pip", "install", "--upgrade", "torch", "torchaudio"],
                env,
                cancelled,
                timeout_sec=1200,
            )
            if cancelled():
                return False, "Cancelled."
            if rc != 0:
                return False, f"PyTorch install failed:\n{out[-400:]}"

        emit_prog(75)
        emit_stat("Installing Demucs 4.1.0, safetensors, SciPy, einops, and PyYAML...")
        rc2, out2 = _run_interruptible_cmd(
            [rt_py, "-m", "pip", "install", "--upgrade", "demucs==4.1.0", "safetensors", "scipy", "einops", "pyyaml"],
            env,
            cancelled,
            timeout_sec=600,
        )
        if cancelled():
            return False, "Cancelled."
        if rc2 != 0:
            return False, f"Demucs install failed:\n{out2[-400:]}"

        emit_prog(95)
        emit_stat("Verifying HTDemucs AI Engine...")
        clear_status_cache()
        st = get_status(force_refresh=True)
        emit_prog(100)
        if st.get("available"):
            gpu_txt = f" ({st['gpu_name']})" if st.get("gpu_name") else " (CPU)"
            return True, f"HTDemucs AI Engine installed successfully{gpu_txt}!"
        return False, "Installation finished, but runtime verification failed."
    except Exception as e:
        return False, str(e)
