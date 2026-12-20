import os
import sys
import re
import glob
import hashlib
import shutil
import subprocess
import threading
import json
import wave

# Global handle & cooperative cancellation state for the active subprocess
_proc_lock = threading.Lock()
active_process = None
cancel_event = threading.Event()

SUBPROCESS_FLAGS = 0x08000000 if sys.platform == "win32" else 0

REQUIRED_CUDA_DLLS = [
    "cublas64_12.dll",
    "cublasLt64_12.dll",
    "cudnn_ops64_9.dll",
    "cudnn64_9.dll",
    "cudnn_cnn64_9.dll",
    "cudart64_12.dll",
]

# Structured exit codes for transcription subprocesses so parent never
# blindly retries on CPU after user cancel or host MemoryError.
EXIT_CUDA_ERROR = 20
EXIT_HOST_OOM = 21
EXIT_CANCELLED = 22


def reset_cancel():
    """Clear the cancellation flag before starting a new job."""
    cancel_event.clear()


def is_cancelled():
    """Return True if the user requested cancellation of the active job."""
    return cancel_event.is_set()


def register_active_process(proc):
    """Thread-safely record the currently running subprocess."""
    global active_process
    with _proc_lock:
        active_process = proc


def clear_active_process(proc=None):
    """Thread-safely clear the active subprocess handle."""
    global active_process
    with _proc_lock:
        if proc is None or active_process is proc:
            active_process = None


def stop_active_process():
    """Request cooperative cancellation and terminate the active subprocess."""
    global active_process
    cancel_event.set()
    with _proc_lock:
        proc = active_process
        active_process = None
    if proc is not None:
        try:
            print("INFO: Task cancelled! Terminating subprocess...", flush=True)
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except Exception:
                try:
                    proc.kill()
                    proc.wait(timeout=2)
                except Exception:
                    pass
            return True
        except Exception as e:
            print(f"ERROR: Could not terminate process: {e}", flush=True)
    return False


def get_appdata_dir():
    """Returns the persistent AppData folder for MovieMuter."""
    appdata = os.environ.get("LOCALAPPDATA")
    if appdata:
        folder = os.path.join(appdata, "MovieMuter")
        os.makedirs(folder, exist_ok=True)
        return folder

    if getattr(sys, "frozen", False):
        return os.path.dirname(sys.executable)
    return os.path.dirname(os.path.abspath(__file__))


def get_settings_path():
    """Returns the path to the persistent settings.json."""
    return os.path.join(get_appdata_dir(), "settings.json")


def get_timestamps_dir():
    """Returns the path to the persistent timestamps folder."""
    folder = os.path.join(get_appdata_dir(), "timestamps")
    os.makedirs(folder, exist_ok=True)
    return folder


def get_logs_dir():
    """Returns the persistent Logs directory inside AppData."""
    folder = os.path.join(get_appdata_dir(), "Logs")
    os.makedirs(folder, exist_ok=True)
    return folder


def get_cuda_search_paths():
    """Returns existing candidate folders where CUDA DLLs may live."""
    candidates = []
    base_dir = os.path.dirname(os.path.abspath(__file__))
    candidates.extend([
        base_dir,
        os.path.join(base_dir, "_internal"),
        os.path.join(base_dir, "cuda_libs"),
        os.path.join(base_dir, "_internal", "cuda_libs"),
        os.path.join(base_dir, ".."),
        os.path.join(base_dir, "..", "cuda_libs"),
        os.path.join(get_appdata_dir(), "cuda_libs"),
    ])
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidates.append(meipass)

    seen = set()
    result = []
    for p in candidates:
        ap = os.path.abspath(p)
        key = os.path.normcase(ap)
        if key not in seen and os.path.isdir(ap):
            seen.add(key)
            result.append(ap)
    return result


def inject_cuda_dlls():
    """Register directories containing CUDA DLLs before importing CTranslate2/Whisper."""
    paths = get_cuda_search_paths()
    complete_dirs = []
    partial_dirs = []

    for ap in paths:
        try:
            entries = {
                f.lower()
                for f in os.listdir(ap)
                if os.path.isfile(os.path.join(ap, f))
            }
            if all(dll.lower() in entries for dll in REQUIRED_CUDA_DLLS):
                complete_dirs.append(ap)
            elif any(f.startswith("cublas64") for f in entries):
                partial_dirs.append(ap)
        except Exception as e:
            print(f"DEBUG: Could not scan {ap}: {e}", flush=True)

    target_dirs = complete_dirs if complete_dirs else partial_dirs
    current_path_parts = [
        os.path.normcase(os.path.abspath(p))
        for p in os.environ.get("PATH", "").split(os.pathsep)
        if p
    ]
    for ap in target_dirs:
        print(f"DEBUG: Injecting DLL directory: {ap}", flush=True)
        if hasattr(os, "add_dll_directory"):
            try:
                os.add_dll_directory(ap)
            except Exception:
                pass
        if os.path.normcase(ap) not in current_path_parts:
            os.environ["PATH"] = ap + os.pathsep + os.environ.get("PATH", "")
            current_path_parts.insert(0, os.path.normcase(ap))


def load_wav_16k_mono_float32(wav_path):
    """Fast direct loader for 16 kHz mono 16-bit PCM WAV into 1D float32 numpy array.

    Avoids PyAV decode_audio overhead & extra memory buffering.
    Returns None if the WAV is not 16 kHz mono 16-bit PCM (caller falls back to path).
    """
    if not wav_path or not os.path.exists(wav_path):
        return None
    try:
        import numpy as np
        with wave.open(wav_path, "rb") as wf:
            if wf.getnchannels() != 1 or wf.getsampwidth() != 2 or wf.getframerate() != 16000:
                return None
            n_frames = wf.getnframes()
            if n_frames <= 0:
                return np.zeros(0, dtype=np.float32)
            raw = wf.readframes(n_frames)
        return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    except Exception:
        return None


def install_chunked_feature_extractor(model, chunk_seconds=30):
    """Patch a faster_whisper WhisperModel's FeatureExtractor to compute STFT + Mel
    spectrograms in small chunks instead of allocating multi-GiB arrays for long movies.

    Fixes NumPy 2.x _pocketfft float64 upcast OOM (~5.85 GiB peak -> < 250 MB total,
    < 10 MB STFT scratch) while producing mathematically identical log-Mel features.
    """
    import numpy as np

    fe = getattr(model, "feature_extractor", None)
    if fe is None or getattr(fe, "_mm_chunked_patched", False):
        return

    orig_call = fe.__call__
    block_frames = max(100, int(chunk_seconds * fe.sampling_rate // fe.hop_length))

    def _chunked_call(waveform: np.ndarray, padding=160, chunk_length=None):
        if chunk_length is not None:
            fe.n_samples = chunk_length * fe.sampling_rate
            fe.nb_max_frames = fe.n_samples // fe.hop_length

        # Batched 2D inputs or short clips (<= 30s) use tiny RAM already; delegate directly.
        if waveform.ndim != 1 or waveform.shape[0] <= fe.sampling_rate * chunk_seconds:
            return orig_call(waveform, padding=padding, chunk_length=chunk_length)

        if waveform.dtype != np.float32:
            waveform = waveform.astype(np.float32, copy=False)
        else:
            waveform = np.ascontiguousarray(waveform)

        n_fft = fe.n_fft
        hop_length = fe.hop_length
        pad_amount = n_fft // 2
        pad_right = int(padding) if padding else 0
        L0 = waveform.shape[0]
        L_w = L0 + pad_right

        if L_w <= pad_amount + 1:
            return orig_call(waveform, padding=padding, chunk_length=chunk_length)

        # Total reflect-padded length: [left_reflect(pad_amount), waveform(L0), zeros(pad_right), right_reflect(pad_amount)]
        total_len = L_w + 2 * pad_amount
        n_frames = 1 + (total_len - n_fft) // hop_length
        # faster_whisper slices stft[..., :-1], so output has n_frames - 1 columns
        out_frames = n_frames - 1
        if out_frames <= 0:
            return np.empty((fe.mel_filters.shape[0], 0), dtype=np.float32)

        # Tiny boundary pads (200 samples each) — avoids copying the 400 MB 1D waveform!
        left_pad = waveform[pad_amount:0:-1].copy()
        tail_needed = pad_amount + 2
        tail_src_start = max(0, L0 - tail_needed)
        tail_w = np.concatenate([
            waveform[tail_src_start:],
            np.zeros(pad_right, dtype=np.float32),
        ])
        right_pad = tail_w[-2 : -(pad_amount + 2) : -1].copy()

        window = np.hanning(n_fft + 1)[:-1].astype(np.float32)
        mel_filters = fe.mel_filters
        n_mels = mel_filters.shape[0]
        log_spec = np.empty((n_mels, out_frames), dtype=np.float32)
        max_val = -np.inf

        def _slice_padded(s0, s1):
            # Interior fast-path: 100% zero-copy view directly into waveform
            if s0 >= pad_amount and s1 <= pad_amount + L0:
                return waveform[s0 - pad_amount : s1 - pad_amount]
            parts = []
            # 1. Left reflect [0, pad_amount)
            a, b = max(s0, 0), min(s1, pad_amount)
            if b > a:
                parts.append(left_pad[a:b])
            # 2. Waveform [pad_amount, pad_amount + L0)
            a, b = max(s0, pad_amount), min(s1, pad_amount + L0)
            if b > a:
                parts.append(waveform[a - pad_amount : b - pad_amount])
            # 3. Trailing zero padding [pad_amount + L0, pad_amount + L_w)
            a, b = max(s0, pad_amount + L0), min(s1, pad_amount + L_w)
            if b > a:
                parts.append(np.zeros(b - a, dtype=np.float32))
            # 4. Right reflect [pad_amount + L_w, total_len)
            a, b = max(s0, pad_amount + L_w), min(s1, total_len)
            if b > a:
                parts.append(right_pad[a - (pad_amount + L_w) : b - (pad_amount + L_w)])
            return np.concatenate(parts) if len(parts) > 1 else parts[0]

        for f_start in range(0, out_frames, block_frames):
            f_end = min(f_start + block_frames, out_frames)
            count = f_end - f_start
            s0 = f_start * hop_length
            s1 = (f_end - 1) * hop_length + n_fft
            seg = np.ascontiguousarray(_slice_padded(s0, s1), dtype=np.float32)
            frames = np.lib.stride_tricks.as_strided(
                seg,
                shape=(count, n_fft),
                strides=(hop_length * seg.strides[0], seg.strides[0]),
            )
            windowed = frames * window  # <= 3000 x 400 float32 (~4.8 MB)
            spec = np.fft.rfft(windowed, n=n_fft, axis=-1).astype(np.complex64)
            # Squared magnitude transposed to (n_fft // 2 + 1, count)
            mag = (spec.real * spec.real + spec.imag * spec.imag).T
            mel = mel_filters @ mag
            np.clip(mel, a_min=1e-10, a_max=None, out=mel)
            blk_log = np.log10(mel, out=log_spec[:, f_start:f_end])
            blk_max = float(blk_log.max())
            if blk_max > max_val:
                max_val = blk_max

        # In-place Whisper global log-mel normalization (0 extra allocation)
        np.maximum(log_spec, np.float32(max_val - 8.0), out=log_spec)
        log_spec += np.float32(4.0)
        log_spec *= np.float32(0.25)
        return log_spec

    # Bind on the instance so faster_whisper's self.feature_extractor(...) invokes it
    fe.__class__ = type(
        "_ChunkedFeatureExtractor",
        (fe.__class__,),
        {"__call__": lambda self, waveform, padding=160, chunk_length=None: _chunked_call(waveform, padding, chunk_length)},
    )
    fe._mm_chunked_patched = True


# Map friendly Whisper model names -> known HuggingFace CTranslate2 repo folder prefixes
_WHISPER_MODEL_REPO_PREFIXES = {
    "large-v3-turbo": [
        "models--deepdml--faster-whisper-large-v3-turbo-ct2",
        "models--mobiuslabsgmbh--faster-whisper-large-v3-turbo",
        "models--Systran--faster-whisper-large-v3-turbo",
    ],
    "turbo": [
        "models--deepdml--faster-whisper-large-v3-turbo-ct2",
        "models--mobiuslabsgmbh--faster-whisper-large-v3-turbo",
    ],
    "large-v3": ["models--Systran--faster-whisper-large-v3"],
    "distil-large-v3": ["models--Systran--faster-distil-whisper-large-v3"],
    "large-v2": ["models--Systran--faster-whisper-large-v2"],
    "medium": ["models--Systran--faster-whisper-medium"],
    "medium.en": ["models--Systran--faster-whisper-medium.en"],
    "small": ["models--Systran--faster-whisper-small"],
    "small.en": ["models--Systran--faster-whisper-small.en"],
    "base": ["models--Systran--faster-whisper-base"],
    "base.en": ["models--Systran--faster-whisper-base.en"],
    "tiny": ["models--Systran--faster-whisper-tiny"],
    "tiny.en": ["models--Systran--faster-whisper-tiny.en"],
}


def get_whisper_cache_search_dirs():
    """Return existing HuggingFace hub cache directories to search for Whisper CT2 models."""
    candidates = []
    try:
        with open(get_settings_path(), "r", encoding="utf-8") as f:
            cfg = json.load(f)
        if isinstance(cfg, dict):
            mc = (cfg.get("model_cache_dir") or "").strip()
            if mc:
                candidates.append(mc)
                candidates.append(os.path.join(mc, "hub"))
            ht = (cfg.get("htdemucs_cache_dir") or "").strip()
            if ht:
                candidates.append(ht)
                candidates.append(os.path.join(ht, "hub"))
    except Exception:
        pass

    for env_key in ("HUGGINGFACE_HUB_CACHE", "HF_HUB_CACHE"):
        v = (os.environ.get(env_key) or "").strip()
        if v:
            candidates.append(v)
    hf_home = (os.environ.get("HF_HOME") or "").strip()
    if hf_home:
        candidates.append(os.path.join(hf_home, "hub"))
        candidates.append(hf_home)

    candidates.extend([
        os.path.join(get_appdata_dir(), "models"),
        os.path.join(get_appdata_dir(), "models", "hub"),
        os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "hub"),
    ])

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


def resolve_whisper_model_path(model_name):
    """If a local CTranslate2 snapshot for `model_name` exists in any HuggingFace cache
    (model_cache_dir, HF_HOME, or ~/.cache/huggingface/hub), return its snapshot dir.
    Otherwise return the original model_name (mapping 'large-v3-turbo' to its CT2 HF repo).
    """
    if not model_name:
        return "base.en"
    if os.path.isdir(model_name):
        return model_name

    name_low = str(model_name).strip().lower()
    prefixes = _WHISPER_MODEL_REPO_PREFIXES.get(name_low, [])
    if prefixes:
        for cache_dir in get_whisper_cache_search_dirs():
            for pref in prefixes:
                snaps = glob.glob(os.path.join(cache_dir, pref, "snapshots", "*"))
                for snap in snaps:
                    if os.path.isfile(os.path.join(snap, "model.bin")):
                        return snap

    # If not cached locally yet, map friendly alias to valid CT2 repo on HuggingFace
    if name_low in ("large-v3-turbo", "turbo"):
        return "deepdml/faster-whisper-large-v3-turbo-ct2"
    if name_low == "distil-large-v3":
        return "Systran/faster-distil-whisper-large-v3"
    return model_name


def create_whisper_model(model_name, device="cuda"):
    """Load a WhisperModel with multi-cache local lookup (supporting large-v3-turbo),
    smart CUDA compute-type fallback, optimal CPU threads, and chunked STFT enabled.

    Returns (model, actual_device, actual_compute_type).
    """
    from faster_whisper import WhisperModel

    resolved_model = resolve_whisper_model_path(model_name)
    if resolved_model != model_name and os.path.isdir(resolved_model):
        print(f"INFO: Found cached Whisper '{model_name}' at: {resolved_model}", flush=True)

    dev = (device or "cuda").lower()
    if dev == "cuda":
        # float16 is fastest on Turing+; int8_float16/float32 support GTX 9xx/10xx & tighter VRAM
        cuda_types = ["float16", "int8_float16", "float32"]
        last_err = None
        for ct in cuda_types:
            try:
                print(f"Loading Whisper AI model {model_name} on CUDA ({ct})...", flush=True)
                model = WhisperModel(resolved_model, device="cuda", compute_type=ct)
                install_chunked_feature_extractor(model)
                return model, "cuda", ct
            except Exception as e:
                last_err = e
                msg = str(e).lower()
                # If compute type isn't supported or OOM, try the next CUDA compute type
                if any(k in msg for k in ("compute type", "float16", "unsupported", "out of memory", "not supported")):
                    print(f"INFO: CUDA compute_type={ct} unavailable ({e}); trying fallback...", flush=True)
                    continue
                raise
        raise last_err
    else:
        cpu_threads = max(4, (os.cpu_count() or 4) - 2)
        print(f"Loading Whisper AI model {model_name} on CPU (int8, threads={cpu_threads})...", flush=True)
        model = WhisperModel(resolved_model, device="cpu", compute_type="int8", cpu_threads=cpu_threads)
        install_chunked_feature_extractor(model)
        return model, "cpu", "int8"


def _refresh_windows_path_from_registry():
    """Refresh os.environ['PATH'] from Windows Registry if a tool like FFmpeg
    was upgraded (e.g. by WinGet) while MovieMuter was already running.
    """
    if sys.platform != "win32":
        return
    try:
        import winreg
        parts = []
        for root, subkey in (
            (winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment"),
            (winreg.HKEY_CURRENT_USER, r"Environment"),
        ):
            try:
                with winreg.OpenKey(root, subkey) as k:
                    val, _ = winreg.QueryValueEx(k, "Path")
                    if val:
                        parts.extend(os.path.expandvars(p) for p in val.split(os.pathsep) if p)
            except Exception:
                pass
        # Also include WinGet Links & live Gyan.FFmpeg package bin folders
        local_app = os.environ.get("LOCALAPPDATA") or ""
        if local_app:
            links = os.path.join(local_app, "Microsoft", "WinGet", "Links")
            if os.path.isdir(links):
                parts.append(links)
            parts.extend(glob.glob(os.path.join(local_app, "Microsoft", "WinGet", "Packages", "*FFmpeg*", "*", "bin")))

        cur_parts = [p for p in os.environ.get("PATH", "").split(os.pathsep) if p]
        seen = {os.path.normcase(os.path.abspath(p)) for p in cur_parts if os.path.isdir(p)}
        added = []
        for p in parts:
            if p and os.path.isdir(p):
                key = os.path.normcase(os.path.abspath(p))
                if key not in seen:
                    seen.add(key)
                    added.append(p)
        if added:
            os.environ["PATH"] = os.pathsep.join(added + cur_parts)
    except Exception:
        pass


def resolve_tool(name):
    """Return full executable path for ffmpeg/ffprobe, refreshing Windows PATH if needed."""
    found = shutil.which(name)
    if found and os.path.isfile(found):
        return found
    _refresh_windows_path_from_registry()
    found = shutil.which(name)
    if found and os.path.isfile(found):
        return found
    return name


def resolve_ffmpeg():
    return resolve_tool("ffmpeg")


def resolve_ffprobe():
    return resolve_tool("ffprobe")


def resolve_ffplay():
    return resolve_tool("ffplay")


# Language code aliases for per-file audio track auto-selection in Batch/Series mode
_LANG_ALIASES = {
    "en": {"en", "eng", "english"},
    "es": {"es", "spa", "esp", "spanish"},
    "fr": {"fr", "fra", "fre", "french"},
    "de": {"de", "deu", "ger", "german"},
    "it": {"it", "ita", "italian"},
    "pt": {"pt", "por", "portuguese"},
    "hi": {"hi", "hin", "hindi"},
    "ja": {"ja", "jpn", "japanese"},
    "ko": {"ko", "kor", "korean"},
}


def select_best_audio_track(tracks, preferred_lang="en"):
    """Select the best audio_index for a file based on preferred_lang (falls back to default, then 0)."""
    if not tracks:
        return 0
    pref = (preferred_lang or "en").strip().lower()
    if pref and pref != "auto":
        aliases = _LANG_ALIASES.get(pref, {pref})
        # Prefer matching language + default flag first, then any matching language
        for trk in tracks:
            code = (trk.get("lang_code") or "").strip().lower()
            if code in aliases and trk.get("is_default"):
                return int(trk.get("audio_index", 0))
        for trk in tracks:
            code = (trk.get("lang_code") or "").strip().lower()
            if code in aliases:
                return int(trk.get("audio_index", 0))
    for trk in tracks:
        if trk.get("is_default"):
            return int(trk.get("audio_index", 0))
    return int(tracks[0].get("audio_index", 0))


# Default context-aware innocent allowlist phrases (never muted when enabled)
DEFAULT_ALLOWLIST_PHRASES = [
    "god bless",
    "thank god",
    "act of god",
    "oh my goodness",
    "hells kitchen",
    "hell's kitchen",
    "cockpit",
    "cocktail",
    "cocktails",
    "peacock",
    "shuttlecock",
    "hancock",
    "hitchcock",
    "bassist",
    "class",
    "classic",
    "glasses",
]


def is_already_cleaned_filename(file_path):
    """Return True if filename already carries a MovieMuterID tag or lives inside Clean Movies."""
    if not file_path:
        return False
    base = os.path.basename(file_path)
    if re.search(r"\[MovieMuterID-[^\]]+\]", base, re.IGNORECASE):
        return True
    parent = os.path.basename(os.path.dirname(os.path.abspath(file_path))).lower()
    return parent == "clean movies"


def export_edl_and_report(output_movie, mute_regions, word_counts=None, edition=None):
    """Export a standard Kodi/MPV/Plex .edl mute file and clean Markdown summary next to output_movie.

    EDL format: `<start_sec> <end_sec> 1` (action 1 = Mute).
    Returns (edl_path, report_path).
    """
    if not output_movie or not mute_regions:
        return None, None
    stem, _ = os.path.splitext(output_movie)
    edl_path = stem + ".edl"
    report_path = stem + "_CleanReport.md"
    try:
        ordered = sorted(mute_regions, key=lambda r: (float(r[0]), float(r[1])))
        with open(edl_path, "w", encoding="utf-8") as f:
            for s, e, _ in ordered:
                f.write(f"{float(s):.3f}\t{float(e):.3f}\t1\n")

        total_muted_sec = sum(max(0.0, float(e) - float(s)) for s, e, _ in ordered)
        with open(report_path, "w", encoding="utf-8") as f:
            f.write("# MovieMuter Clean Report\n\n")
            f.write(f"- **File:** `{os.path.basename(output_movie)}`\n")
            if edition:
                f.write(f"- **Edition / Preset:** `{edition}`\n")
            f.write(f"- **Total Muted Segments:** {len(ordered)} ({total_muted_sec:.1f}s total)\n\n")
            if word_counts:
                nonzero = {k: v for k, v in word_counts.items() if v > 0}
                if nonzero:
                    f.write("## Word Summary\n\n| Word / Phrase | Count |\n|---|---:|\n")
                    for w, c in sorted(nonzero.items(), key=lambda kv: (-kv[1], kv[0])):
                        f.write(f"| `{w}` | {c} |\n")
                    f.write("\n")
            f.write("## Mute Timeline\n\n| # | Start | End | Matched |\n|---:|---:|---:|---|\n")
            for idx, (s, e, phrase) in enumerate(ordered, 1):
                s_f, e_f = float(s), float(e)
                sm, ss = divmod(s_f, 60.0)
                sh, sm = divmod(sm, 60.0)
                em, es = divmod(e_f, 60.0)
                eh, em = divmod(em, 60.0)
                f.write(f"| {idx} | {int(sh):02d}:{int(sm):02d}:{ss:05.2f} | {int(eh):02d}:{int(em):02d}:{es:05.2f} | `{phrase}` |\n")
        return edl_path, report_path
    except Exception as e:
        print(f"DEBUG: Failed exporting EDL/report: {e}", flush=True)
        return None, None


def trigger_media_server_refresh(cfg):
    """Trigger an optional Plex or Jellyfin library refresh after saving a cleaned movie.

    Sends X-Plex-Token strictly in the HTTP header (never in query params that could leak into logs)
    and auto-normalizes bare host:port entries to http://.
    """
    if not isinstance(cfg, dict):
        return False
    import urllib.request
    import urllib.parse

    def _norm_http_url(raw):
        u = (raw or "").strip().rstrip("/")
        if not u:
            return ""
        if not u.lower().startswith(("http://", "https://")):
            u = "http://" + u
        parsed = urllib.parse.urlparse(u)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            return ""
        return u

    plex_url = _norm_http_url(cfg.get("plex_url"))
    plex_token = (cfg.get("plex_token") or "").strip()
    jelly_url = _norm_http_url(cfg.get("jellyfin_url"))
    jelly_key = (cfg.get("jellyfin_api_key") or "").strip()
    triggered = False

    if plex_url and plex_token:
        try:
            url = f"{plex_url}/library/sections/all/refresh"
            req = urllib.request.Request(
                url,
                method="GET",
                headers={"X-Plex-Token": plex_token, "User-Agent": "MovieMuter"},
            )
            with urllib.request.urlopen(req, timeout=6):
                pass
            print("INFO: Triggered Plex library refresh.", flush=True)
            triggered = True
        except Exception as e:
            print(f"WARNING: Plex library refresh failed: {e}", flush=True)

    if jelly_url and jelly_key:
        try:
            url = f"{jelly_url}/Library/Refresh"
            req = urllib.request.Request(
                url,
                data=b"",
                method="POST",
                headers={"X-Emby-Token": jelly_key, "User-Agent": "MovieMuter"},
            )
            with urllib.request.urlopen(req, timeout=6):
                pass
            print("INFO: Triggered Jellyfin library refresh.", flush=True)
            triggered = True
        except Exception as e:
            print(f"WARNING: Jellyfin library refresh failed: {e}", flush=True)

    return triggered


def check_ffmpeg_available():
    """Return (ffmpeg_path, ffprobe_path) found on PATH (None if missing)."""
    ff = shutil.which("ffmpeg")
    fp = shutil.which("ffprobe")
    if not ff or not fp:
        _refresh_windows_path_from_registry()
        ff = shutil.which("ffmpeg")
        fp = shutil.which("ffprobe")
    return ff, fp


_WIN_RESERVED_NAMES = {
    "CON", "PRN", "AUX", "NUL",
    "COM1", "COM2", "COM3", "COM4", "COM5", "COM6", "COM7", "COM8", "COM9",
    "LPT1", "LPT2", "LPT3", "LPT4", "LPT5", "LPT6", "LPT7", "LPT8", "LPT9",
}


def sanitize_filename(name, max_len=150, replacement=""):
    """Sanitize a movie/show/folder name so it is always valid on Windows & POSIX."""
    if not name:
        return "Unknown"
    s = str(name)
    # Replace colons with spaced dash when between words ("Spider-Man: No Way Home" -> "Spider-Man - No Way Home")
    s = re.sub(r"\s*:\s*", " - ", s)
    # Strip remaining Windows forbidden characters and ASCII control chars
    s = re.sub(r'[\\/*?"<>|\x00-\x1f]', replacement, s)
    s = re.sub(r"\s+", " ", s).strip()
    # Windows forbids trailing dots or spaces on filenames/folders
    s = s.rstrip(". ")
    if not s:
        return "Unknown"
    if s.upper() in _WIN_RESERVED_NAMES:
        s = s + "_"
    if max_len and len(s) > max_len:
        s = s[:max_len].rstrip(". ")
    return s or "Unknown"


def clean_movie_name(filename):
    """Cleans up messy movie filenames for Plex.

    Example: "watch (Big Buck Bunny) (2008) online free hydrahd" -> "Big Buck Bunny (2008)"
    Preserves year-titled movies like "1917 (2019)" and "Blade Runner 2049 (2017)".
    """
    name, _ = os.path.splitext(filename)

    # Strip existing MovieMuter/IMDb/edition bracket tags before parsing
    name = re.sub(r"\[(?:MovieMuterID|imdbid|tmdbid|tvdbid)-[^\]]*\]", " ", name, flags=re.IGNORECASE)
    name = re.sub(r"\{edition-[^}]*\}", " ", name, flags=re.IGNORECASE)

    # Strip common streaming site prefixes/suffixes
    name = re.sub(r"^\s*(?:watch|stream)\s+", "", name, flags=re.IGNORECASE)
    name = re.sub(
        r"\b(?:online\s+free|watch\s+full\s+now|free\s+watch|hydra[\s\-]?hd|hyfrahd)\b.*$",
        "",
        name,
        flags=re.IGNORECASE,
    )

    # Find ALL plausible years (1900-2099); pick the LAST one that leaves non-empty title before it
    year = None
    year_matches = list(re.finditer(r"[({\[]?\b((?:19|20)\d{2})\b[)}\]]?", name))
    chosen_match = None
    for m in reversed(year_matches):
        before = re.sub(r"[\s._\-(\[{]+", " ", name[: m.start()]).strip()
        if before:
            chosen_match = m
            year = m.group(1)
            break
    if chosen_match is not None:
        # Everything before the release year is the title; discard release-tag tail after year
        name = name[: chosen_match.start()]
    else:
        # No release year — still strip unambiguous release/codec tokens
        pass

    # Replace dots and underscores with spaces (keep hyphens inside words like Spider-Man)
    name = re.sub(r"[._]+", " ", name)
    name = re.sub(r"\s+-\s+|\s+-|-\s+", " ", name)

    # Remove unambiguous technical/release junk tokens (avoid stripping real words like Free/Full/Movie/Web)
    tech_junk = [
        r"\b(?:2160p|1080p|720p|480p|4k|uhd|hdr10\+?|hdr|dv|dolby\s*vision)\b",
        r"\b(?:bluray|blu[\s\-]?ray|brrip|bdrip|webrip|web[\s\-]?dl|hdtv|dvdrip|remux)\b",
        r"\b(?:x264|x265|h\.?264|h\.?265|hevc|av1|xvid|divx)\b",
        r"\b(?:aac\d?(?:\.\d)?|ddp?\d?(?:\.\d)?|ac3|eac3|dts(?:-?hd)?|truehd|atmos|flac|5\.1|7\.1)\b",
        r"\b(?:repack|proper|multi|nf|amzn|dsnp|hmax|atvp|4khdhub(?:\s*com)?)\b",
        r"\b(?:hyfrahd|hydra[\s\-]?hd)\b",
    ]
    for pat in tech_junk:
        name = re.sub(pat, " ", name, flags=re.IGNORECASE)

    # Remove bracketed junk and dangling unmatched brackets/parens
    name = re.sub(r"[\(\[\{].*?[\)\]\}]", " ", name)
    name = re.sub(r"[\(\[\{\)\]\}]", " ", name)
    name = re.sub(r"\s+", " ", name).strip()

    def _smart_cap(word):
        # Preserve acronyms (FBI, CIA, II, III) and intentional mixed case (McDonald's, iPhone)
        if any(c.isupper() for c in word[1:]):
            return word
        if word.isupper() and len(word) <= 4:
            return word
        return word.capitalize()

    title = " ".join(_smart_cap(w) for w in name.split()) if name else "Unknown"
    title = sanitize_filename(title)
    if year:
        return f"{title} ({year})"
    return title


def get_movie_id(file_path):
    """Generates or extracts a unique ID for a movie file.
    1. Looks for [MovieMuterID-xxxx] in the filename.
    2. Otherwise hashes file size + first 1MB with SHA256.
    """
    if not file_path or not os.path.exists(file_path):
        return None

    match = re.search(r"\[MovieMuterID-([a-f0-9]+)\]", os.path.basename(file_path))
    if match:
        return match.group(1)

    try:
        file_size = os.path.getsize(file_path)
        with open(file_path, "rb") as f:
            header = f.read(1024 * 1024)

        hasher = hashlib.sha256()
        hasher.update(str(file_size).encode("utf-8"))
        hasher.update(header)
        return hasher.hexdigest()[:12]
    except Exception as e:
        print(f"DEBUG: Failed to generate movie ID: {e}")
        return None


def clear_timestamp(movie_id, audio_track_index=None):
    """Remove cached transcript JSON(s) for movie_id.

    If audio_track_index is None, removes track 0 and all _trackN caches.
    Otherwise removes only the cache matching audio_track_index.
    """
    if not movie_id:
        return False
    timestamps_dir = get_timestamps_dir()
    targets = []
    if audio_track_index is None:
        targets.append(os.path.join(timestamps_dir, f"{movie_id}.json"))
        targets.extend(glob.glob(os.path.join(timestamps_dir, f"{movie_id}_track*.json")))
    elif int(audio_track_index) == 0:
        targets.append(os.path.join(timestamps_dir, f"{movie_id}.json"))
        targets.append(os.path.join(timestamps_dir, f"{movie_id}_track0.json"))
    else:
        targets.append(os.path.join(timestamps_dir, f"{movie_id}_track{int(audio_track_index)}.json"))

    removed = False
    for path in set(targets):
        try:
            if os.path.exists(path):
                os.remove(path)
                print(f"DEBUG: Cleared timestamp cache: {path}")
                removed = True
        except Exception as e:
            print(f"DEBUG: Failed to clear timestamp {path}: {e}")
    return removed


# Mapping of ISO-639 codes to friendly names
LANG_CODE_MAP = {
    "eng": "English", "en": "English",
    "kor": "Korean", "ko": "Korean",
    "jpn": "Japanese", "ja": "Japanese",
    "spa": "Spanish", "es": "Spanish",
    "fra": "French", "fr": "French", "fre": "French",
    "deu": "German", "de": "German", "ger": "German",
    "ita": "Italian", "it": "Italian",
    "por": "Portuguese", "pt": "Portuguese",
    "rus": "Russian", "ru": "Russian",
    "zho": "Chinese", "zh": "Chinese", "chi": "Chinese",
    "cmn": "Mandarin", "yue": "Cantonese",
    "hin": "Hindi", "hi": "Hindi",
    "ara": "Arabic", "ar": "Arabic",
    "nld": "Dutch", "nl": "Dutch", "dut": "Dutch",
    "pol": "Polish", "pl": "Polish",
    "swe": "Swedish", "sv": "Swedish",
    "nor": "Norwegian", "no": "Norwegian",
    "dan": "Danish", "da": "Danish",
    "fin": "Finnish", "fi": "Finnish",
    "tur": "Turkish", "tr": "Turkish",
    "tha": "Thai", "th": "Thai",
    "vie": "Vietnamese", "vi": "Vietnamese",
    "ind": "Indonesian", "id": "Indonesian",
    "und": "Undetermined",
}

ISO639_1_TO_2 = {
    "en": "eng", "ko": "kor", "ja": "jpn", "es": "spa", "fr": "fra",
    "de": "deu", "it": "ita", "pt": "por", "ru": "rus", "zh": "zho",
    "hi": "hin", "ar": "ara", "nl": "nld", "pl": "pol", "sv": "swe",
    "no": "nor", "da": "dan", "fi": "fin", "tr": "tur", "th": "tha",
    "vi": "vie", "id": "ind", "auto": "und",
}


def to_iso639_2(code):
    """Convert a 2-letter or 3-letter language code to an ISO-639-2 3-letter tag for FFmpeg."""
    if not code:
        return "und"
    c = str(code).strip().lower()
    if c in ISO639_1_TO_2:
        return ISO639_1_TO_2[c]
    if len(c) == 3 and c.isalpha():
        return c
    return "und"


def get_language_name(code):
    """Returns a user-friendly language name for a 2- or 3-letter ISO code."""
    if not code:
        return "Undetermined"
    clean = code.strip().lower()
    return LANG_CODE_MAP.get(clean, clean.upper())


def _parse_bitrate_from_stream(s):
    """Extract bitrate (bps) from stream.bit_rate or MKV stream.tags.BPS*."""
    raw = s.get("bit_rate")
    if raw:
        try:
            v = int(raw)
            if v > 0:
                return v
        except Exception:
            pass
    tags = s.get("tags") or {}
    for key in ("BPS", "bps", "BPS-eng", "bps-eng"):
        val = tags.get(key)
        if val:
            try:
                v = int(val)
                if v > 0:
                    return v
            except Exception:
                pass
    for key, val in tags.items():
        if key.upper().startswith("BPS") and val:
            try:
                v = int(val)
                if v > 0:
                    return v
            except Exception:
                pass
    return 0


def _describe_channels(channels, layout):
    """Return accurate human-readable channel description."""
    lay = str(layout or "").lower()
    if "7.1" in lay or channels == 8:
        return "7.1 Surround"
    if "6.1" in lay or channels == 7:
        return "6.1 Surround"
    if "5.1" in lay or channels == 6:
        return "5.1 Surround"
    if "5.0" in lay or channels == 5:
        return "5.0 Surround"
    if "quad" in lay or "4.0" in lay or channels == 4:
        return "4.0 Quad"
    if "2.1" in lay or "3.0" in lay or channels == 3:
        return f"{layout} (3ch)" if layout else "3ch"
    if channels == 1 or "mono" in lay:
        return "Mono (1.0)"
    if channels == 2 or "stereo" in lay:
        return "Stereo (2.0)"
    return f"{channels}ch" if channels else "Stereo"


def _build_audio_track_dicts(streams):
    tracks = []
    for a_idx, s in enumerate(streams):
        codec = (s.get("codec_name") or "AAC").upper()
        channels = int(s.get("channels") or 2)
        layout = s.get("channel_layout") or ""
        tags = s.get("tags") or {}
        lang_code = (tags.get("language") or "und").lower()
        lang_name = get_language_name(lang_code)
        title = tags.get("title") or ""
        disposition = s.get("disposition") or {}
        is_default = bool(disposition.get("default", 0))

        ch_desc = _describe_channels(channels, layout)

        label_parts = [f"Track {a_idx + 1}: {lang_name}"]
        details = [ch_desc, codec]
        if title:
            details.append(title)
        if is_default:
            details.append("Default")
        label_parts.append(f"({', '.join(details)})")
        display_label = " ".join(label_parts)

        bit_rate = _parse_bitrate_from_stream(s)
        try:
            sample_rate = int(s.get("sample_rate")) if s.get("sample_rate") else 0
        except Exception:
            sample_rate = 0
        try:
            start_time = float(s.get("start_time")) if s.get("start_time") is not None else 0.0
        except Exception:
            start_time = 0.0

        tracks.append({
            "audio_index": a_idx,
            "stream_index": s.get("index"),
            "codec": codec,
            "profile": (s.get("profile") or ""),
            "bit_rate": bit_rate,
            "sample_rate": sample_rate,
            "start_time": start_time,
            "channels": channels,
            "channel_layout": layout,
            "channels_desc": ch_desc,
            "lang_code": lang_code,
            "lang_name": lang_name,
            "title": title,
            "is_default": is_default,
            "display_label": display_label,
        })
    return tracks


def probe_media(video_path):
    """Single combined ffprobe call returning format, duration, audio, video, and subtitle streams."""
    empty = {"duration": 0.0, "format": {}, "audio_tracks": [], "video_streams": [], "subtitle_streams": []}
    if not video_path or not os.path.exists(video_path):
        return empty

    cmd = [
        resolve_ffprobe(), "-v", "error",
        "-show_format",
        "-show_streams",
        "-of", "json",
        video_path,
    ]
    try:
        res = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
            creationflags=SUBPROCESS_FLAGS,
        )
        if res.returncode != 0 or not res.stdout:
            return empty
        data = json.loads(res.stdout)
        fmt = data.get("format") or {}
        try:
            duration = float(fmt.get("duration") or 0.0)
        except Exception:
            duration = 0.0
        streams = data.get("streams") or []
        audio_raw = [s for s in streams if s.get("codec_type") == "audio"]
        video_raw = [s for s in streams if s.get("codec_type") == "video"]
        sub_raw = [s for s in streams if s.get("codec_type") == "subtitle"]
        return {
            "duration": duration,
            "format": fmt,
            "audio_tracks": _build_audio_track_dicts(audio_raw),
            "video_streams": video_raw,
            "subtitle_streams": sub_raw,
        }
    except Exception as e:
        print(f"DEBUG: probe_media error: {e}")
        return empty


def probe_audio_tracks(video_path):
    """Probes all audio tracks in a video file via ffprobe."""
    if not video_path or not os.path.exists(video_path):
        return []

    cmd = [
        resolve_ffprobe(), "-v", "error",
        "-select_streams", "a",
        "-show_entries", "stream=index,codec_name,profile,channels,channel_layout,bit_rate,sample_rate,start_time,disposition:stream_tags",
        "-of", "json",
        video_path,
    ]
    try:
        res = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
            creationflags=SUBPROCESS_FLAGS,
        )
        if res.returncode != 0 or not res.stdout:
            return []
        data = json.loads(res.stdout)
        return _build_audio_track_dicts(data.get("streams") or [])
    except Exception as e:
        print(f"DEBUG: probe_audio_tracks error: {e}")
        return []


# Container extension used when stream-copying a backup of one audio track.
BACKUP_CODEC_EXT = {
    "AAC":    ".m4a",
    "EAC3":   ".eac3",
    "AC3":    ".ac3",
    "DTS":    ".dts",
    "MP3":    ".mp3",
    "OPUS":   ".opus",
    "VORBIS": ".ogg",
    "FLAC":   ".flac",
}


def get_backup_dir():
    """Default folder for audio backups unless the user configured their own in Settings."""
    return os.path.join(get_appdata_dir(), "AudioBackups")


def backup_audio_track(video_path, track_index, backup_dir, movie_id, tracks=None):
    """Stream-copy one audio track out of video_path into backup_dir."""
    if not video_path or not os.path.exists(video_path):
        return None
    if not backup_dir:
        backup_dir = get_backup_dir()
    try:
        os.makedirs(backup_dir, exist_ok=True)
    except Exception as e:
        print(f"ERROR: Cannot create backup folder '{backup_dir}': {e}")
        return None

    if not movie_id:
        movie_id = sanitize_filename(os.path.splitext(os.path.basename(video_path))[0][:40])

    if tracks is None:
        tracks = probe_audio_tracks(video_path)
    idx = max(0, int(track_index or 0))
    codec = (tracks[idx].get("codec") if idx < len(tracks) else None) or "AAC"
    ext = BACKUP_CODEC_EXT.get(str(codec).upper(), ".mka")
    dest = os.path.join(backup_dir, f"{movie_id}_track{idx}{ext}")

    if os.path.exists(dest) and os.path.getsize(dest) > 1024:
        print(f"INFO: Audio backup already exists, skipping: {dest}")
        return dest

    cmd = [resolve_ffmpeg(), "-y", "-i", video_path, "-map", f"0:a:{idx}", "-c", "copy", dest]
    try:
        res = subprocess.run(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=300,
            creationflags=SUBPROCESS_FLAGS,
        )
        if res.returncode != 0 or not os.path.exists(dest) or os.path.getsize(dest) < 1024:
            tail = (res.stderr or "")[-300:]
            print(f"ERROR: Audio backup failed. {tail}")
            return None
        print(f"INFO: Audio backup saved to: {dest}")
        return dest
    except Exception as e:
        print(f"ERROR: Audio backup failed: {e}")
        return None


def clean_token(text):
    """Cleans a word or phrase token for comparison:
    strips punctuation, quotes, hyphens, and whitespace, lowercasing the text.
    """
    if not text:
        return ""
    return re.sub(r"[^\w\s]", "", text).strip().lower()


# Common profanity inflections, contractions, and compound terms
COMMON_PROFANITY_INFLECTIONS = {
    "fuck": {
        "fucks", "fucking", "fuckin", "fucked", "fucker", "fuckers",
        "motherfucker", "motherfuckers", "motherfucking", "motherfuckin",
        "motherfcker", "fkin", "fkn", "fing", "fin", "fuckedup",
        "fuckface", "fuckhead", "fuckheads", "clusterfuck", "clusterfucks",
        "fuckload", "fuckery", "fuckboi", "fuckboy", "fuckup", "fuckups",
    },
    "fucking": {
        "fuckin", "motherfucking", "motherfuckin", "fkin", "fkn", "fing",
    },
    "fucker": {
        "fuckers", "motherfucker", "motherfuckers", "motherfcker",
    },
    "motherfucker": {
        "motherfuckers", "motherfucking", "motherfuckin", "motherfcker",
    },
    "shit": {
        "shits", "shitty", "shitting", "shittin", "shitted", "shittier", "shittiest",
        "bullshit", "bullshitting", "bullshittin", "bullshitted", "bullshitter", "bullshitters",
        "dipshit", "dipshits", "horseshit", "shithead", "shitheads",
        "shithole", "shitholes", "shitsburg", "shitbird", "shitbox",
        "shitless", "shat",
    },
    "bullshit": {
        "bullshits", "bullshitting", "bullshittin", "bullshitted", "bullshitter", "bullshitters",
    },
    "bitch": {
        "bitches", "bitching", "bitchy", "bitchin", "bitchs", "bitchass",
        "sonofabitch", "biotch",
    },
    "ass": {
        "asshole", "assholes", "dumbass", "dumbasses", "badass", "badasses",
        "jackass", "jackasses", "asses", "smartass", "smartasses", "asshat",
        "asshats", "fatass", "hardass",
    },
    "asshole": {
        "assholes",
    },
    "dick": {
        "dicks", "dickhead", "dickheads", "dickless", "dickwad", "dickwads",
    },
    "cock": {
        "cocks", "cocksucker", "cocksuckers", "cocksucking", "cocking", "cocked",
    },
    "cunt": {
        "cunts", "cunting",
    },
    "cum": {
        "cums", "cumming", "cummed", "cummin",
    },
    "tit": {
        "tits", "titties", "titty",
    },
    "pussy": {
        "pussies",
    },
    "damn": {
        "damned", "dammit", "damnit", "goddamn", "goddam", "goddamm",
        "goddamnit", "goddammit", "damnation",
    },
    "goddamn": {
        "goddam", "goddamm", "goddammit", "goddamnit", "goddamned",
    },
    "god": {
        "gods", "goddam", "goddamm", "goddamnit", "goddammit",
    },
    "jesus": {
        "jesuss",
    },
    "christ": {
        "christs",
    },
    "bastard": {
        "bastards",
    },
    "whore": {
        "whores",
    },
    "slut": {
        "sluts",
    },
    "piss": {
        "pisses", "pissing", "pissed", "pissoff",
    },
    "prick": {
        "pricks", "pricking", "pricked",
    },
}

# Non-verb / proper-noun roots where mechanical -ing/-ed/-er/-ers suffixes invent
# bogus pseudo-words that cause severe fuzzy false positives (e.g. christ->christing~christian,
# bitch->bitcher~butcher, jesus->jesused, whore->whoreed, bastard->bastarding).
NON_VERB_EXPANSION_BLOCKLIST = {
    "christ", "jesus", "god", "goddamn", "pussy", "whore", "bitch", "bastard",
    "penis", "vagina", "anus", "porno", "porn", "orgasm", "orgasms", "cunt",
    "asshole", "bullshit", "motherfucker", "fucker", "shithead", "shitload",
    "fuckface", "fuckboi", "clusterfuck", "fuckery", "fuckload", "mindfuck",
    "ejaculation", "slut", "dick", "cock", "comes", "goes",
}

# Mechanical -ing/-ed expansions that create false-fuzzy bait. Never emit these.
BAD_VARIANT_FORMS = {
    "goding", "godin", "porning", "pornin",
    "comesing", "comesin", "goesing", "goesin",
    "doeing", "doein", "caming", "puting",
    "christing", "christin", "christed", "christer", "christers",
    "jesusing", "jesusin", "jesused", "jesuser", "jesusers",
    "bitcher", "bitchers", "bitched",
    "whoreing", "whorein", "whoreed", "whoreer", "whoreers",
    "pussying", "pussyin", "pussyed", "pussyer", "pussyers",
    "bastarding", "bastardin", "bastarded", "bastarder", "bastarders",
}


def expand_target_phrases(candidate_phrases, preserve_mapping=False):
    """Expands candidate phrases (e.g. ['fuck', 'jesus christ', 'pussy']) to include
    morphological inflections and curated compound variations.

    If preserve_mapping is True:
        returns a list of tuples: (expanded_tokens_list, original_canonical_phrase_str)
    If False:
        returns a list of expanded_tokens_lists.

    All results are sorted by length descending so multi-word phrases (e.g. 'jesus christ')
    match BEFORE individual shorter words ('jesus', 'christ').
    """
    expanded_dict = {}  # tuple of tokens -> canonical phrase

    for item in candidate_phrases:
        if not item:
            continue
        item_str = clean_token(item) if isinstance(item, str) else " ".join(clean_token(w) for w in item)
        tokens = item_str.split()
        if not tokens:
            continue

        canon_str = " ".join(tokens)
        t_key = tuple(tokens)
        if t_key not in expanded_dict:
            expanded_dict[t_key] = canon_str

        if len(tokens) == 1:
            w = tokens[0]
            variants = {w}

            # 1. Curated inflections & compounds
            if w in COMMON_PROFANITY_INFLECTIONS:
                variants.update(COMMON_PROFANITY_INFLECTIONS[w])

            # 2. Conservative plural/possessive rules
            if len(w) >= 3:
                if not w.endswith("s"):
                    variants.add(w + "s")
                if w.endswith("y") and len(w) >= 4 and not w.endswith("ey"):
                    variants.add(w[:-1] + "ies")
                # Only generate mechanical verb suffixes (-ing/-ed/-er) for genuine
                # verb-like custom words of length >= 5 that are NOT in the blocklist
                if len(w) >= 5 and w not in NON_VERB_EXPANSION_BLOCKLIST and w not in COMMON_PROFANITY_INFLECTIONS:
                    if not w.endswith("ing"):
                        variants.add(w + "ing")
                        variants.add(w + "in")
                    if not w.endswith("ed"):
                        variants.add(w + "ed")
                    if not w.endswith("er"):
                        variants.add(w + "er")
                        variants.add(w + "ers")

            variants -= BAD_VARIANT_FORMS

            for v in variants:
                clean_v = clean_token(v)
                if clean_v:
                    v_key = tuple(clean_v.split())
                    if v_key not in expanded_dict:
                        expanded_dict[v_key] = canon_str

    sorted_items = sorted(
        expanded_dict.items(),
        key=lambda kv: (len(kv[0]), len(" ".join(kv[0]))),
        reverse=True,
    )

    if preserve_mapping:
        return [(list(k), canon) for k, canon in sorted_items]
    return [list(k) for k, _ in sorted_items]
