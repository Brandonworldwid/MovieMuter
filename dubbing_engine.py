"""Local AI Voice-Clone Dubbing core helpers, runtime manager, and media pipeline.

Layer 1 keeps subtitle cleaning, cue merging, reference-clip selection, tempo
clamping, loudness matching, and output-path logic pure and unit-testable.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import sys
import threading
from typing import Any

import engine_shared
import nllb_translator
import vocal_separator

_STATUS_LOCK = threading.Lock()
_CACHED_STATUS: dict[str, Any] | None = None
_CHATTERBOX_DEPS = (
    "numpy<2.0.0,>=1.24.0",
    "librosa==0.11.0",
    "s3tokenizer",
    "transformers==5.2.0",
    "diffusers==0.29.0",
    "resemble-perth>=1.0.0",
    "conformer==0.3.2",
    "safetensors>=0.5.3",
    "spacy-pkuseg",
    "pykakasi==2.3.0",
    "pyloudnorm",
    "omegaconf",
    "soundfile",
    "scipy",
)

SUPPORTED_LANGUAGES = nllb_translator.CHATTERBOX_LANGUAGES

_TAG_RE = re.compile(r"<[^>]+>|\{[^}]*\}")
_SDH_BRACKET_RE = re.compile(r"\[[^\]]*\]|\([^)]*\)")
_MUSIC_SYMBOL_RE = re.compile(r"[♪♫]+")
_SPEAKER_PREFIX_RE = re.compile(r"^\s*[-–—]+\s*")
_WHITESPACE_RE = re.compile(r"\s+")


def clean_subtitle_text(raw: str | None) -> str:
    """Strip HTML/ASS tags, SDH brackets, speaker dashes, and collapse whitespace."""
    if not raw:
        return ""
    txt = str(raw).replace("\\N", " ").replace("\\n", " ").replace("\r", " ").replace("\n", " ")
    txt = _TAG_RE.sub(" ", txt)
    txt = _SDH_BRACKET_RE.sub(" ", txt)
    txt = _MUSIC_SYMBOL_RE.sub(" ", txt)
    txt = _SPEAKER_PREFIX_RE.sub("", txt)
    # Remove leading dashes introduced after line breaks ("- Hi. - Bye.")
    txt = re.sub(r"\s+[-–—]+\s+", " ", txt)
    txt = _WHITESPACE_RE.sub(" ", txt).strip()
    return txt


def prepare_dub_cues(
    raw_cues: list[dict[str, Any]],
    *,
    start_sec: float | None = None,
    end_sec: float | None = None,
    merge_gap_sec: float = 0.25,
    max_merged_sec: float = 12.0,
) -> list[dict[str, Any]]:
    """Clean, slice, merge continuation cues, and compute max slot end bounds."""
    cleaned: list[dict[str, Any]] = []
    win_s = max(0.0, float(start_sec)) if start_sec is not None else None
    win_e = float(end_sec) if end_sec is not None else None

    for item in raw_cues or []:
        try:
            cs = max(0.0, float(item.get("start", 0.0)))
            ce = float(item.get("end", cs))
        except (TypeError, ValueError):
            continue
        if ce <= cs + 0.05:
            continue
        if win_e is not None and cs >= win_e:
            continue
        if win_s is not None and ce <= win_s:
            continue
        text = clean_subtitle_text(item.get("text"))
        if not text:
            continue
        if win_s is not None:
            cs = max(cs, win_s)
        if win_e is not None:
            ce = min(ce, win_e)
        if ce <= cs + 0.05:
            continue
        cleaned.append({"start": round(cs, 3), "end": round(ce, 3), "text": text})

    cleaned.sort(key=lambda c: (c["start"], c["end"]))
    merged: list[dict[str, Any]] = []
    for cue in cleaned:
        if merged:
            prev = merged[-1]
            gap = cue["start"] - prev["end"]
            new_dur = cue["end"] - prev["start"]
            ends_sentence = prev["text"][-1:] in ".!?"
            if gap <= merge_gap_sec and not ends_sentence and new_dur <= max_merged_sec:
                prev["end"] = max(prev["end"], cue["end"])
                prev["text"] = f"{prev['text']} {cue['text']}"
                continue
        merged.append(dict(cue))

    for i, cue in enumerate(merged):
        cue["index"] = i
        if i + 1 < len(merged):
            cue["max_slot_end"] = round(max(cue["end"], merged[i + 1]["start"] - 0.04), 3)
        elif win_e is not None:
            cue["max_slot_end"] = round(max(cue["end"], win_e), 3)
        else:
            cue["max_slot_end"] = round(cue["end"] + 1.0, 3)
    return merged


def select_reference_windows(
    cues: list[dict[str, Any]],
    *,
    min_ref_sec: float = 2.0,
    max_ref_sec: float = 10.0,
    total_duration: float | None = None,
) -> list[dict[str, Any]]:
    """Attach (ref_start, ref_end) isolated-dialogue windows to every cue.

    Cues shorter than `min_ref_sec` borrow the nearest qualifying cue from the
    same scene so zero-shot voice cloning stays clean instead of noisy.
    """
    long_indices = [
        i for i, c in enumerate(cues) if (float(c["end"]) - float(c["start"])) >= min_ref_sec
    ]
    out: list[dict[str, Any]] = []
    max_dur = float(total_duration) if total_duration and float(total_duration) > 0 else None

    for i, cue in enumerate(cues):
        cs, ce = float(cue["start"]), float(cue["end"])
        dur = ce - cs
        if dur >= min_ref_sec:
            rs = cs
            re_ = min(ce, cs + max_ref_sec)
        elif long_indices:
            mid = 0.5 * (cs + ce)
            nearest = min(
                long_indices,
                key=lambda j: abs(0.5 * (float(cues[j]["start"]) + float(cues[j]["end"])) - mid),
            )
            nc = cues[nearest]
            rs = float(nc["start"])
            re_ = min(float(nc["end"]), rs + max_ref_sec)
        else:
            rs = max(0.0, cs - 1.5)
            re_ = ce + 1.5
            if max_dur is not None:
                re_ = min(max_dur, re_)

        enriched = dict(cue)
        enriched["ref_start"] = round(max(0.0, rs), 3)
        enriched["ref_end"] = round(max(rs + 0.25, re_), 3)
        out.append(enriched)
    return out


def build_atempo_filter(
    src_dur: float,
    target_dur: float,
    *,
    min_ratio: float = 0.82,
    max_ratio: float = 1.38,
) -> str | None:
    """Return an FFmpeg `atempo` chain clamped to [min_ratio, max_ratio], or None."""
    if src_dur <= 0.05 or target_dur <= 0.05:
        return None
    raw_ratio = float(src_dur) / float(target_dur)
    ratio = max(float(min_ratio), min(float(max_ratio), raw_ratio))
    if 0.97 <= ratio <= 1.03:
        return None

    stages: list[float] = []
    rem = ratio
    while rem > 2.0:
        stages.append(2.0)
        rem /= 2.0
    while rem < 0.5:
        stages.append(0.5)
        rem /= 0.5
    stages.append(rem)
    return ",".join(f"atempo={s:.4f}" for s in stages)


def compute_rms_gain_db(
    ref_rms: float,
    gen_rms: float,
    *,
    max_boost_db: float = 12.0,
    max_cut_db: float = -12.0,
) -> float:
    """Compute clamped dB gain to match generated cue loudness to reference RMS."""
    if ref_rms <= 1e-6 or gen_rms <= 1e-6:
        return 0.0
    db = 20.0 * math.log10(float(ref_rms) / float(gen_rms))
    return round(max(float(max_cut_db), min(float(max_boost_db), db)), 2)


def build_dub_output_path(
    source_movie: str,
    target_lang: str,
    output_dir: str | None = None,
) -> str:
    """Build `<stem> [Dubbed-<LANG>].mkv` without ever overwriting the source file."""
    src_abs = os.path.abspath(source_movie)
    src_dir = os.path.dirname(src_abs)
    stem, ext = os.path.splitext(os.path.basename(src_abs))
    ext_low = ext.lower()
    out_ext = ext if ext_low in (".mkv", ".mp4", ".m4v", ".mov") else ".mkv"
    clean_stem = engine_shared.sanitize_filename(stem) or "movie"
    lang_tag = (target_lang or "en").strip().upper()
    out_dir = os.path.abspath(output_dir) if output_dir else os.path.join(src_dir, "Dubbed Movies")
    candidate = os.path.join(out_dir, f"{clean_stem} [Dubbed-{lang_tag}]{out_ext}")
    if os.path.normcase(os.path.abspath(candidate)) == os.path.normcase(src_abs):
        candidate = os.path.join(out_dir, f"{clean_stem} [Dubbed-{lang_tag}]_out{out_ext}")
    return candidate


def get_dubbing_venv_dir() -> str:
    """Return isolated venv path protecting the global Python 3.12 CUDA runtime."""
    return os.path.join(engine_shared.get_appdata_dir(), "dubbing_venv")


def get_dubbing_previews_dir() -> str:
    """Return safe containment directory for generated 30-second preview WAV clips."""
    d = os.path.join(engine_shared.get_appdata_dir(), "dub_previews")
    os.makedirs(d, exist_ok=True)
    return d


def _load_cfg() -> dict[str, Any]:
    p = engine_shared.get_settings_path()
    try:
        if os.path.isfile(p):
            with open(p, "r", encoding="utf-8") as f:
                data = json.load(f)
            return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}
    return {}


def get_dubbing_python() -> str | None:
    """Return path to the isolated dubbing_venv Python executable if present."""
    override = (_load_cfg().get("dubbing_python_path") or "").strip()
    if override and os.path.isfile(override):
        return override
    venv_dir = get_dubbing_venv_dir()
    cand = (
        os.path.join(venv_dir, "Scripts", "python.exe")
        if sys.platform == "win32"
        else os.path.join(venv_dir, "bin", "python")
    )
    return cand if os.path.isfile(cand) else None


def clear_dubbing_status_cache() -> None:
    global _CACHED_STATUS
    with _STATUS_LOCK:
        _CACHED_STATUS = None


def get_dubbing_status(force_refresh: bool = False) -> dict[str, Any]:
    """Probe dubbing_venv readiness (Chatterbox Multilingual + CUDA) and NLLB status."""
    global _CACHED_STATUS
    with _STATUS_LOCK:
        if _CACHED_STATUS is not None and not force_refresh:
            return dict(_CACHED_STATUS)

    py_exe = get_dubbing_python()
    chatterbox_ok = False
    has_cuda = False
    gpu_name = ""
    if py_exe:
        probe_code = (
            "import json, torch; from chatterbox.mtl_tts import ChatterboxMultilingualTTS; "
            "print(json.dumps({'cuda': bool(torch.cuda.is_available()), "
            "'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else ''}))"
        )
        try:
            res = subprocess.run(
                [py_exe, "-P", "-c", probe_code],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=vocal_separator._clean_subprocess_env(),
                timeout=25,
                creationflags=engine_shared.SUBPROCESS_FLAGS,
            )
            if res.returncode == 0 and (res.stdout or "").strip():
                info = json.loads(res.stdout.strip().splitlines()[-1])
                chatterbox_ok = True
                has_cuda = bool(info.get("cuda"))
                gpu_name = str(info.get("gpu") or "")
        except (OSError, subprocess.SubprocessError, json.JSONDecodeError):
            chatterbox_ok = False

    nllb = nllb_translator.get_status()
    active_sep = (_load_cfg().get("vocal_separator_engine") or "htdemucs").strip().lower()
    res_eid, res_name, _mp, _cp, res_note = vocal_separator.resolve_separator_engine(active_sep)
    status = {
        "available": bool(chatterbox_ok),
        "runtime_installed": bool(py_exe),
        "python_path": py_exe or "",
        "venv_dir": get_dubbing_venv_dir(),
        "has_cuda": has_cuda,
        "gpu_name": gpu_name,
        "nllb": nllb,
        "active_separator_id": res_eid,
        "active_separator_name": res_name,
        "separator_fallback_note": res_note,
    }
    with _STATUS_LOCK:
        _CACHED_STATUS = status
    return dict(status)


def _find_base_python_for_venv() -> str | None:
    """Prefer Python 3.12 (then 3.11 / 3.10) for chatterbox-tts isolated venv."""
    for py_exe in vocal_separator._candidate_python_executables():
        if not py_exe or not os.path.isfile(py_exe):
            continue
        try:
            res = subprocess.run(
                [py_exe, "-c", "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')"],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8",
                timeout=8, creationflags=engine_shared.SUBPROCESS_FLAGS,
            )
            ver = (res.stdout or "").strip()
            if ver in ("3.12", "3.11", "3.10"):
                return py_exe
        except (OSError, subprocess.SubprocessError):
            continue
    return None


def _run_pip_step(cmd: list[str], label: str) -> bool:
    print(f"INFO: {label}...", flush=True)
    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        encoding="utf-8", errors="replace", bufsize=1,
        env=vocal_separator._clean_subprocess_env(), creationflags=engine_shared.SUBPROCESS_FLAGS,
    )
    engine_shared.register_active_process(proc)
    try:
        if proc.stdout is not None:
            for line in proc.stdout:
                print(line, end="", flush=True)
        return proc.wait() == 0
    finally:
        engine_shared.clear_active_process(proc)


def install_dubbing_runtime() -> bool:
    """Create isolated %LOCALAPPDATA%\\MovieMuter\\dubbing_venv and install Chatterbox."""
    base_py = _find_base_python_for_venv()
    if not base_py:
        print("ERROR: Python 3.10-3.12 is required to install Chatterbox Multilingual.", flush=True)
        return False

    venv_dir = get_dubbing_venv_dir()
    print("[PROGRESS] 5", flush=True)
    if not get_dubbing_python():
        if not _run_pip_step([base_py, "-m", "venv", venv_dir], f"Creating isolated dubbing_venv ({base_py})"):
            return False

    venv_py = get_dubbing_python()
    if not venv_py:
        print("ERROR: dubbing_venv Python executable missing after creation.", flush=True)
        return False

    has_nvidia = bool(vocal_separator.get_status().get("has_cuda") or shutil.which("nvidia-smi"))
    torch_index = (
        ["--index-url", "https://download.pytorch.org/whl/cu124"]
        if has_nvidia
        else ["--index-url", "https://download.pytorch.org/whl/cpu"]
    )
    print("[PROGRESS] 15", flush=True)
    if not _run_pip_step([venv_py, "-m", "pip", "install", "--upgrade", "pip", "setuptools", "wheel"], "Updating pip"):
        return False
    print("[PROGRESS] 25", flush=True)
    if not _run_pip_step(
        [venv_py, "-m", "pip", "install", "torch==2.6.0", "torchaudio==2.6.0", *torch_index],
        f"Installing PyTorch 2.6.0 ({'CUDA 12.4' if has_nvidia else 'CPU'}) in dubbing_venv",
    ):
        return False
    print("[PROGRESS] 65", flush=True)
    if not _run_pip_step(
        [venv_py, "-m", "pip", "install", *_CHATTERBOX_DEPS],
        "Installing Chatterbox runtime dependencies",
    ):
        return False
    print("[PROGRESS] 85", flush=True)
    if not _run_pip_step(
        [venv_py, "-m", "pip", "install", "--no-deps", "chatterbox-tts==0.1.7"],
        "Installing chatterbox-tts 0.1.7",
    ):
        return False

    clear_dubbing_status_cache()
    st = get_dubbing_status(force_refresh=True)
    if st.get("available"):
        print("[PROGRESS] 100", flush=True)
        print("INFO: Chatterbox Multilingual runtime installed cleanly in dubbing_venv.", flush=True)
        return True
    print("ERROR: Chatterbox import probe failed after installation.", flush=True)
    return False
