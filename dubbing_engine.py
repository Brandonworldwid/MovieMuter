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
import tempfile
import threading
import wave
from typing import Any

import numpy as np

import cuda_manager
import engine_shared
import nllb_translator
import subtitle_censor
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


def _read_wav_float32(path: str) -> tuple[np.ndarray, int]:
    """Read 16-bit PCM WAV into (C, T) float32 array in [-1, 1]."""
    with wave.open(path, "rb") as wf:
        sr = wf.getframerate()
        n_ch = wf.getnchannels()
        sw = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if sw != 2:
        raise ValueError(f"Expected 16-bit PCM WAV, got {sw * 8}-bit: {path}")
    arr = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    return arr.reshape(-1, n_ch).T.copy(), sr


def _resample_and_tempo_to_44k(src_wav: str, dst_wav: str, target_sr: int, atempo: str | None) -> bool:
    ffmpeg_exe = engine_shared.resolve_ffmpeg()
    af = [atempo] if atempo else []
    af.extend([f"aresample={target_sr}", "aformat=channel_layouts=stereo"])
    res = subprocess.run(
        [ffmpeg_exe, "-nostdin", "-protocol_whitelist", "file,pipe", "-v", "error", "-y",
         "-i", src_wav, "-af", ",".join(af), "-c:a", "pcm_s16le", dst_wav],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=60,
        creationflags=engine_shared.SUBPROCESS_FLAGS,
    )
    return res.returncode == 0 and os.path.isfile(dst_wav) and os.path.getsize(dst_wav) > 44


def assemble_dubbed_audio(
    bed_wav: str,
    cue_entries: list[dict[str, Any]],
    output_wav: str,
    *,
    clip_offset_sec: float = 0.0,
    total_dur_sec: float | None = None,
    bed_duck_gain: float = 0.708,
) -> bool:
    """Mix time-fitted, RMS-matched dubbed cues over the stereo bed with soft fades."""
    bed, sr = _read_wav_float32(bed_wav)
    if bed.shape[0] == 1:
        bed = np.repeat(bed, 2, axis=0)
    n_samples = int(round(total_dur_sec * sr)) if total_dur_sec else bed.shape[1]
    if bed.shape[1] < n_samples:
        bed = np.pad(bed, ((0, 0), (0, n_samples - bed.shape[1])))
    elif bed.shape[1] > n_samples:
        bed = bed[:, :n_samples]

    speech_mix = np.zeros((2, n_samples), dtype=np.float32)
    duck_mask = np.zeros(n_samples, dtype=np.float32)
    fade_n = max(1, int(round(0.015 * sr)))
    work_dir = tempfile.mkdtemp(prefix="mm_dubmix_")
    try:
        for idx, cue in enumerate(cue_entries):
            c_wav = cue.get("wav_path") or ""
            if not c_wav or not os.path.isfile(c_wav):
                continue
            raw_gen, gen_sr = _read_wav_float32(c_wav)
            gen_dur = raw_gen.shape[1] / float(max(1, gen_sr))
            slot_end = float(cue.get("max_slot_end", cue["end"]))
            atempo = build_atempo_filter(gen_dur, max(0.15, slot_end - float(cue["start"])))
            fitted_path = os.path.join(work_dir, f"fit_{idx}.wav")
            if not _resample_and_tempo_to_44k(c_wav, fitted_path, sr, atempo):
                continue
            sig, _ = _read_wav_float32(fitted_path)
            if sig.shape[1] == 0:
                continue

            ref_rms = float(cue.get("ref_rms") or 0.0)
            gen_rms = float(np.sqrt(np.mean(sig * sig))) if sig.size else 0.0
            gain_db = compute_rms_gain_db(ref_rms, gen_rms)
            if gain_db != 0.0:
                sig *= float(10.0 ** (gain_db / 20.0))

            fn = min(fade_n, sig.shape[1] // 2)
            if fn > 0:
                ramp = 0.5 - 0.5 * np.cos(np.linspace(0.0, math.pi, fn, dtype=np.float32))
                sig[:, :fn] *= ramp
                sig[:, -fn:] *= ramp[::-1]

            s_pos = max(0, int(round((float(cue["start"]) - clip_offset_sec) * sr)))
            if s_pos >= n_samples:
                continue
            avail = min(sig.shape[1], n_samples - s_pos)
            speech_mix[:, s_pos : s_pos + avail] += sig[:, :avail]
            duck_mask[s_pos : s_pos + avail] = 1.0

        bed_gain = 1.0 - duck_mask * (1.0 - float(bed_duck_gain))
        mixed = bed * bed_gain[np.newaxis, :] + speech_mix
        peak = float(np.max(np.abs(mixed))) if mixed.size else 0.0
        if peak > 0.98:
            mixed = np.tanh(mixed / peak * 1.15) * 0.98

        out_stem, out_ext = os.path.splitext(output_wav)
        tmp_out = f"{out_stem}.tmp{out_ext or '.wav'}"
        pcm = (np.clip(mixed.T, -1.0, 1.0) * 32767.0).astype("<i2")
        with wave.open(tmp_out, "wb") as wf:
            wf.setnchannels(2)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm.tobytes())
        os.replace(tmp_out, output_wav)
        return os.path.isfile(output_wav) and os.path.getsize(output_wav) > 44
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def remux_dubbed_video(
    source_movie: str,
    dubbed_audio_wav: str,
    final_output: str,
    *,
    target_lang: str = "en",
    make_default: bool = True,
    keep_original_audio: bool = True,
    pre_probed_media: dict[str, Any] | None = None,
) -> bool:
    """Remux dubbed audio into final_output via atomic temp file and lossless -c:v copy."""
    media = pre_probed_media if pre_probed_media is not None else engine_shared.probe_media(source_movie)
    orig_tracks = media.get("audio_tracks") or []
    lang_info = nllb_translator.get_language_info(target_lang) or {"name": target_lang.upper(), "iso3": "und"}
    out_dir = os.path.dirname(os.path.abspath(final_output))
    os.makedirs(out_dir, exist_ok=True)
    stem, ext = os.path.splitext(final_output)
    tmp_out = f"{stem}.tmp{ext or '.mkv'}"
    is_mp4 = (ext or "").lower() in (".mp4", ".m4v", ".mov")

    cmd = [
        engine_shared.resolve_ffmpeg(), "-nostdin", "-protocol_whitelist", "file,pipe", "-y",
        "-i", source_movie, "-i", dubbed_audio_wav,
        "-map", "0:v:0?", "-map_metadata", "0", "-map_chapters", "0",
    ]
    codec_args = ["-c:v", "copy"]
    out_a = 0
    if keep_original_audio:
        for i in range(len(orig_tracks)):
            cmd.extend(["-map", f"0:a:{i}"])
            codec_args.extend([f"-c:a:{out_a}", "copy"])
            if make_default:
                codec_args.extend([f"-disposition:a:{out_a}", "0"])
            out_a += 1

    cmd.extend(["-map", "1:a:0"])
    codec_args.extend([
        f"-c:a:{out_a}", "aac", f"-b:a:{out_a}", "320k",
        f"-metadata:s:a:{out_a}", f"language={lang_info['iso3']}",
        f"-metadata:s:a:{out_a}", f"title=AI Dub ({lang_info['name']})",
        f"-disposition:a:{out_a}", "default" if make_default else "0",
    ])
    if is_mp4:
        cmd.extend(["-movflags", "+faststart"])
    else:
        cmd.extend(["-map", "0:s?", "-map", "0:t?"])
        codec_args.extend(["-c:s", "copy", "-c:t", "copy"])
    cmd.extend(codec_args)
    cmd.append(tmp_out)

    try:
        res = subprocess.run(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            encoding="utf-8", errors="replace", timeout=900,
            creationflags=engine_shared.SUBPROCESS_FLAGS,
        )
        if res.returncode != 0 or not os.path.isfile(tmp_out) or os.path.getsize(tmp_out) <= 0:
            print(f"ERROR: Dubbed remux failed (code {res.returncode}): {(res.stderr or '')[-400:]}", flush=True)
            return False
        os.replace(tmp_out, final_output)
        return True
    finally:
        if os.path.exists(tmp_out):
            try:
                os.remove(tmp_out)
            except OSError:
                pass


def _get_dubbing_worker_path() -> str:
    candidates: list[str] = []
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidates.extend([
            os.path.join(meipass, "workers", "dubbing_worker.py"),
            os.path.join(meipass, "dubbing_worker.py"),
        ])
    if getattr(sys, "frozen", False):
        exe_dir = os.path.dirname(sys.executable)
        candidates.extend([
            os.path.join(exe_dir, "_internal", "workers", "dubbing_worker.py"),
            os.path.join(exe_dir, "workers", "dubbing_worker.py"),
            os.path.join(exe_dir, "dubbing_worker.py"),
        ])
    candidates.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "dubbing_worker.py"))
    for p in candidates:
        if os.path.isfile(p):
            return p
    return candidates[-1]


def _extract_embedded_srt(movie_path: str, sub_stream_idx: int, out_srt: str) -> bool:
    res = subprocess.run(
        [engine_shared.resolve_ffmpeg(), "-nostdin", "-protocol_whitelist", "file,pipe",
         "-y", "-v", "error", "-i", movie_path, "-map", f"0:s:{int(sub_stream_idx)}",
         "-vn", "-an", "-dn", "-c:s", "srt", out_srt],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=120,
        creationflags=engine_shared.SUBPROCESS_FLAGS,
    )
    return res.returncode == 0 and os.path.isfile(out_srt) and os.path.getsize(out_srt) > 4


def _run_whisper_subtitle_script(
    dialogue_wav: str,
    work_dir: str,
    *,
    model_name: str,
    source_lang: str,
    task: str,
    offset_sec: float = 0.0,
) -> list[dict[str, Any]]:
    wav_16k = os.path.join(work_dir, "dlg_16k.wav")
    out_srt = os.path.join(work_dir, "whisper_script.srt")
    cfg_path = os.path.join(work_dir, "whisper_sub_cfg.json")
    res = subprocess.run(
        [engine_shared.resolve_ffmpeg(), "-nostdin", "-protocol_whitelist", "file,pipe",
         "-y", "-v", "error", "-i", dialogue_wav, "-ac", "1", "-ar", "16000",
         "-c:a", "pcm_s16le", wav_16k],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=300,
        creationflags=engine_shared.SUBPROCESS_FLAGS,
    )
    if res.returncode != 0 or not os.path.isfile(wav_16k):
        raise RuntimeError("Failed to prepare 16 kHz dialogue WAV for Whisper script extraction.")

    cmd = (
        [os.path.join(os.path.dirname(sys.executable), "subtitle_worker.exe")]
        if getattr(sys, "frozen", False)
        else [sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "subtitle_worker.py")]
    )
    payload = {
        "audio_path": wav_16k,
        "output_sub_path": out_srt,
        "device": "cuda" if cuda_manager.is_cuda_installed() else "cpu",
        "model_name": model_name,
        "language": source_lang or "auto",
        "task": task,
        "suppress_music": False,
        "smart_padding": False,
        "format_type": "srt",
        "force_transcribe": True,
        "vad_filter": True,
    }
    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump(payload, f)
    if not _run_pip_step([*cmd, "--config", cfg_path], f"Running Whisper ({model_name}, task={task})"):
        raise RuntimeError("Whisper subtitle script extraction failed.")
    cues = subtitle_censor.parse_srt(subtitle_censor.read_text_auto(out_srt))
    if offset_sec > 0.0:
        for c in cues:
            c["start"] = float(c["start"]) + offset_sec
            c["end"] = float(c["end"]) + offset_sec
    return cues


def _load_dub_script_cues(
    movie_path: str,
    dialogue_wav: str,
    work_dir: str,
    *,
    target_lang: str,
    source_lang: str,
    script_mode: str,
    srt_path: str | None,
    subtitle_stream_index: int | None,
    whisper_model: str,
    preview_start_sec: float | None,
    preview_end_sec: float | None,
) -> list[dict[str, Any]]:
    mode = (script_mode or "auto").strip().lower()
    raw_cues: list[dict[str, Any]] = []
    from_external_or_embedded = False

    if mode in ("auto", "subtitle", "nllb") and srt_path and os.path.isfile(srt_path):
        raw_cues = subtitle_censor.parse_srt(subtitle_censor.read_text_auto(srt_path))
        from_external_or_embedded = True
    elif mode in ("auto", "subtitle", "nllb") and subtitle_stream_index is not None:
        emb_srt = os.path.join(work_dir, "embedded.srt")
        if _extract_embedded_srt(movie_path, subtitle_stream_index, emb_srt):
            raw_cues = subtitle_censor.parse_srt(subtitle_censor.read_text_auto(emb_srt))
            from_external_or_embedded = True

    if not raw_cues:
        if mode == "subtitle":
            raise FileNotFoundError("Select a valid target .srt file or embedded text subtitle track.")
        w_task = "translate" if (target_lang == "en" and mode in ("auto", "whisper_en")) else "transcribe"
        raw_cues = _run_whisper_subtitle_script(
            dialogue_wav, work_dir, model_name=whisper_model, source_lang=source_lang,
            task=w_task, offset_sec=float(preview_start_sec or 0.0),
        )
        if w_task == "translate":
            return prepare_dub_cues(raw_cues, start_sec=preview_start_sec, end_sec=preview_end_sec)

    cues = prepare_dub_cues(raw_cues, start_sec=preview_start_sec, end_sec=preview_end_sec)
    if not cues:
        return []
    need_nllb = mode == "nllb" or (
        mode == "auto" and not from_external_or_embedded and source_lang != target_lang
    )
    if need_nllb:
        if not source_lang or source_lang == "auto":
            raise ValueError("Select an explicit Source Language for offline NLLB-200 translation.")
        if source_lang != target_lang:
            translated = nllb_translator.translate_lines(
                [c["text"] for c in cues], source_lang, target_lang
            )
            for c, tr in zip(cues, translated):
                if tr.strip():
                    c["text"] = tr.strip()
    return cues


def _measure_cue_ref_rms(dialogue_arr: np.ndarray, sr: int, cues: list[dict[str, Any]], offset_sec: float) -> None:
    n_tot = dialogue_arr.shape[1]
    for cue in cues:
        s_i = max(0, int(round((float(cue["ref_start"]) - offset_sec) * sr)))
        e_i = min(n_tot, int(round((float(cue["ref_end"]) - offset_sec) * sr)))
        if e_i > s_i:
            seg = dialogue_arr[:, s_i:e_i]
            cue["ref_rms"] = float(np.sqrt(np.mean(seg * seg)))
        else:
            cue["ref_rms"] = 0.0


def run_dubbing_pipeline(
    movie_path: str,
    *,
    target_lang: str,
    source_lang: str = "auto",
    script_mode: str = "auto",
    srt_path: str | None = None,
    subtitle_stream_index: int | None = None,
    audio_track_index: int = 0,
    separator_engine: str | None = None,
    whisper_model: str | None = None,
    exaggeration: float = 0.5,
    cfg_weight: float = 0.3,
    make_default: bool = True,
    keep_original_audio: bool = True,
    preview_start_sec: float | None = None,
    preview_duration_sec: float | None = 30.0,
    output_path: str | None = None,
) -> dict[str, Any]:
    """Run local AI voice-clone dubbing (30s preview WAV or lossless full-movie MKV)."""
    if not movie_path or not os.path.isfile(movie_path):
        raise FileNotFoundError(f"Video file not found: {movie_path}")
    if not nllb_translator.get_language_info(target_lang):
        raise ValueError(f"Unsupported target language: {target_lang}")
    status = get_dubbing_status()
    if not status.get("available"):
        raise RuntimeError("Chatterbox Multilingual runtime is not installed in dubbing_venv.")

    cfg = _load_cfg()
    active_sep = (separator_engine or cfg.get("vocal_separator_engine") or "htdemucs").strip().lower()
    active_whisper = (whisper_model or cfg.get("whisper_model") or "base.en").strip()
    media = engine_shared.probe_media(movie_path)
    total_dur = float(media.get("duration") or 0.0)
    tracks = media.get("audio_tracks") or []
    t_idx = max(0, min(int(audio_track_index), len(tracks) - 1)) if tracks else 0
    t_start = tracks[t_idx].get("start_time") if tracks else None

    is_preview = preview_start_sec is not None
    win_s = max(0.0, float(preview_start_sec)) if is_preview else None
    win_e = (win_s + max(5.0, float(preview_duration_sec or 30.0))) if is_preview and win_s is not None else None
    if is_preview and total_dur > 0 and win_e is not None:
        win_e = min(total_dur, win_e)

    work_dir = tempfile.mkdtemp(prefix="mm_dub_")
    try:
        dlg_wav = os.path.join(work_dir, "dialogue.wav")
        bed_wav = os.path.join(work_dir, "bed.wav")
        print("[STEP] 1", flush=True)
        print("[PROGRESS] 5", flush=True)
        if not vocal_separator.separate_stems(
            movie_path, dlg_wav, bed_wav,
            stream_index=t_idx, start_sec=win_s, end_sec=win_e,
            audio_start_time=t_start, total_duration=total_dur,
            progress_range=(5, 32), engine=active_sep,
        ):
            raise RuntimeError("Stem separation failed — check AI separation runtime & logs.")

        print("[STEP] 2", flush=True)
        cues = _load_dub_script_cues(
            movie_path, dlg_wav, work_dir,
            target_lang=target_lang, source_lang=source_lang, script_mode=script_mode,
            srt_path=srt_path, subtitle_stream_index=subtitle_stream_index,
            whisper_model=active_whisper, preview_start_sec=win_s, preview_end_sec=win_e,
        )
        if not cues:
            raise RuntimeError("No dialogue cues found in the selected range or script.")

        offset = float(win_s or 0.0)
        cues = select_reference_windows(cues, total_duration=total_dur or None)
        dlg_arr, dlg_sr = _read_wav_float32(dlg_wav)
        _measure_cue_ref_rms(dlg_arr, dlg_sr, cues, offset)

        cues_dir = os.path.join(work_dir, "cues")
        os.makedirs(cues_dir, exist_ok=True)
        job_json = os.path.join(work_dir, "dub_job.json")
        out_json = os.path.join(work_dir, "dub_out.json")
        with open(job_json, "w", encoding="utf-8") as f:
            json.dump({
                "dialogue_wav": dlg_wav,
                "offset_sec": offset,
                "cues": cues,
                "output_dir": cues_dir,
                "output_json": out_json,
                "target_lang": target_lang,
                "exaggeration": float(exaggeration),
                "cfg_weight": float(cfg_weight),
                "progress_range": [38, 86],
            }, f)

        print("[STEP] 3", flush=True)
        worker_script = _get_dubbing_worker_path()
        if not _run_pip_step(
            [status["python_path"], "-P", worker_script, job_json],
            f"Synthesizing {len(cues)} dubbed cue(s) in '{target_lang}' via Chatterbox Multilingual",
        ):
            raise RuntimeError("Chatterbox voice-clone synthesis failed.")
        with open(out_json, "r", encoding="utf-8") as f:
            synth_items = list(json.load(f).get("cues") or [])

        print("[STEP] 4", flush=True)
        dub_wav = os.path.join(work_dir, "dubbed_mix.wav")
        clip_dur = (win_e - win_s) if (is_preview and win_s is not None and win_e is not None) else None
        if not assemble_dubbed_audio(
            bed_wav, synth_items, dub_wav,
            clip_offset_sec=offset, total_dur_sec=clip_dur,
        ):
            raise RuntimeError("Failed to assemble dubbed audio track.")

        dubbed_count = sum(1 for c in synth_items if c.get("wav_path"))
        if is_preview:
            base = engine_shared.sanitize_filename(os.path.splitext(os.path.basename(movie_path))[0])[:40]
            prev_path = os.path.join(get_dubbing_previews_dir(), f"{base}_{target_lang}_{int(offset)}s.wav")
            shutil.copy2(dub_wav, prev_path)
            print("[PROGRESS] 100", flush=True)
            return {"ok": True, "preview_wav": prev_path, "cues_dubbed": dubbed_count}

        final_out = output_path or build_dub_output_path(movie_path, target_lang)
        if not remux_dubbed_video(
            movie_path, dub_wav, final_out,
            target_lang=target_lang, make_default=make_default,
            keep_original_audio=keep_original_audio, pre_probed_media=media,
        ):
            raise RuntimeError("Failed to remux dubbed audio track into video.")
        print("[PROGRESS] 100", flush=True)
        return {"ok": True, "output_file": final_out, "cues_dubbed": dubbed_count}
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
