"""Standalone Chatterbox Multilingual voice-clone dubbing worker subprocess.

Runs inside the isolated `%LOCALAPPDATA%\\MovieMuter\\dubbing_venv` environment
so PyTorch 2.6.0 and `chatterbox-tts` stay completely isolated from the desktop
app and the global Python 3.12 CUDA runtime.
"""

from __future__ import annotations

import inspect
import json
import os
import sys
import wave
from typing import Any

# Scrub foreign PyInstaller / Python-version directories before importing torch.
_MY_PY_DLL = f"python{sys.version_info.major}{sys.version_info.minor}.dll"


def _is_foreign_py_dir(path: str) -> bool:
    if not path or not os.path.isdir(path):
        return False
    norm = path.replace("\\", "/").lower()
    if norm.endswith("/_internal") or "/_internal/" in norm:
        return True
    try:
        for fn in os.listdir(path):
            low = fn.lower()
            if low.startswith("python3") and low.endswith(".dll") and low != _MY_PY_DLL:
                return True
    except OSError:
        pass
    return False


sys.path[:] = [p for p in sys.path if not _is_foreign_py_dir(p)]

try:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except OSError:
    pass


def _read_mono_wav_float32(wav_path: str) -> tuple[Any, int]:
    import numpy as np

    with wave.open(wav_path, "rb") as wf:
        sr = wf.getframerate()
        n_ch = wf.getnchannels()
        sw = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if sw != 2:
        raise ValueError(f"Expected 16-bit PCM WAV, got {sw * 8}-bit: {wav_path}")
    arr = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if n_ch > 1:
        arr = arr.reshape(-1, n_ch).mean(axis=1)
    return arr, sr


def _write_mono_wav_atomic(path: str, samples_1d: Any, sr: int) -> None:
    import numpy as np

    arr = np.asarray(samples_1d, dtype=np.float32).reshape(-1)
    pcm = (np.clip(arr, -1.0, 1.0) * 32767.0).astype("<i2")
    stem, ext = os.path.splitext(path)
    tmp_path = f"{stem}.tmp{ext or '.wav'}"
    with wave.open(tmp_path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sr))
        wf.writeframes(pcm.tobytes())
    os.replace(tmp_path, path)


def load_chatterbox_model(device: str = "auto") -> tuple[Any, int, str]:
    """Load ChatterboxMultilingualTTS (passing t3_model='v3' when supported)."""
    import torch
    from chatterbox.mtl_tts import ChatterboxMultilingualTTS

    want_cuda = device == "cuda" or (device == "auto" and torch.cuda.is_available())
    dev_str = "cuda" if want_cuda else "cpu"
    sig = inspect.signature(ChatterboxMultilingualTTS.from_pretrained)
    kwargs: dict[str, Any] = {"device": dev_str}
    if "t3_model" in sig.parameters:
        kwargs["t3_model"] = "v3"
    model = ChatterboxMultilingualTTS.from_pretrained(**kwargs)
    model_sr = int(getattr(model, "sr", 24000))
    return model, model_sr, dev_str


def _extract_ref_slice(
    dialogue_mono: Any,
    dlg_sr: int,
    ref_start: float,
    ref_end: float,
    offset_sec: float,
    out_wav: str,
) -> bool:
    n_tot = dialogue_mono.shape[0]
    s_i = max(0, int(round((ref_start - offset_sec) * dlg_sr)))
    e_i = min(n_tot, int(round((ref_end - offset_sec) * dlg_sr)))
    if e_i - s_i < int(dlg_sr * 0.25):
        return False
    _write_mono_wav_atomic(out_wav, dialogue_mono[s_i:e_i], dlg_sr)
    return True


def _emit_progress(progress_range: list[int] | None, done: int, total: int) -> None:
    if not progress_range or len(progress_range) != 2 or total <= 0:
        return
    p_lo, p_hi = int(progress_range[0]), int(progress_range[1])
    pct = p_lo + int((done / float(total)) * (p_hi - p_lo))
    print(f"[PROGRESS] {max(p_lo, min(p_hi, pct))}", flush=True)


def main() -> int:
    if len(sys.argv) < 2 or not os.path.isfile(sys.argv[1]):
        print("ERROR: Missing dubbing worker job JSON path.", flush=True)
        return 1

    with open(sys.argv[1], "r", encoding="utf-8") as f:
        cfg = json.load(f)

    dialogue_wav = cfg["dialogue_wav"]
    offset_sec = float(cfg.get("offset_sec") or 0.0)
    cues = list(cfg.get("cues") or [])
    out_dir = cfg["output_dir"]
    out_json = cfg["output_json"]
    target_lang = str(cfg["target_lang"])
    exaggeration = float(cfg.get("exaggeration", 0.5))
    cfg_weight = float(cfg.get("cfg_weight", 0.3))
    progress_range = cfg.get("progress_range")
    os.makedirs(out_dir, exist_ok=True)

    dialogue_mono, dlg_sr = _read_mono_wav_float32(dialogue_wav)
    model, model_sr, dev_str = load_chatterbox_model(str(cfg.get("device") or "auto"))
    print(
        f"INFO: Chatterbox Multilingual loaded on {dev_str} (sr={model_sr}) for {len(cues)} cue(s).",
        flush=True,
    )

    ref_tmp = os.path.join(out_dir, "active_ref.wav")
    out_cues: list[dict[str, Any]] = []
    for idx, cue in enumerate(cues):
        entry = dict(cue)
        text = str(cue.get("text") or "").strip()
        if not text:
            out_cues.append(entry)
            continue
        has_ref = _extract_ref_slice(
            dialogue_mono,
            dlg_sr,
            float(cue.get("ref_start", cue["start"])),
            float(cue.get("ref_end", cue["end"])),
            offset_sec,
            ref_tmp,
        )
        try:
            gen_kwargs: dict[str, Any] = {
                "text": text,
                "language_id": target_lang,
                "exaggeration": exaggeration,
                "cfg_weight": cfg_weight,
            }
            if has_ref:
                gen_kwargs["audio_prompt_path"] = ref_tmp
            wav_tensor = model.generate(**gen_kwargs)
            if hasattr(wav_tensor, "detach"):
                wav_np = wav_tensor.detach().float().cpu().numpy()
            else:
                wav_np = wav_tensor
            if getattr(wav_np, "ndim", 1) > 1:
                wav_np = wav_np.mean(axis=0)
            cue_wav = os.path.join(out_dir, f"cue_{idx:05d}.wav")
            _write_mono_wav_atomic(cue_wav, wav_np, model_sr)
            entry["wav_path"] = cue_wav
        except (RuntimeError, ValueError, OSError) as exc:
            print(f"WARNING: Skipped cue {idx} ({exc})", flush=True)
        out_cues.append(entry)
        _emit_progress(progress_range, idx + 1, len(cues))

    if os.path.exists(ref_tmp):
        try:
            os.remove(ref_tmp)
        except OSError:
            pass

    tmp_out = out_json + ".tmp"
    with open(tmp_out, "w", encoding="utf-8") as f:
        json.dump({"cues": out_cues}, f)
    os.replace(tmp_out, out_json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
