"""Standalone PyTorch/torchaudio MMS-300M CTC forced-alignment worker.

Runs inside an external Python environment that has PyTorch, torchaudio, numpy,
and safetensors installed so the main frozen desktop executable stays compact.
"""

from __future__ import annotations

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

# HF vocab indices matching torchaudio MMS_FA aux head: <blank> + a..x (28 rows).
_MMS_AUX_INDICES = (0,) + tuple(range(4, 31))


def remap_hf_mms_state_dict(hf_sd: dict[str, Any]) -> dict[str, Any]:
    """Remap HuggingFace mms-300m-1130-forced-aligner keys to torchaudio MMS_FA."""
    import torch

    remapped: dict[str, Any] = {}
    idx_tensor = torch.tensor(_MMS_AUX_INDICES, dtype=torch.long)
    for key, tensor in hf_sd.items():
        if key == "lm_head.weight":
            remapped["aux.weight"] = tensor.index_select(0, idx_tensor)
        elif key == "lm_head.bias":
            remapped["aux.bias"] = tensor.index_select(0, idx_tensor)
        elif key.startswith("wav2vec2.feature_extractor."):
            remapped[key.replace("wav2vec2.feature_extractor.", "feature_extractor.", 1)] = tensor
        elif key.startswith("wav2vec2.feature_projection."):
            remapped[key.replace("wav2vec2.feature_projection.", "encoder.feature_projection.", 1)] = tensor
        elif key.startswith("wav2vec2.encoder."):
            remapped[key.replace("wav2vec2.encoder.", "encoder.transformer.", 1)] = tensor
        else:
            remapped[key] = tensor
    return remapped


def load_mms_fa_model(model_path: str, device: str = "auto") -> tuple[Any, dict[str, int], Any]:
    """Load MMS-300M safetensors weights strictly into torchaudio's MMS_FA model."""
    import torch
    import torchaudio
    from safetensors.torch import load_file
    from torchaudio.pipelines._wav2vec2 import utils as w2v_utils

    bundle = torchaudio.pipelines.MMS_FA
    base_model = w2v_utils._get_model(bundle._model_type, bundle._params)
    hf_sd = load_file(model_path, device="cpu")
    remapped = remap_hf_mms_state_dict(hf_sd)
    base_model.load_state_dict(remapped, strict=True)
    model = w2v_utils._extend_model(
        base_model,
        normalize_waveform=True,
        apply_log_softmax=True,
        append_star=True,
    )
    want_cuda = device == "cuda" or (device == "auto" and torch.cuda.is_available())
    dev = torch.device("cuda" if want_cuda else "cpu")
    model = model.to(dev).train(False)
    return model, bundle.get_dict(), dev


def _tokenize_words(words: list[str], token_dict: dict[str, int]) -> tuple[list[list[int]], list[list[str]]]:
    token_lists: list[list[int]] = []
    char_lists: list[list[str]] = []
    for word in words:
        toks: list[int] = []
        chars: list[str] = []
        for ch in word:
            tid = token_dict.get(ch)
            if tid is not None and tid != 0:
                toks.append(tid)
                chars.append(ch)
        token_lists.append(toks)
        char_lists.append(chars)
    return token_lists, char_lists


def align_clip_waveform(
    model: Any,
    waveform_1d: Any,
    transcript_words: list[str],
    token_dict: dict[str, int],
    device: Any,
    clip_start_sec: float,
    sample_rate: int = 16000,
    use_wildcards: bool = True,
) -> list[dict[str, Any]]:
    """Run CTC forced alignment on one 16 kHz mono clip and return per-char spans."""
    import torch
    import torchaudio.functional as ta_F

    if waveform_1d is None or waveform_1d.numel() < 400 or not transcript_words:
        return []

    framed = ["*", *transcript_words, "*"] if use_wildcards else list(transcript_words)
    token_lists, char_lists = _tokenize_words(framed, token_dict)
    flat_tokens = [tid for group in token_lists for tid in group]
    if not flat_tokens:
        return []

    inp = waveform_1d.to(device=device, dtype=torch.float32).unsqueeze(0)
    with torch.inference_mode():
        if device.type == "cuda":
            with torch.amp.autocast("cuda", dtype=torch.float16):
                emission, _ = model(inp)
        else:
            emission, _ = model(inp)

    emission_2d = emission[0].float()
    n_frames = int(emission_2d.shape[0])
    if n_frames < len(flat_tokens) + 2:
        return []

    targets = torch.tensor([flat_tokens], dtype=torch.int32, device=emission_2d.device)
    aligned_tokens, scores = ta_F.forced_align(emission_2d.unsqueeze(0), targets, blank=0)
    probs = scores[0].exp()
    spans = ta_F.merge_tokens(aligned_tokens[0], probs, blank=0)
    if len(spans) != len(flat_tokens):
        return []

    sec_per_frame = (float(waveform_1d.numel()) / float(sample_rate)) / float(n_frames)
    results: list[dict[str, Any]] = []
    cursor = 0
    word_slice = range(1, len(framed) - 1) if use_wildcards else range(len(framed))
    offset_skip = len(token_lists[0]) if use_wildcards else 0
    cursor = offset_skip

    for w_idx in word_slice:
        w_tok_len = len(token_lists[w_idx])
        w_chars = char_lists[w_idx]
        w_spans = spans[cursor : cursor + w_tok_len]
        cursor += w_tok_len
        char_entries = [
            {
                "char": ch,
                "start": round(clip_start_sec + float(sp.start) * sec_per_frame, 4),
                "end": round(clip_start_sec + float(sp.end) * sec_per_frame, 4),
                "score": round(float(sp.score), 4),
            }
            for ch, sp in zip(w_chars, w_spans)
        ]
        results.append({"word": framed[w_idx], "chars": char_entries})
    return results


def _load_mono_wav_float32(wav_path: str) -> tuple[Any, int]:
    import numpy as np

    with wave.open(wav_path, "rb") as wf:
        sr = wf.getframerate()
        n_ch = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if sampwidth != 2:
        raise ValueError(f"Expected 16-bit PCM WAV, got {sampwidth * 8}-bit")
    data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if n_ch > 1:
        data = data.reshape(-1, n_ch).mean(axis=1)
    return data, sr


def _emit_progress(progress_range: list[int] | None, idx: int, total: int) -> None:
    if not progress_range or len(progress_range) != 2 or total <= 0:
        return
    p_lo, p_hi = int(progress_range[0]), int(progress_range[1])
    pct = p_lo + int(((idx + 1) / float(total)) * (p_hi - p_lo))
    print(f"[PROGRESS] {max(p_lo, min(p_hi, pct))}", flush=True)


def main() -> int:
    if len(sys.argv) < 2 or not os.path.isfile(sys.argv[1]):
        print("ERROR: Missing phoneme aligner job JSON path.", flush=True)
        return 1

    import torch

    with open(sys.argv[1], "r", encoding="utf-8") as f:
        cfg = json.load(f)

    wav_path = cfg["wav_path"]
    model_path = cfg["model_path"]
    out_json = cfg["output_json"]
    tasks = list(cfg.get("tasks") or [])
    progress_range = cfg.get("progress_range")

    audio_np, sr = _load_mono_wav_float32(wav_path)
    model, token_dict, dev = load_mms_fa_model(model_path, device=str(cfg.get("device") or "auto"))
    print(f"INFO: MMS-300M CTC aligner loaded on {dev} for {len(tasks)} mute window(s).", flush=True)

    results: list[dict[str, Any]] = []
    for idx, task in enumerate(tasks):
        s_samp = max(0, int(round(float(task["wav_start"]) * sr)))
        e_samp = min(audio_np.shape[0], int(round(float(task["wav_end"]) * sr)))
        clip_t = torch.from_numpy(audio_np[s_samp:e_samp])
        try:
            words_out = align_clip_waveform(
                model,
                clip_t,
                list(task.get("transcript_words") or []),
                token_dict,
                dev,
                clip_start_sec=float(task["clip_start"]),
                sample_rate=sr,
                use_wildcards=bool(task.get("use_wildcards", True)),
            )
        except (ValueError, RuntimeError) as exc:
            print(f"DEBUG: CTC align skipped region {task.get('region_index')}: {exc}", flush=True)
            words_out = []
        results.append({
            "region_index": int(task["region_index"]),
            "target_indices": list(task.get("target_indices") or []),
            "words": words_out,
        })
        _emit_progress(progress_range, idx, len(tasks))

    tmp_out = out_json + ".tmp"
    with open(tmp_out, "w", encoding="utf-8") as f:
        json.dump({"results": results}, f)
    os.replace(tmp_out, out_json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
