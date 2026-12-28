"""Surgical Phoneme Dip boundary selector and MMS-300M CTC alignment coordinator.

Pure boundary-selection helpers live here so they are safe to import without
PyTorch or torchaudio installed in the main desktop process.
"""

from __future__ import annotations

import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unicodedata
from typing import Any

import audio_clip_extractor
import engine_shared
import vocal_separator

MMS_REPO_ID = "MahmoudAshraf/mms-300m-1130-forced-aligner"
MMS_REPO_FOLDER = "models--MahmoudAshraf--mms-300m-1130-forced-aligner"
MMS_ALPHABET = frozenset("abcdefghijklmnopqrstuvwxyz'")
VOWELS = frozenset("aeiouy")
STRICT_FULL_WORD_ROOTS = frozenset({"god", "jesus", "christ"})
PROFANE_ROOTS = (
    "bastard", "bitch", "whore", "prick", "pussy",
    "fuck", "shit", "cunt", "dick", "cock", "damn",
    "hell", "piss", "slut", "twat", "wank", "arse",
)
VALID_DIP_STYLES = ("phoneme_core", "tight_word")


def normalize_for_mms(word: str) -> str:
    """Normalize a word to MMS_FA lowercase Latin + apostrophe alphabet."""
    if not word:
        return ""
    decomposed = unicodedata.normalize("NFKD", str(word))
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch)).lower()
    return "".join(ch for ch in stripped if ch in MMS_ALPHABET).strip("'")


def normalize_dip_style(style: str | None) -> str:
    """Return a valid dip style ('phoneme_core' or 'tight_word')."""
    return "tight_word" if (style or "").strip().lower() == "tight_word" else "phoneme_core"


def _find_profane_root_bounds(w_norm: str) -> tuple[int, int]:
    """Return (lo, hi) slice for the first matching profane root, else full word."""
    for root in PROFANE_ROOTS:
        idx = w_norm.find(root)
        if idx >= 0:
            return idx, idx + len(root)
    return 0, len(w_norm)


def _clamp_with_neighbors(
    out_s: float,
    out_e: float,
    slice_start: float,
    slice_end: float,
    prev_word_end: float | None,
    next_word_start: float | None,
) -> tuple[float, float]:
    """Clamp outer margins so neighboring clean speech is preserved."""
    if prev_word_end is not None:
        out_s = max(out_s, min(slice_start, float(prev_word_end) + 0.010))
    if next_word_start is not None:
        out_e = min(out_e, max(slice_end, float(next_word_start) - 0.010))
    min_width = 0.060
    width = out_e - out_s
    if width < min_width:
        half_grow = (min_width - width) / 2.0
        out_s = max(0.0, out_s - half_grow)
        out_e = out_e + half_grow
        if out_e - out_s < min_width:
            out_e = out_s + min_width
    return round(out_s, 3), round(out_e, 3)


def select_phoneme_dip_span(
    word: str,
    char_spans: list[dict[str, Any]],
    style: str = "phoneme_core",
    *,
    prev_word_end: float | None = None,
    next_word_start: float | None = None,
    min_confidence: float = 0.15,
) -> tuple[float, float] | None:
    """Compute a millisecond dip span (start, end) from aligned per-char spans."""
    if not char_spans:
        return None
    scores = [float(c.get("score", 0.0)) for c in char_spans]
    if (sum(scores) / len(scores)) < float(min_confidence):
        return None

    word_start = float(char_spans[0]["start"])
    word_end = float(char_spans[-1]["end"])
    if (word_end - word_start) <= 0.01:
        return None

    w_norm = "".join(str(c.get("char", "")) for c in char_spans).lower() or normalize_for_mms(word)
    dip_style = normalize_dip_style(style)
    is_sacred = w_norm in STRICT_FULL_WORD_ROOTS or any(r in w_norm for r in STRICT_FULL_WORD_ROOTS)

    if dip_style == "tight_word" or len(w_norm) <= 3 or is_sacred:
        slice_start, slice_end = word_start, word_end
        pre_pad, post_pad = 0.025, 0.035
    else:
        r_lo, r_hi = _find_profane_root_bounds(w_norm)
        root_chars = char_spans[r_lo:r_hi] if r_hi <= len(char_spans) else char_spans
        r_start, r_end = float(root_chars[0]["start"]), float(root_chars[-1]["end"])
        v_idx = next((i for i, c in enumerate(root_chars) if str(c.get("char", "")).lower() in VOWELS), -1)

        keep_onset = False
        if r_lo == 0 and 1 <= v_idx <= 2:
            v_start = float(root_chars[v_idx]["start"])
            keep_onset = (v_start - r_start) <= 0.45 * (r_end - r_start) and (r_end - v_start) >= 0.06

        if keep_onset:
            slice_start, slice_end, pre_pad, post_pad = float(root_chars[v_idx]["start"]), r_end, 0.015, 0.025
        else:
            slice_start, slice_end, pre_pad, post_pad = r_start, r_end, 0.020, 0.030

    return _clamp_with_neighbors(
        max(0.0, slice_start - pre_pad),
        slice_end + post_pad,
        slice_start,
        slice_end,
        prev_word_end,
        next_word_start,
    )


def select_phrase_dip_span(
    word_results: list[dict[str, Any]],
    target_indices: list[int],
    style: str = "phoneme_core",
    min_confidence: float = 0.15,
) -> tuple[float, float] | None:
    """Compute a combined dip span covering all target words in a phrase.

    Returns None if any target word fails confidence so callers fall back safely.
    """
    if not word_results or not target_indices:
        return None
    target_set = set(target_indices)
    starts: list[float] = []
    ends: list[float] = []

    for idx in target_indices:
        if idx < 0 or idx >= len(word_results):
            return None
        item = word_results[idx]
        prev_end = None
        if idx > 0 and (idx - 1) not in target_set:
            prev_chars = word_results[idx - 1].get("chars") or []
            if prev_chars:
                prev_end = float(prev_chars[-1]["end"])
        next_start = None
        if idx + 1 < len(word_results) and (idx + 1) not in target_set:
            next_chars = word_results[idx + 1].get("chars") or []
            if next_chars:
                next_start = float(next_chars[0]["start"])

        span = select_phoneme_dip_span(
            str(item.get("word") or ""),
            item.get("chars") or [],
            style=style,
            prev_word_end=prev_end,
            next_word_start=next_start,
            min_confidence=min_confidence,
        )
        if span is None:
            return None
        starts.append(span[0])
        ends.append(span[1])

    return (round(min(starts), 3), round(max(ends), 3)) if starts else None


def _find_matching_word_span(
    words_data: list[dict[str, Any]],
    norm_words: list[str],
    m_start: float,
    m_end: float,
    target_tokens: list[str],
) -> tuple[int, int] | None:
    """Locate the contiguous Whisper word indices matching target_tokens near [m_start, m_end]."""
    plen = len(target_tokens)
    if not words_data or plen == 0:
        return None
    mid, lo_t, hi_t = 0.5 * (m_start + m_end), m_start - 0.35, m_end + 0.35
    best_span, best_dist = None, float("inf")
    for i in range(0, len(norm_words) - plen + 1):
        w_s = float(words_data[i].get("start", 0.0))
        w_e = float(words_data[i + plen - 1].get("end", w_s))
        if w_e < lo_t or w_s > hi_t:
            continue
        if norm_words[i : i + plen] == target_tokens:
            dist = abs(0.5 * (w_s + w_e) - mid)
            if dist < best_dist:
                best_dist, best_span = dist, (i, i + plen)
    return best_span


def build_alignment_tasks(
    words_data: list[dict[str, Any]],
    mute_regions: list[tuple[float, float, str]],
    total_duration: float = 0.0,
    context_words: int = 3,
    pad_sec: float = 0.85,
) -> list[dict[str, Any]]:
    """Build per-region CTC alignment tasks with context words or wildcard fallback."""
    norm_words = [normalize_for_mms(str(w.get("word") or "")) for w in (words_data or [])]
    max_dur = float(total_duration) if total_duration and float(total_duration) > 0 else 0.0
    tasks: list[dict[str, Any]] = []

    for idx, (m_start, m_end, m_label) in enumerate(mute_regions):
        orig_s = max(0.0, float(m_start))
        orig_e = max(orig_s, float(m_end))
        raw_label = str(m_label or "").strip()
        if " + " in raw_label:
            continue
        is_sub = raw_label.lower().endswith(" (sub)")
        phrase = raw_label[:-6].strip() if is_sub else raw_label
        target_tokens = [t for t in (normalize_for_mms(p) for p in phrase.split()) if t]
        if not target_tokens:
            continue

        matched = None if is_sub else _find_matching_word_span(words_data or [], norm_words, orig_s, orig_e, target_tokens)
        transcript_words: list[str] = []
        target_indices: list[int] = []
        if matched is not None:
            t_lo, t_hi = matched
            ctx_lo = max(0, t_lo - context_words)
            ctx_hi = min(len(words_data), t_hi + context_words)
            for k in range(ctx_lo, ctx_hi):
                tok = norm_words[k]
                if not tok:
                    continue
                if t_lo <= k < t_hi:
                    target_indices.append(len(transcript_words))
                transcript_words.append(tok)
            if target_indices:
                first_s = float(words_data[ctx_lo].get("start", orig_s))
                last_e = float(words_data[ctx_hi - 1].get("end", orig_e))
                clip_s, clip_e = max(0.0, min(orig_s, first_s) - pad_sec), max(orig_e, last_e) + pad_sec
            else:
                transcript_words, target_indices = list(target_tokens), list(range(len(target_tokens)))
                clip_s, clip_e = max(0.0, orig_s - 0.50), orig_e + 0.50
        else:
            transcript_words, target_indices = list(target_tokens), list(range(len(target_tokens)))
            clip_s, clip_e = max(0.0, orig_s - 0.50), orig_e + 0.50

        if max_dur > 0:
            clip_e = min(max_dur, clip_e)
        if clip_e <= clip_s + 0.05:
            continue
        tasks.append({
            "region_index": idx,
            "clip_start": round(clip_s, 3),
            "clip_end": round(clip_e, 3),
            "transcript_words": transcript_words,
            "target_indices": target_indices,
            "use_wildcards": True,
            "orig_start": round(orig_s, 3),
            "orig_end": round(orig_e, 3),
            "label": raw_label,
        })
    return tasks


def merge_refined_regions(
    original_regions: list[tuple[float, float, str]],
    refined_by_index: dict[int, tuple[float, float]],
) -> tuple[list[tuple[float, float, str]], dict[str, Any]]:
    """Validate and apply CTC-refined spans, keeping originals on invalid entries."""
    updated: list[tuple[float, float, str]] = []
    aligned, fallback, saved_ms = 0, 0, 0.0

    for idx, (orig_s, orig_e, label) in enumerate(original_regions):
        cand = refined_by_index.get(idx)
        orig_dur = float(orig_e) - float(orig_s)
        valid = False
        if cand is not None:
            ns, ne = float(cand[0]), float(cand[1])
            overlaps = ne >= (float(orig_s) - 0.75) and ns <= (float(orig_e) + 0.75)
            valid = ne > ns and 0.06 <= (ne - ns) <= max(2.5, orig_dur + 0.5) and overlaps
        if valid and cand is not None:
            ns_r, ne_r = round(max(0.0, float(cand[0])), 3), round(float(cand[1]), 3)
            updated.append((ns_r, ne_r, label))
            aligned += 1
            saved_ms += (orig_dur - (ne_r - ns_r)) * 1000.0
        else:
            updated.append((orig_s, orig_e, label))
            fallback += 1

    return updated, {
        "total": len(original_regions),
        "aligned": aligned,
        "fallback": fallback,
        "avg_saved_ms": round(saved_ms / aligned, 1) if aligned else 0.0,
    }


def find_mms_fa_model() -> dict[str, Any]:
    """Locate a locally cached MMS-300M Forced Aligner safetensors checkpoint."""
    dirs = vocal_separator.get_htdemucs_cache_search_dirs() + engine_shared.get_whisper_cache_search_dirs()
    seen: set[str] = set()
    for d in dirs:
        if not d:
            continue
        key = os.path.normcase(os.path.abspath(d))
        if key in seen:
            continue
        seen.add(key)
        hits = sorted(glob.glob(os.path.join(d, MMS_REPO_FOLDER, "snapshots", "*", "model.safetensors")))
        if hits:
            return {"available": True, "model_path": hits[0], "format": "safetensors"}
    return {"available": False, "model_path": None, "format": None}


def get_status(force_refresh: bool = False) -> dict[str, Any]:
    """Return readiness status for MMS-300M CTC forced alignment."""
    st = vocal_separator.get_status(force_refresh=force_refresh)
    rt_ok = bool(st.get("available") and st.get("python_path"))
    model_info = find_mms_fa_model()
    return {
        "available": bool(rt_ok and model_info["available"]),
        "runtime_ready": rt_ok,
        "model_installed": bool(model_info["available"]),
        "has_cuda": bool(st.get("has_cuda")),
        "gpu_name": st.get("gpu_name") or "",
        "model_path": model_info.get("model_path") or "",
        "engine": "mms_fa_300m",
        "model_id": "mms_fa_aligner",
    }


def _get_worker_script_path() -> str:
    """Locate phoneme_aligner_worker.py in dev mode or PyInstaller frozen bundle."""
    candidates: list[str] = []
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidates.extend([
            os.path.join(meipass, "workers", "phoneme_aligner_worker.py"),
            os.path.join(meipass, "phoneme_aligner_worker.py"),
        ])
    if getattr(sys, "frozen", False):
        exe_dir = os.path.dirname(sys.executable)
        candidates.extend([
            os.path.join(exe_dir, "_internal", "workers", "phoneme_aligner_worker.py"),
            os.path.join(exe_dir, "workers", "phoneme_aligner_worker.py"),
            os.path.join(exe_dir, "phoneme_aligner_worker.py"),
        ])
    candidates.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "phoneme_aligner_worker.py"))
    for p in candidates:
        if os.path.isfile(p):
            return p
    return candidates[-1]


def _merge_extraction_windows(tasks: list[dict[str, Any]]) -> list[tuple[float, float]]:
    """Merge overlapping clip windows into disjoint intervals for one-pass extraction."""
    raw = sorted(((t["clip_start"], t["clip_end"]) for t in tasks), key=lambda r: (r[0], r[1]))
    if not raw:
        return []
    merged: list[list[float]] = [[raw[0][0], raw[0][1]]]
    for s, e in raw[1:]:
        if s <= merged[-1][1] + 0.10:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return [(s, e) for s, e in merged]


def _map_tasks_to_wav(tasks: list[dict[str, Any]], clip_map: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Attach exact concatenated WAV offsets to each alignment task."""
    mapped: list[dict[str, Any]] = []
    for task in tasks:
        cs, ce = task["clip_start"], task["clip_end"]
        for entry in clip_map:
            es, ee = float(entry["orig_start"]), float(entry["orig_end"])
            if cs >= (es - 0.02) and ce <= (ee + 0.02):
                concat_s = float(entry["concat_start"])
                wav_s = concat_s + max(0.0, cs - es)
                wav_e = concat_s + min(ee - es, ce - es)
                if wav_e > wav_s + 0.05:
                    mapped.append({**task, "wav_start": round(wav_s, 4), "wav_end": round(wav_e, 4)})
                break
    return mapped


def _run_align_worker(python_path: str, worker_script: str, cfg_path: str) -> int:
    """Spawn the isolated MMS-300M worker with cooperative cancel support."""
    proc = subprocess.Popen(
        [python_path, "-P", worker_script, cfg_path],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
        env=vocal_separator._clean_subprocess_env(),
        creationflags=engine_shared.SUBPROCESS_FLAGS,
    )
    engine_shared.register_active_process(proc)
    try:
        if proc.stdout is not None:
            for line in proc.stdout:
                print(line, end="", flush=True)
        return proc.wait()
    finally:
        engine_shared.clear_active_process(proc)


def refine_mute_regions_with_ctc(
    media_path: str,
    words_data: list[dict[str, Any]],
    mute_regions: list[tuple[float, float, str]],
    *,
    stream_index: int = 0,
    total_duration: float = 0.0,
    style: str = "phoneme_core",
    audio_start_time: float | None = None,
    isolate_center: bool = False,
    progress_range: tuple[int, int] | None = None,
) -> tuple[list[tuple[float, float, str]], dict[str, Any]]:
    """Refine mute regions to 20 ms CTC phoneme boundaries via isolated worker."""
    total = len(mute_regions or [])
    if not mute_regions or not media_path or not os.path.isfile(media_path):
        return mute_regions, {"skipped": "no_input", "aligned": 0, "total": total}

    status = get_status()
    if not status["runtime_ready"]:
        print("INFO: Surgical Phoneme Dip skipped — PyTorch AI runtime not installed.", flush=True)
        return mute_regions, {"skipped": "no_runtime", "aligned": 0, "total": total}
    if not status["model_installed"]:
        print(
            "INFO: Surgical Phoneme Dip skipped — download MMS-300M Forced Aligner "
            "in Settings → AI & Runtimes to enable 20 ms alignment.",
            flush=True,
        )
        return mute_regions, {"skipped": "no_model", "aligned": 0, "total": total}

    tasks = build_alignment_tasks(words_data, mute_regions, total_duration=total_duration)
    if not tasks:
        return mute_regions, {"skipped": "no_tasks", "aligned": 0, "total": total}

    vs_status = vocal_separator.get_status()
    worker_script = _get_worker_script_path()
    if not os.path.isfile(worker_script):
        return mute_regions, {"skipped": "no_worker", "aligned": 0, "total": total}

    work_dir = tempfile.mkdtemp(prefix="mm_ctc_align_")
    try:
        clips_wav = os.path.join(work_dir, "align_clips.wav")
        ok, clip_map = audio_clip_extractor.extract_express_clips_wav(
            media_path,
            clips_wav,
            _merge_extraction_windows(tasks),
            stream_index=stream_index,
            stereo_for_demucs=False,
            isolate_center=isolate_center,
            dialogue_boost=False,
            audio_start_time=audio_start_time,
            gap_sec=0.25,
        )
        if engine_shared.is_cancelled() or not ok or not clip_map:
            return mute_regions, {"skipped": "extract_failed", "aligned": 0, "total": total}

        mapped_tasks = _map_tasks_to_wav(tasks, clip_map)
        if not mapped_tasks:
            return mute_regions, {"skipped": "map_failed", "aligned": 0, "total": total}

        cfg_path = os.path.join(work_dir, "align_job.json")
        out_json = os.path.join(work_dir, "align_out.json")
        job_cfg = {
            "wav_path": clips_wav,
            "model_path": status["model_path"],
            "device": "auto",
            "tasks": mapped_tasks,
            "output_json": out_json,
            "progress_range": list(progress_range) if progress_range else None,
        }
        with open(cfg_path, "w", encoding="utf-8") as f:
            json.dump(job_cfg, f)

        rc = _run_align_worker(vs_status["python_path"], worker_script, cfg_path)
        if engine_shared.is_cancelled() or rc != 0 or not os.path.isfile(out_json):
            print("WARNING: Surgical Phoneme Dip worker failed; keeping standard mute timing.", flush=True)
            return mute_regions, {"skipped": "worker_failed", "aligned": 0, "total": total}

        with open(out_json, "r", encoding="utf-8") as f:
            raw_out = json.load(f)

        dip_style = normalize_dip_style(style)
        refined_by_idx: dict[int, tuple[float, float]] = {}
        for res_item in raw_out.get("results", []):
            span = select_phrase_dip_span(
                list(res_item.get("words") or []),
                list(res_item.get("target_indices") or []),
                style=dip_style,
            )
            if span is not None:
                refined_by_idx[int(res_item["region_index"])] = span

        updated, stats = merge_refined_regions(mute_regions, refined_by_idx)
        print(
            f"INFO: Surgical Phoneme Dip (MMS-300M CTC, {dip_style}) refined "
            f"{stats['aligned']}/{stats['total']} mute(s), avg saved {stats['avg_saved_ms']} ms/mute.",
            flush=True,
        )
        return updated, stats
    except Exception as exc:
        print(f"WARNING: Surgical Phoneme Dip error ({exc}); keeping standard mute timing.", flush=True)
        return mute_regions, {"skipped": "error", "aligned": 0, "total": total}
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
