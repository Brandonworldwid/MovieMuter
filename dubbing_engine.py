"""Local AI Voice-Clone Dubbing core helpers, runtime manager, and media pipeline.

Layer 1 keeps subtitle cleaning, cue merging, reference-clip selection, tempo
clamping, loudness matching, and output-path logic pure and unit-testable.
"""

from __future__ import annotations

import math
import os
import re
from typing import Any

import engine_shared
import nllb_translator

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
