"""Surgical Phoneme Dip boundary selector and MMS-300M CTC alignment coordinator.

Pure boundary-selection helpers live here so they are safe to import without
PyTorch or torchaudio installed in the main desktop process.
"""

from __future__ import annotations

import unicodedata
from typing import Any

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
