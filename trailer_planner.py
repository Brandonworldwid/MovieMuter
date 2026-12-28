"""Pure-Python 3-act trailer planner, dialogue hook scorer, and SFX synthesizer."""

from __future__ import annotations

import math
import os
import random
import re
import wave
from array import array
from typing import Any

TARGET_LENGTHS: tuple[int, ...] = (30, 60, 90, 120)

PACING_STYLES: dict[str, dict[str, Any]] = {
    "epic_action": {
        "label": "Epic Action",
        "description": "Balanced hook, escalating tension, rapid-fire climax montage.",
        "act_ratios": (0.26, 0.36, 0.38),
        "clip_ranges": {1: (3.2, 5.0), 2: (2.2, 3.8), 3: (1.0, 2.2)},
        "dialogue_ratio": {1: 0.55, 2: 0.45, 3: 0.15},
    },
    "dramatic_story": {
        "label": "Dramatic Story",
        "description": "Longer dialogue beats, emotional build, atmospheric cuts.",
        "act_ratios": (0.30, 0.42, 0.28),
        "clip_ranges": {1: (3.8, 5.8), 2: (2.8, 4.6), 3: (1.6, 3.0)},
        "dialogue_ratio": {1: 0.72, 2: 0.65, 3: 0.30},
    },
    "fast_teaser": {
        "label": "Fast Teaser",
        "description": "Punchy quick cuts and high-energy bursts built for hype.",
        "act_ratios": (0.22, 0.32, 0.46),
        "clip_ranges": {1: (2.4, 3.6), 2: (1.5, 2.6), 3: (0.8, 1.6)},
        "dialogue_ratio": {1: 0.45, 2: 0.30, 3: 0.10},
    },
}

_ACT_LABELS = {1: "Act 1 · Hook", 2: "Act 2 · Tension", 3: "Act 3 · Climax"}
_CAPTION_RE = re.compile(r"^\s*[\[(].*[\])]\s*$|[♪♫#]|https?://|www\.", re.IGNORECASE)
_CREDIT_RE = re.compile(
    r"\b(directed|produced|written|subtitles?|sync(?:ed)?|translated|encoded|music) by\b|\bstarring\b",
    re.IGNORECASE,
)
_WORD_RE = re.compile(r"[a-z']+")
_DRAMATIC_WORDS = frozenset({
    "never", "always", "run", "wait", "stop", "truth", "secret", "promise", "die", "dead",
    "kill", "save", "escape", "time", "now", "remember", "forget", "trust", "afraid", "believe",
    "everything", "nothing", "tonight", "plan", "war", "world", "only", "before", "gone", "blood",
    "danger", "please", "sorry", "love", "hate", "ready", "back", "leave", "help", "watch",
    "look", "listen", "know", "change", "over", "survive", "find",
})


def compute_usable_window(duration: float, spoiler_safe: bool) -> tuple[float, float]:
    """Return (win_start, win_end) respecting the 85% Spoiler-Safe cutoff."""
    dur = max(0.0, float(duration or 0.0))
    if dur <= 0.0:
        return (0.0, 0.0)
    win_end = dur * 0.85 if spoiler_safe else dur
    win_start = min(60.0, dur * 0.04) if dur >= 180.0 else 0.0
    if win_end <= win_start:
        return (0.0, round(dur * 0.85 if spoiler_safe else dur, 3))
    return (round(win_start, 3), round(win_end, 3))


def extract_dialogue_cues_from_words(words: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Group Whisper word timestamps into readable utterance cues."""
    cues: list[dict[str, Any]] = []
    buf: list[dict[str, Any]] = []

    def _flush() -> None:
        if not buf:
            return
        text = re.sub(r"\s+", " ", " ".join(str(w.get("word") or "").strip() for w in buf)).strip()
        if text:
            cues.append({"start": round(buf[0]["start"], 3), "end": round(buf[-1]["end"], 3), "text": text})
        buf.clear()

    for raw in words or []:
        tok = str(raw.get("word") or "").strip()
        if not tok:
            continue
        start = float(raw.get("start") or 0.0)
        end = max(start, float(raw.get("end") or start))
        if buf and (start - buf[-1]["end"] > 0.65 or end - buf[0]["start"] > 6.0):
            _flush()
        buf.append({"word": tok, "start": start, "end": end})
        if len(buf) >= 4 and tok.endswith((".", "?", "!")):
            _flush()
    _flush()
    return cues


def _normalize_curve(values: list[float], target_len: int) -> list[float]:
    if target_len <= 0:
        return []
    if not values:
        return [0.0] * target_len
    arr = [max(0.0, float(v)) for v in values]
    if len(arr) != target_len:
        if len(arr) == 1:
            arr = arr * target_len
        else:
            denom = max(1, target_len - 1)
            arr = [
                arr[int(pos)] * (1.0 - (pos - int(pos)))
                + arr[min(len(arr) - 1, int(pos) + 1)] * (pos - int(pos))
                for pos in ((i / denom) * (len(arr) - 1) for i in range(target_len))
            ]
    srt = sorted(arr)
    ref = srt[min(len(srt) - 1, int(len(srt) * 0.95))] or srt[-1]
    return [0.0] * target_len if ref <= 1e-9 else [min(1.0, v / ref) for v in arr]


def _window_mean(curve: list[float], start: float, end: float) -> float:
    if not curve:
        return 0.0
    i0 = max(0, min(len(curve) - 1, int(math.floor(start))))
    i1 = max(i0 + 1, min(len(curve), int(math.ceil(end))))
    return sum(curve[i0:i1]) / max(1, i1 - i0)


def score_dialogue_cue(cue: dict[str, Any], audio_rms: list[float], duration: float) -> float:
    """Score a dialogue line for trailer hook appeal; returns 0.0 for captions/credits."""
    text = re.sub(r"\s+", " ", re.sub(r"<[^>]+>|\{[^}]+\}", " ", str(cue.get("text") or ""))).strip()
    if not text or _CAPTION_RE.search(text) or _CREDIT_RE.search(text):
        return 0.0
    start, end = float(cue.get("start") or 0.0), float(cue.get("end") or 0.0)
    span, words = end - start, _WORD_RE.findall(text.lower())
    n_words = len(words)
    if n_words < 3 or n_words > 22 or span < 1.0 or span > 6.5:
        return 0.0

    score = 0.32 + (0.20 if 5 <= n_words <= 14 else (0.10 if n_words in (4, 15, 16, 17, 18) else 0.0))
    score += (0.20 if "?" in text else 0.0) + (0.15 if "!" in text else 0.0)
    score += 0.08 if ("..." in text or "—" in text) else 0.0
    score += min(0.20, sum(1 for w in words if w in _DRAMATIC_WORDS) * 0.08)
    if audio_rms and duration > 0.0:
        norm_a = _normalize_curve(audio_rms, max(1, int(math.ceil(duration))))
        score += 0.20 * _window_mean(norm_a, start, end)
    return round(min(1.0, max(0.05, score)), 4)


def _overlaps_any(start: float, end: float, used: list[tuple[float, float]], gap: float) -> bool:
    return any(start < u1 + gap and end > u0 - gap for u0, u1 in used)


def _pick_action_clip(
    energy: list[float], motion: list[float], audio: list[float],
    lo: float, hi: float, clip_len: float, used: list[tuple[float, float]], gap: float,
) -> dict[str, Any] | None:
    if hi - lo < clip_len:
        return None
    step = 0.5 if (hi - lo) <= 60.0 else 1.0
    best: dict[str, Any] | None = None
    t = lo
    while t + clip_len <= hi + 1e-6:
        end = min(hi, t + clip_len)
        if not _overlaps_any(t, end, used, gap):
            mv, av = _window_mean(motion, t, end), _window_mean(audio, t, end)
            sc = 0.55 * _window_mean(energy, t, end) + 0.30 * mv + 0.15 * av
            if best is None or sc > best["score"]:
                best = {
                    "start": round(t, 2), "end": round(end, 2), "score": round(sc, 4),
                    "reason": "High motion & impact" if mv >= av else "Strong audio peak", "quote": "",
                }
        t += step
    return best


def _pick_dialogue_clip(
    scored_cues: list[dict[str, Any]], lo: float, hi: float,
    min_len: float, max_len: float, used: list[tuple[float, float]], gap: float,
) -> dict[str, Any] | None:
    for cue in scored_cues:
        c0, c1 = float(cue["start"]), float(cue["end"])
        if c0 < lo or c1 > hi:
            continue
        pad_l, pad_r = max(lo, c0 - 0.25), min(hi, c1 + 0.35)
        span = pad_r - pad_l
        if span < min_len:
            extra = (min_len - span) * 0.5
            pad_l, pad_r = max(lo, pad_l - extra), min(hi, pad_r + extra)
            if pad_r - pad_l < min_len:
                pad_l = max(lo, pad_r - min_len) if pad_l > lo else pad_l
                pad_r = min(hi, pad_l + min_len) if pad_r < hi else pad_r
        elif span > max_len:
            pad_r = pad_l + max_len
        if pad_r - pad_l >= 0.8 and not _overlaps_any(pad_l, pad_r, used, gap):
            return {
                "start": round(pad_l, 2), "end": round(pad_r, 2), "score": float(cue["score"]),
                "reason": "Dialogue hook", "quote": str(cue["text"]),
            }
    return None


def _item(
    cid: str, kind: str, act: int, start: float, end: float, duration: float,
    score: float, reason: str, quote: str, title: str, subtitle: str, sfx: str,
) -> dict[str, Any]:
    return {
        "id": cid, "kind": kind, "act": act, "act_label": _ACT_LABELS[act],
        "start": round(start, 2), "end": round(end, 2), "duration": round(duration, 2),
        "score": round(score, 4), "reason": reason, "quote": quote, "thumb_file": "",
        "title_text": title, "subtitle_text": subtitle, "sfx": sfx,
    }


def plan_trailer_storyboard(
    duration: float, motion_scores: list[float], audio_scores: list[float],
    dialogue_cues: list[dict[str, Any]], *, style: str = "epic_action",
    target_duration: int = 60, spoiler_safe: bool = True, title_text: str = "",
    tagline_text: str = "COMING SOON", include_title_cards: bool = True,
    sfx_enabled: bool = True,
) -> list[dict[str, Any]]:
    """Plan an ordered, non-overlapping 3-act trailer storyboard."""
    dur = max(0.0, float(duration or 0.0))
    win_start, win_end = compute_usable_window(dur, spoiler_safe)
    usable_dur = win_end - win_start
    if dur < 1.0 or usable_dur < 1.0:
        return []

    preset = PACING_STYLES.get(style, PACING_STYLES["epic_action"])
    req_target = max(12.0, float(target_duration or 60))
    eff_target = min(req_target, max(6.0, usable_dur * 0.85)) if usable_dur < req_target else req_target
    card_reserve = (3.2 if eff_target >= 20.0 else 2.2) if include_title_cards else 0.0
    mid_card_dur = 2.0 if (include_title_cards and eff_target >= 24.0) else 0.0
    video_budget = max(4.0, eff_target - card_reserve - mid_card_dur)

    n_sec = max(1, int(math.ceil(dur)))
    norm_m, norm_a = _normalize_curve(motion_scores, n_sec), _normalize_curve(audio_scores, n_sec)
    energy = [0.60 * norm_m[i] + 0.40 * norm_a[i] for i in range(n_sec)]

    scored_cues = sorted(
        ({**c, "score": sc} for c in (dialogue_cues or []) if (sc := score_dialogue_cue(c, audio_scores, dur)) > 0.0),
        key=lambda x: (-float(x["score"]), float(x["start"])),
    )
    used: list[tuple[float, float]] = []
    base_gap = min(1.5, usable_dur * 0.03)
    act_picks: dict[int, list[dict[str, Any]]] = {1: [], 2: [], 3: []}

    for act_idx, ratio in enumerate(preset["act_ratios"], start=1):
        act_budget = max(1.2, video_budget * float(ratio))
        min_len, max_len = preset["clip_ranges"][act_idx]
        if usable_dur < 30.0:
            min_len = max(1.0, min(min_len, usable_dur * 0.14))
            max_len = max(min_len + 0.4, min(max_len, usable_dur * 0.25))
        dial_prob = float(preset["dialogue_ratio"][act_idx])
        band = (win_start, win_start + usable_dur * 0.55) if act_idx == 1 else (
            (win_start + usable_dur * 0.10, win_end) if act_idx == 2 else (win_start, win_end)
        )
        spent, idx = 0.0, 0
        while spent < act_budget - 0.6 and idx < 24:
            rem = act_budget - spent
            want_len = max_len - (max_len - min_len) * min(1.0, spent / max(0.5, act_budget)) if act_idx == 3 else 0.5 * (min_len + max_len)
            want_len = max(0.8, min(want_len, max(0.8, rem)))
            want_dial = bool(scored_cues) and ((idx == 0 and act_idx in (1, 2)) or (idx % 2 == 0 and dial_prob >= 0.45))
            pick: dict[str, Any] | None = None
            for slo, shi in (band, (win_start, win_end)):
                for gap in (base_gap, 0.25, 0.0):
                    if want_dial:
                        pick = _pick_dialogue_clip(scored_cues, slo, shi, min(min_len, want_len), max_len, used, gap)
                    if pick is None:
                        pick = _pick_action_clip(energy, norm_m, norm_a, slo, shi, want_len, used, gap)
                    if pick is not None:
                        break
                if pick is not None:
                    break
            if pick is None:
                break
            used.append((float(pick["start"]), float(pick["end"])))
            act_picks[act_idx].append(pick)
            spent += float(pick["end"]) - float(pick["start"])
            idx += 1

    act_picks[1].sort(key=lambda x: float(x["start"]))
    act_picks[2].sort(key=lambda x: float(x["start"]))
    act_picks[3].sort(key=lambda x: float(x["score"]))

    items: list[dict[str, Any]] = []
    seq = 0

    def _nid() -> str:
        nonlocal seq
        seq += 1
        return f"tr_{seq:03d}"

    for p in act_picks[1]:
        items.append(_item(_nid(), "clip", 1, p["start"], p["end"], max(0.5, p["end"] - p["start"]), p["score"], p["reason"], p["quote"], "", "", "none"))
    for j, p in enumerate(act_picks[2]):
        sfx = "riser" if (sfx_enabled and j == len(act_picks[2]) - 1 and (mid_card_dur > 0 or act_picks[3])) else "none"
        items.append(_item(_nid(), "clip", 2, p["start"], p["end"], max(0.5, p["end"] - p["start"]), p["score"], p["reason"], p["quote"], "", "", sfx))
    if mid_card_dur > 0:
        items.append(_item(_nid(), "title_card", 2, 0.0, 0.0, mid_card_dur, 1.0, "Title card", "", tagline_text or "COMING SOON", "", "boom" if sfx_enabled else "none"))
    for j, p in enumerate(act_picks[3]):
        sfx = ("boom" if j == 0 else ("whoosh" if j % 2 == 1 else "none")) if sfx_enabled else "none"
        items.append(_item(_nid(), "clip", 3, p["start"], p["end"], max(0.5, p["end"] - p["start"]), p["score"], p["reason"], p["quote"], "", "", sfx))
    if include_title_cards:
        items.append(_item(_nid(), "title_card", 3, 0.0, 0.0, card_reserve, 1.0, "Title card", "", (title_text or "FEATURE PRESENTATION").strip(), (tagline_text or "COMING SOON").strip(), "boom" if sfx_enabled else "none"))
    return items


def synthesize_sfx_wav(kind: str, out_path: str, sample_rate: int = 48000) -> str:
    """Synthesize a cinematic 16-bit mono PCM WAV ('boom', 'riser', or 'whoosh')."""
    k = (kind or "").strip().lower()
    if k not in ("boom", "riser", "whoosh"):
        raise ValueError(f"Unsupported SFX kind: {kind}")
    sr, rng, samples = max(16000, int(sample_rate)), random.Random(42), array("h")
    dur = 1.6 if k == "boom" else (2.2 if k == "riser" else 0.55)
    n, phase, lp = int(sr * dur), 0.0, 0.0
    for i in range(n):
        t, u, raw = i / sr, i / max(1, n - 1), rng.random() * 2.0 - 1.0
        if k == "boom":
            phase += 2.0 * math.pi * (34.0 + 61.0 * math.exp(-t * 5.2)) / sr
            env = min(1.0, t / 0.008) * math.exp(-t * 2.15)
            val = (0.72 * math.sin(phase) + 0.24 * math.sin(phase * 1.5) + 0.14 * math.sin(phase * 2.0) + 0.28 * raw * math.exp(-t * 26.0)) * env
        elif k == "riser":
            phase += 2.0 * math.pi * (70.0 * math.pow(6.0, u)) / sr
            lp += (0.04 + 0.25 * u) * (raw - lp)
            env = math.pow(u, 1.8) * (1.0 - max(0.0, (u - 0.94) / 0.06))
            val = (0.55 * math.sin(phase) + 0.25 * math.sin(phase * 2.0) + 0.45 * lp) * env * 0.8
        else:
            lp += (0.08 + 0.45 * u) * (raw - lp)
            env = math.exp(-((u - 0.65) ** 2) / 0.045)
            val = (0.75 * lp + 0.35 * math.sin(2.0 * math.pi * (85.0 - 40.0 * u) * t)) * env * 0.85
        samples.append(int(round(max(-0.98, min(0.98, val)) * 32767.0)))

    parent = os.path.dirname(os.path.abspath(out_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp_path = f"{out_path}.tmp.wav"
    with wave.open(tmp_path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(samples.tobytes())
    os.replace(tmp_path, out_path)
    return out_path
