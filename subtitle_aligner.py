"""
Subtitle Aligner for MovieMuter Pro (v4.0).

Supports:
  1. Automatic RANSAC alignment of an out-of-sync .srt/.vtt/.ass subtitle file
     against a movie's Whisper word-timestamp transcript (handles both constant
     time offsets AND 23.976 <-> 25.0 fps PAL/NTSC speed drift).
  2. Manual offset shift (seconds) and standard FPS conversion presets.
  3. Clean headless helpers for previewing and saving aligned subtitles.
"""

import json
import os
import random
import re
from collections import defaultdict

import engine_shared
import subtitle_censor


FPS_PRESETS = [
    ("No FPS Stretch (1.0000×)", 1.0),
    ("23.976 → 25.000 fps (PAL speedup, 0.9590×)", 23.976 / 25.0),
    ("25.000 → 23.976 fps (NTSC slowdown, 1.0427×)", 25.0 / 23.976),
    ("23.976 → 24.000 fps (True 24p, 0.9990×)", 23.976 / 24.0),
    ("24.000 → 23.976 fps (Film, 1.0010×)", 24.0 / 23.976),
]


def _clean_tokens(text):
    plain = re.sub(r"<[^>]+>|\{[^}]+\}", " ", text or "")
    return [t for t in re.findall(r"[a-z0-9]+", plain.lower()) if len(t) >= 4]


def find_cached_transcript_for_movie(movie_path):
    """Return path to an existing Whisper timestamp JSON for movie_path, or None."""
    if not movie_path or not os.path.isfile(movie_path):
        return None
    movie_id = engine_shared.get_movie_id(movie_path)
    if not movie_id:
        return None
    tdir = engine_shared.get_timestamps_dir()
    base = os.path.join(tdir, f"{movie_id}.json")
    if os.path.isfile(base):
        return base
    if os.path.isdir(tdir):
        for fn in sorted(os.listdir(tdir)):
            if fn.startswith(movie_id + "_track") and fn.endswith(".json"):
                return os.path.join(tdir, fn)
    return None


def estimate_alignment_from_transcript(srt_segments, whisper_words, allow_scale=True):
    """Estimate (scale, offset_sec, inliers, total_anchors) mapping t_audio = scale * t_sub + offset.

    Uses distinctive word/bigram anchor pairs + deterministic RANSAC with least-squares refinement.
    """
    if not srt_segments or not whisper_words:
        return 1.0, 0.0, 0, 0

    sub_index = defaultdict(list)
    for seg in srt_segments:
        toks = _clean_tokens(seg.get("text", ""))
        if not toks:
            continue
        t_mid = 0.5 * (float(seg["start"]) + float(seg["end"]))
        for k in range(len(toks)):
            if len(toks[k]) >= 6:
                sub_index[toks[k]].append(t_mid)
            if k + 1 < len(toks):
                sub_index[(toks[k], toks[k + 1])].append(t_mid)

    wh_tokens = []
    for w in whisper_words:
        toks = _clean_tokens(w.get("word", ""))
        if toks:
            t_mid = 0.5 * (float(w.get("start", 0.0)) + float(w.get("end", 0.0)))
            wh_tokens.append((toks[0], t_mid))

    wh_index = defaultdict(list)
    for k in range(len(wh_tokens)):
        w0, t0 = wh_tokens[k]
        if len(w0) >= 6:
            wh_index[w0].append(t0)
        if k + 1 < len(wh_tokens):
            w1, t1 = wh_tokens[k + 1]
            if abs(t1 - t0) <= 2.5:
                wh_index[(w0, w1)].append(0.5 * (t0 + t1))

    anchors = []
    for key, s_times in sub_index.items():
        if len(s_times) > 4:
            continue
        w_times = wh_index.get(key)
        if not w_times or len(w_times) > 4:
            continue
        for ts in s_times:
            for tw in w_times:
                anchors.append((ts, tw))

    if not anchors:
        return 1.0, 0.0, 0, 0

    tol = 0.75
    best_inliers = []
    best_scale = 1.0
    best_offset = 0.0

    rng = random.Random(42)
    sample_anchors = anchors if len(anchors) <= 250 else rng.sample(anchors, 250)
    for ts, tw in sample_anchors:
        off = tw - ts
        inl = [a for a in anchors if abs((a[0] + off) - a[1]) <= tol]
        if len(inl) > len(best_inliers):
            best_inliers = inl
            best_scale = 1.0
            best_offset = off

    if allow_scale and len(anchors) >= 6:
        n_a = len(anchors)
        for _ in range(min(400, n_a * 3)):
            a1 = anchors[rng.randrange(n_a)]
            a2 = anchors[rng.randrange(n_a)]
            dt = a2[0] - a1[0]
            if abs(dt) < 30.0:
                continue
            sc = (a2[1] - a1[1]) / dt
            if not (0.93 <= sc <= 1.07):
                continue
            off = a1[1] - sc * a1[0]
            inl = [a for a in anchors if abs((sc * a[0] + off) - a[1]) <= tol]
            if len(inl) > len(best_inliers) + 2:
                best_inliers = inl
                best_scale = sc
                best_offset = off

    if len(best_inliers) >= 2:
        if abs(best_scale - 1.0) < 0.0004 or not allow_scale:
            best_scale = 1.0
            best_offset = sum(tw - ts for ts, tw in best_inliers) / len(best_inliers)
        else:
            mx = sum(a[0] for a in best_inliers) / len(best_inliers)
            my = sum(a[1] for a in best_inliers) / len(best_inliers)
            num = sum((a[0] - mx) * (a[1] - my) for a in best_inliers)
            den = sum((a[0] - mx) ** 2 for a in best_inliers)
            if den > 1e-6:
                sc_ref = num / den
                if 0.93 <= sc_ref <= 1.07:
                    best_scale = sc_ref
                    best_offset = my - best_scale * mx

    return round(float(best_scale), 6), round(float(best_offset), 3), len(best_inliers), len(anchors)


def apply_alignment(segments, offset_sec=0.0, scale=1.0):
    """Return a new list of subtitle segments with timestamps transformed by t' = scale*t + offset."""
    out = []
    sc = float(scale) if scale else 1.0
    off = float(offset_sec or 0.0)
    for seg in segments:
        s = max(0.0, float(seg["start"]) * sc + off)
        e = max(s + 0.1, float(seg["end"]) * sc + off)
        new_seg = dict(seg)
        new_seg["start"] = round(s, 3)
        new_seg["end"] = round(e, 3)
        out.append(new_seg)
    return out


def _fmt_ts(sec):
    s = max(0.0, float(sec))
    m, s = divmod(s, 60.0)
    h, m = divmod(m, 60.0)
    return f"{int(h):02d}:{int(m):02d}:{s:06.3f}"


def load_subtitle_cues(sub_path):
    """Load cues from .srt/.vtt/.ass/.ssa using auto encoding detection."""
    if not sub_path or not os.path.isfile(sub_path):
        raise FileNotFoundError(f"Subtitle file not found: {sub_path}")
    return subtitle_censor.load_subtitle_file(sub_path)


def auto_align_file(sub_path, movie_path, allow_scale=True):
    """Auto-align `sub_path` against the cached Whisper transcript of `movie_path`."""
    segments = load_subtitle_cues(sub_path)
    if not segments:
        raise ValueError("No subtitle cues were parsed from that file.")
    t_json = find_cached_transcript_for_movie(movie_path)
    if not t_json:
        raise FileNotFoundError(
            "No cached Whisper transcript found for that movie yet. Analyze the movie first or adjust offset/FPS manually."
        )
    with open(t_json, "r", encoding="utf-8") as f:
        raw = json.load(f)
    words = raw.get("words", []) if isinstance(raw, dict) else raw
    scale, offset, inliers, total = estimate_alignment_from_transcript(segments, words, allow_scale=allow_scale)
    return {
        "scale": scale,
        "offset_sec": offset,
        "inliers": inliers,
        "total_anchors": total,
        "transcript_path": t_json,
        "cue_count": len(segments),
    }


def save_aligned_subtitle(sub_path, out_path, offset_sec=0.0, scale=1.0):
    """Apply alignment to `sub_path` and write to `out_path` (.srt/.vtt/.ass)."""
    segments = load_subtitle_cues(sub_path)
    aligned = apply_alignment(segments, offset_sec=offset_sec, scale=scale)
    ext = os.path.splitext(out_path)[1].lower()
    fmt = "vtt" if ext == ".vtt" else ("ass" if ext in (".ass", ".ssa") else "srt")
    subtitle_censor.write_subtitle_file(aligned, out_path, fmt=fmt)
    return {"output_path": out_path, "cue_count": len(aligned), "format": fmt}
