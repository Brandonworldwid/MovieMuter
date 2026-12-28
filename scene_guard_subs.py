"""Pure subtitle-shifting, EDL export, and MKV chapter helpers for Visual Scene Guard."""

from __future__ import annotations

import os
from typing import Any

import subtitle_censor

VALID_ACTIONS = frozenset({"box_blur", "full_blur", "blackout", "cut", "edl_chapter", "dismiss"})


def normalize_scene_actions(scenes: list[dict[str, Any]], duration: float = 0.0) -> list[dict[str, Any]]:
    """Validate, clamp, drop dismissed entries, and sort scenes chronologically."""
    out: list[dict[str, Any]] = []
    for idx, raw in enumerate(scenes or [], start=1):
        action = str(raw.get("action") or "full_blur").strip().lower()
        if action not in VALID_ACTIONS or action == "dismiss":
            continue
        try:
            start = max(0.0, float(raw.get("start", 0.0)))
            end = float(raw.get("end", start))
        except (TypeError, ValueError):
            continue
        if duration > 0.0:
            end = min(float(duration), end)
        if end <= start + 0.05:
            continue
        boxes = raw.get("boxes") or []
        if action == "box_blur" and not boxes:
            action = "full_blur"
        out.append({
            "id": str(raw.get("id") or f"sg_{idx:03d}"),
            "category": str(raw.get("category") or "nudity"),
            "label": str(raw.get("label") or "FLAGGED"),
            "start": round(start, 3),
            "end": round(end, 3),
            "boxes": boxes,
            "action": action,
            "mute_audio": bool(raw.get("mute_audio", action == "blackout")),
        })
    out.sort(key=lambda s: (s["start"], s["end"]))
    return out


def merge_ranges(ranges: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Merge overlapping or touching (start, end) intervals."""
    valid = sorted((float(s), float(e)) for s, e in ranges if float(e) > float(s))
    if not valid:
        return []
    merged: list[list[float]] = [[valid[0][0], valid[0][1]]]
    for s, e in valid[1:]:
        if s <= merged[-1][1] + 1e-4:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return [(round(s, 3), round(e, 3)) for s, e in merged]


def _fmt_srt_ts(sec: float) -> str:
    ms_total = max(0, int(round(sec * 1000.0)))
    hrs, rem = divmod(ms_total, 3_600_000)
    mins, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hrs:02d}:{mins:02d}:{secs:02d},{ms:03d}"


def shift_srt_for_cuts(srt_path: str, out_srt_path: str, cut_ranges: list[tuple[float, float]]) -> dict[str, Any]:
    """Shift sidecar .srt cues left to stay synced after video cuts.

    Drops cues wholly inside cuts, trims cues that partially overlap a cut, and
    writes atomically via a temporary file.
    """
    cues = subtitle_censor.load_subtitle_file(srt_path) or []
    cuts = merge_ranges(cut_ranges)
    if not cuts:
        return {"ok": True, "input_cues": len(cues), "output_cues": len(cues), "dropped": 0, "path": out_srt_path}

    kept: list[tuple[float, float, str]] = []
    dropped = 0
    for cue in cues:
        s = max(0.0, float(cue.get("start", 0.0)))
        e = max(s, float(cue.get("end", s)))
        txt = str(cue.get("text") or "").strip()
        if not txt or e <= s:
            dropped += 1
            continue
        # Keep non-cut sub-spans of this cue mapped onto the shortened timeline
        pieces: list[tuple[float, float]] = []
        cursor = s
        removed_before = 0.0
        for cs, ce in cuts:
            if ce <= cursor:
                removed_before += (ce - cs)
                continue
            if cs >= e:
                break
            if cs > cursor:
                pieces.append((cursor - removed_before, cs - removed_before))
            removed_before += (min(ce, e) - max(cs, cursor))
            cursor = max(cursor, ce)
            if cursor >= e:
                break
        if cursor < e:
            # Recompute exact removed duration before cursor
            rem_cur = sum(max(0.0, min(ce, cursor) - cs) for cs, ce in cuts if cs < cursor)
            pieces.append((cursor - rem_cur, e - rem_cur))
        if not pieces:
            dropped += 1
            continue
        ns, ne = pieces[0][0], pieces[-1][1]
        if ne <= ns + 0.05:
            dropped += 1
            continue
        kept.append((ns, ne, txt))

    tmp = f"{out_srt_path}.tmp"
    os.makedirs(os.path.dirname(os.path.abspath(out_srt_path)) or ".", exist_ok=True)
    with open(tmp, "w", encoding="utf-8") as f:
        for i, (ns, ne, txt) in enumerate(kept, start=1):
            f.write(f"{i}\n{_fmt_srt_ts(ns)} --> {_fmt_srt_ts(ne)}\n{txt}\n\n")
    os.replace(tmp, out_srt_path)
    return {"ok": True, "input_cues": len(cues), "output_cues": len(kept), "dropped": dropped, "path": out_srt_path}


def export_scene_guard_edl(scenes: list[dict[str, Any]], out_edl_path: str) -> str:
    """Write a Kodi/MPV/Plex-compatible .edl file (action 3 = commercial/scene skip)."""
    os.makedirs(os.path.dirname(os.path.abspath(out_edl_path)) or ".", exist_ok=True)
    tmp = f"{out_edl_path}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for sc in scenes:
            code = 0 if sc.get("action") == "cut" else 3
            f.write(f"{float(sc['start']):.3f}\t{float(sc['end']):.3f}\t{code}\n")
    os.replace(tmp, out_edl_path)
    return out_edl_path


def build_ffmetadata_chapters(scenes: list[dict[str, Any]], duration: float) -> str:
    """Build FFmpeg ;FFMETADATA1 chapter blocks marking clean and flagged segments."""
    total_ms = max(1000, int(round(max(duration, 1.0) * 1000.0)))
    spans = merge_ranges([(sc["start"], sc["end"]) for sc in scenes])
    chapters: list[tuple[int, int, str]] = []
    cursor_ms = 0
    part = 1
    for s, e in spans:
        sm = max(cursor_ms, int(round(s * 1000.0)))
        em = min(total_ms, int(round(e * 1000.0)))
        if sm > cursor_ms + 250:
            chapters.append((cursor_ms, sm, f"Scene {part}"))
            part += 1
        if em > sm + 100:
            chapters.append((sm, em, "[Scene Guard Skip]"))
            cursor_ms = em
    if cursor_ms < total_ms - 100:
        chapters.append((cursor_ms, total_ms, f"Scene {part}"))

    lines = [";FFMETADATA1"]
    for st_ms, en_ms, title in chapters:
        lines.extend([
            "[CHAPTER]",
            "TIMEBASE=1/1000",
            f"START={st_ms}",
            f"END={en_ms}",
            f"title={title}",
        ])
    return "\n".join(lines) + "\n"
