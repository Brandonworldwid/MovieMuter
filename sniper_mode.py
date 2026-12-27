"""Two-Stage 'Turbo + large-v3 Sniper' Pipeline for MovieMuter Pro.

Stage 1 runs a fast full-movie Whisper large-v3-turbo pass (~90s on RTX) and records
per-word probabilities. This module selects high-value windows around:
  - Source A: exact & loose fuzzy candidate target hits from Stage 1
  - Source B: low-confidence word clusters (prob < 0.55) where turbo may have drifted
  - Source C: subtitle cross-check profanity cues that turbo missed

It then slices ONLY those windows straight out of the already-extracted PCM WAV using
Python's wave module (zero FFmpeg calls, sample-exact), lets Stage 2 run large-v3 on
the compact clip WAV, and splices the refined large-v3 words cleanly back into the
timeline.
"""

import os
import wave

import express_mode
import step3_mute

SNIPER_MODEL_TAG = "sniper:large-v3-turbo+large-v3"


def _merge_ranges(ranges, merge_gap_sec=2.0):
    if not ranges:
        return []
    ordered = sorted(ranges, key=lambda r: (r[0], r[1]))
    merged = [list(ordered[0])]
    for ws, we in ordered[1:]:
        if ws <= merged[-1][1] + float(merge_gap_sec):
            merged[-1][1] = max(merged[-1][1], we)
        else:
            merged.append([ws, we])
    return [(round(ws, 3), round(we, 3)) for ws, we in merged]


def _clamp_window(ws, we, total_duration=0.0):
    lo = max(0.0, float(ws))
    hi = float(we)
    if total_duration and total_duration > 1.0:
        hi = min(float(total_duration) - 0.05, hi)
    if hi <= lo + 0.05:
        return None
    return (lo, hi)


def collect_sniper_windows(
    turbo_words,
    candidate_words,
    allowlist_phrases=None,
    subtitle_segs=None,
    pad_sec=3.0,
    merge_gap_sec=2.0,
    low_prob_threshold=0.55,
    low_prob_min_run=2,
    total_duration=0.0,
    max_coverage_ratio=0.45,
):
    """Collect and merge candidate windows for Stage 2 large-v3 refinement."""
    turbo_words = turbo_words or []
    candidate_words = candidate_words or []
    pad = max(0.0, float(pad_sec))

    # Source A: exact + loose fuzzy target hits from Stage 1
    source_a_hits = []
    priority_windows = []
    if turbo_words and candidate_words:
        source_a_hits = step3_mute.hunt_target_words(
            turbo_words,
            candidate_words,
            0.0,
            0.0,
            fuzzy_matching=True,
            fuzzy_threshold=0.76,
            allowlist_phrases=allowlist_phrases,
            emit_logs=False,
        )
        for hs, he, _ in source_a_hits:
            win = _clamp_window(hs - pad, he + pad, total_duration)
            if win:
                priority_windows.append(win)

    # Source B: low-confidence word clusters (prob < low_prob_threshold)
    raw_clusters = []
    cur = []
    for w in turbo_words:
        cleaned = step3_mute.clean_word(w.get("word", ""))
        prob_raw = w.get("prob")
        if not cleaned or prob_raw is None:
            continue
        try:
            prob = float(prob_raw)
            ws = float(w["start"])
            we = float(w["end"])
        except (KeyError, TypeError, ValueError):
            continue
        if prob >= float(low_prob_threshold):
            continue
        if cur and (ws - cur[-1]["end"]) <= 1.2:
            cur.append({"start": ws, "end": we, "prob": prob, "len": len(cleaned)})
        else:
            if cur:
                raw_clusters.append(cur)
            cur = [{"start": ws, "end": we, "prob": prob, "len": len(cleaned)}]
    if cur:
        raw_clusters.append(cur)

    low_conf_entries = []  # (avg_prob, (ws, we))
    for cl in raw_clusters:
        is_run = len(cl) >= int(low_prob_min_run)
        is_very_low_single = len(cl) == 1 and cl[0]["prob"] < 0.30 and cl[0]["len"] >= 3
        if not (is_run or is_very_low_single):
            continue
        avg_prob = sum(item["prob"] for item in cl) / float(len(cl))
        win = _clamp_window(cl[0]["start"] - pad, cl[-1]["end"] + pad, total_duration)
        if win:
            low_conf_entries.append((avg_prob, win))

    # Source C: subtitle cross-check profanity cues missed by Stage 1
    sub_gap_windows = []
    if subtitle_segs and candidate_words:
        sub_scan = express_mode.find_flagged_subtitle_windows(
            subtitle_segs,
            candidate_words,
            allowlist_phrases=allowlist_phrases,
            pad_sec=0.0,
            merge_gap_sec=0.0,
            total_duration=total_duration,
            max_coverage_ratio=1.0,
        )
        for cue in sub_scan.get("flagged_cues") or []:
            cs = float(cue["start"])
            ce = float(cue["end"])
            covered = any(
                not (he < cs - 3.5 or hs > ce + 3.5)
                for hs, he, _ in source_a_hits
            )
            if not covered:
                win = _clamp_window(cs - pad, ce + pad, total_duration)
                if win:
                    sub_gap_windows.append(win)
                    priority_windows.append(win)

    all_raw = list(priority_windows) + [win for _, win in low_conf_entries]
    merged = _merge_ranges(all_raw, merge_gap_sec=merge_gap_sec)
    total_clip_sec = sum(we - ws for ws, we in merged)
    capped = False

    if total_duration and total_duration > 0 and (total_clip_sec / float(total_duration)) > float(max_coverage_ratio):
        capped = True
        budget = float(total_duration) * float(max_coverage_ratio)
        kept = list(priority_windows)
        merged = _merge_ranges(kept, merge_gap_sec=merge_gap_sec)
        total_clip_sec = sum(we - ws for ws, we in merged)

        if total_clip_sec < budget:
            for _, win in sorted(low_conf_entries, key=lambda item: item[0]):
                trial_merged = _merge_ranges(kept + [win], merge_gap_sec=merge_gap_sec)
                trial_sec = sum(we - ws for ws, we in trial_merged)
                if trial_sec <= budget:
                    kept.append(win)
                    merged = trial_merged
                    total_clip_sec = trial_sec

    return {
        "windows": merged,
        "total_clip_sec": round(total_clip_sec, 1),
        "stats": {
            "candidate_hits": len(source_a_hits),
            "low_conf_clusters": len(low_conf_entries),
            "subtitle_gaps": len(sub_gap_windows),
            "merged_windows": len(merged),
            "capped": capped,
        },
    }


def slice_wav_windows(input_wav, output_wav, windows, gap_sec=0.50):
    """Slice exact PCM frame ranges out of input_wav into output_wav with silence gaps.

    Zero FFmpeg overhead; returns (ok: bool, clip_map: list[dict]).
    """
    if not input_wav or not os.path.isfile(input_wav) or not windows:
        return False, []

    gap_sec = max(0.0, float(gap_sec))
    clip_map = []
    try:
        out_dir = os.path.dirname(os.path.abspath(output_wav))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)

        with wave.open(input_wav, "rb") as in_wf:
            n_ch = in_wf.getnchannels()
            sw = in_wf.getsampwidth()
            sr = in_wf.getframerate()
            total_in_frames = in_wf.getnframes()
            if sr <= 0 or total_in_frames <= 0 or n_ch <= 0 or sw <= 0:
                return False, []

            gap_frames = int(round(gap_sec * sr))
            silence_bytes = b"\x00" * (gap_frames * n_ch * sw)
            written_frames = 0

            with wave.open(output_wav, "wb") as out_wf:
                out_wf.setnchannels(n_ch)
                out_wf.setsampwidth(sw)
                out_wf.setframerate(sr)

                valid_windows = []
                for ws, we in windows:
                    f0 = max(0, min(total_in_frames, int(round(float(ws) * sr))))
                    f1 = max(f0, min(total_in_frames, int(round(float(we) * sr))))
                    if f1 > f0:
                        valid_windows.append((f0, f1))

                if not valid_windows:
                    return False, []

                for idx, (f0, f1) in enumerate(valid_windows):
                    in_wf.setpos(f0)
                    raw = in_wf.readframes(f1 - f0)
                    actual_frames = len(raw) // (n_ch * sw)
                    if actual_frames <= 0:
                        continue
                    concat_start = written_frames / float(sr)
                    out_wf.writeframesraw(raw)
                    written_frames += actual_frames
                    concat_end = written_frames / float(sr)
                    clip_map.append({
                        "concat_start": round(concat_start, 4),
                        "concat_end": round(concat_end, 4),
                        "orig_start": round(f0 / float(sr), 4),
                        "orig_end": round((f0 + actual_frames) / float(sr), 4),
                    })
                    if idx + 1 < len(valid_windows) and gap_frames > 0:
                        out_wf.writeframesraw(silence_bytes)
                        written_frames += gap_frames

        ok = bool(clip_map) and os.path.isfile(output_wav) and os.path.getsize(output_wav) > 44
        return ok, clip_map if ok else []
    except Exception as exc:
        print(f"WARNING: Sniper WAV slicing failed: {exc}", flush=True)
        return False, []


def _mid_in_windows(start, end, windows, edge_margin=0.05):
    mid = 0.5 * (float(start) + float(end))
    margin = float(edge_margin)
    return any((float(ws) - margin) <= mid <= (float(we) + margin) for ws, we in windows)


def splice_sniper_words(turbo_words, sniper_words, windows, edge_margin=0.05):
    """Replace turbo words inside sniper windows with refined large-v3 words."""
    turbo_words = turbo_words or []
    sniper_words = sniper_words or []
    if not windows:
        return list(turbo_words)

    kept = []
    for w in turbo_words:
        try:
            ws = float(w["start"])
            we = float(w["end"])
        except (KeyError, TypeError, ValueError):
            continue
        if not _mid_in_windows(ws, we, windows, edge_margin=edge_margin):
            kept.append(w)

    for w in sniper_words:
        try:
            ws = float(w["start"])
            we = float(w["end"])
        except (KeyError, TypeError, ValueError):
            continue
        if _mid_in_windows(ws, we, windows, edge_margin=edge_margin):
            kept.append(w)

    kept.sort(key=lambda item: (float(item.get("start", 0.0)), float(item.get("end", 0.0))))
    return kept
