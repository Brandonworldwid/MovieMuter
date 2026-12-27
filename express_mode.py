"""Subtitle-Guided '30-Second Express Mode' for MovieMuter Pro.

Scans synced sidecar or embedded text subtitles first, extracts only padded audio
windows around flagged lines, runs optional HTDemucs + Whisper strictly on those
short clips, remaps word timestamps back to exact movie time, and checks audio-to-
subtitle sync so out-of-sync tracks automatically fall back to full Whisper.
"""

import hashlib
import os
import re
import subprocess
import threading
import wave

import engine_shared
import step1_extract
import step3_mute
import subtitle_censor


def collect_all_candidate_words(cfg, custom_words=None):
    """Return sorted unique lowercase words/phrases across all presets and custom_words."""
    words = set()
    cfg = cfg if isinstance(cfg, dict) else {}
    for key in ("filter_words", "clean_words", "dreamclean_words"):
        for w in (cfg.get(key) or []):
            s = str(w or "").strip().lower()
            if s:
                words.add(s)
    for plist in (cfg.get("custom_presets") or {}).values():
        for w in (plist or []):
            s = str(w or "").strip().lower()
            if s:
                words.add(s)
    if custom_words:
        for w in custom_words:
            s = str(w or "").strip().lower()
            if s:
                words.add(s)
    return sorted(words)


def words_signature(candidate_words):
    """Return an 8-char SHA-1 hex digest of normalized candidate_words."""
    norm = sorted({str(w or "").strip().lower() for w in (candidate_words or []) if str(w or "").strip()})
    payload = "\n".join(norm).encode("utf-8", errors="ignore")
    return hashlib.sha1(payload).hexdigest()[:8]


def find_subtitle_source(video_path, lang_code="en", pre_probed_subs=None):
    """Find best sidecar text subtitle or non-forced embedded text subtitle stream.

    Returns dict:
      - sidecar:  {'kind': 'sidecar', 'path': ..., 'label': ...}
      - embedded: {'kind': 'embedded', 'stream_index': int, 'stream': dict, 'label': ...}
      - missing:  None
    """
    if not video_path or not os.path.exists(video_path):
        return None

    stem, _ = os.path.splitext(video_path)
    lang = (lang_code or "en").strip().lower()
    suffixes = []
    for suf in ("", f".{lang}" if lang and lang != "auto" else "", ".en", ".eng"):
        if suf not in suffixes:
            suffixes.append(suf)

    for ext in (".srt", ".vtt", ".ass", ".ssa"):
        for suf in suffixes:
            cand = f"{stem}{suf}{ext}"
            if os.path.isfile(cand):
                return {
                    "kind": "sidecar",
                    "path": cand,
                    "label": os.path.basename(cand),
                }

    subs = (
        pre_probed_subs
        if pre_probed_subs is not None
        else (engine_shared.probe_media(video_path).get("subtitle_streams") or [])
    )
    chosen_idx = step3_mute._pick_text_subtitle_index(subs, lang_code=lang_code)
    if chosen_idx is not None and 0 <= chosen_idx < len(subs):
        s = subs[chosen_idx]
        tags = s.get("tags") or {}
        title = (tags.get("title") or "").strip()
        s_lang = (tags.get("language") or "und").strip()
        codec = (s.get("codec_name") or "text").strip().upper()
        label = title if title else f"{engine_shared.get_language_name(s_lang)} ({codec})"
        return {
            "kind": "embedded",
            "stream_index": int(chosen_idx),
            "stream": s,
            "label": label,
        }

    return None


def has_eligible_text_subtitle(video_path, lang_code="en", pre_probed_subs=None):
    """Lightweight check for UI badges indicating Express Mode subtitle availability."""
    src = find_subtitle_source(video_path, lang_code=lang_code, pre_probed_subs=pre_probed_subs)
    if not src:
        return {"available": False, "source": "none", "label": ""}
    return {"available": True, "source": src["kind"], "label": src["label"]}


def load_subtitle_segments_for_express(
    video_path,
    work_dir,
    lang_code="en",
    pre_probed_subs=None,
    min_cues=15,
):
    """Load subtitle cues from the best sidecar or embedded text track.

    Returns (segments, error_or_None). Automatically rejects tracks with fewer
    than min_cues cues (e.g. forced signs-only tracks).
    """
    src = find_subtitle_source(video_path, lang_code=lang_code, pre_probed_subs=pre_probed_subs)
    if not src:
        return None, "No sidecar or embedded text subtitle track found."

    if src["kind"] == "sidecar":
        sub_path = src["path"]
    else:
        os.makedirs(work_dir, exist_ok=True)
        extracted = os.path.join(work_dir, "express_embedded.srt")
        cmd = [
            engine_shared.resolve_ffmpeg(), "-y", "-v", "error",
            "-i", video_path,
            "-map", f"0:s:{src['stream_index']}",
            "-vn", "-an", "-dn",
            "-c:s", "srt",
            extracted,
        ]
        try:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                creationflags=engine_shared.SUBPROCESS_FLAGS,
            )
            engine_shared.register_active_process(proc)
            try:
                _, stderr_out = proc.communicate(timeout=120)
            finally:
                engine_shared.clear_active_process(proc)

            if engine_shared.is_cancelled():
                return None, "Cancelled by user."
            if proc.returncode != 0 or not os.path.isfile(extracted) or os.path.getsize(extracted) <= 10:
                detail = (stderr_out or "").strip()[-200:]
                return None, f"Failed extracting embedded subtitle track ({detail or f'code {proc.returncode}'})."
            sub_path = extracted
        except subprocess.TimeoutExpired:
            try:
                proc.kill()
            except Exception:
                pass
            return None, "Timed out extracting embedded subtitle track."
        except Exception as exc:
            return None, f"Could not extract embedded subtitle track: {exc}"

    try:
        segs = subtitle_censor.load_subtitle_file(sub_path) or []
    except Exception as exc:
        return None, f"Could not parse subtitle file: {exc}"

    if len(segs) < int(min_cues):
        return None, (
            f"Subtitle track only has {len(segs)} cue(s) (< {int(min_cues)}); "
            f"likely a forced/signs track."
        )
    return segs, None


def find_flagged_subtitle_windows(
    segs,
    candidate_words,
    allowlist_phrases=None,
    pad_sec=3.5,
    merge_gap_sec=2.0,
    total_duration=0.0,
    max_coverage_ratio=0.65,
):
    """Scan subtitle cues for candidate_words (plus self-censored tokens like 'f***'),
    honoring allowlist_phrases, and return merged padded audio windows.
    """
    if not segs or not candidate_words:
        return {
            "windows": [],
            "flagged_cues": [],
            "total_clip_sec": 0.0,
            "fallback_reason": None,
        }

    target_mappings = engine_shared.expand_target_phrases(candidate_words, preserve_mapping=True)
    exact_by_len = {}
    target_roots = set()
    for phrase, canon in target_mappings:
        plen = len(phrase)
        exact_by_len.setdefault(plen, {})[tuple(phrase)] = canon
        target_roots.add(canon)
    sorted_lens = sorted(exact_by_len.keys(), reverse=True)
    single_exact = exact_by_len.get(1, {})

    flagged_cues = []
    raw_windows = []

    for seg in segs:
        raw_txt = seg.get("text") or ""
        toks = step3_mute._tokenize_subtitle_text(raw_txt, single_exact_keys=single_exact)
        if not toks:
            continue
        prot = step3_mute._build_protected_allowlist_indices(toks, allowlist_phrases)
        cue_hits = []
        n_t = len(toks)
        i = 0
        while i < n_t:
            if i in prot:
                i += 1
                continue
            matched = None
            for plen in sorted_lens:
                if i + plen <= n_t and not any(k in prot for k in range(i, i + plen)):
                    key = tuple(toks[i : i + plen])
                    canon = exact_by_len[plen].get(key)
                    if canon is not None:
                        matched = (" ".join(key), plen, canon)
                        break
            if matched:
                cue_hits.append(matched[0])
                i += matched[1]
            else:
                i += 1

        # Also catch self-censored subtitle tokens (e.g. "f***", "s**t")
        plain_txt = re.sub(r"<[^>]+>|\{[^}]+\}", " ", raw_txt)
        for raw_tok in plain_txt.split():
            root = step3_mute._match_self_censored_token(raw_tok)
            if root and root in target_roots and root not in cue_hits:
                cue_hits.append(root)

        if cue_hits:
            c_start = max(0.0, float(seg.get("start", 0.0)))
            c_end = max(c_start + 0.1, float(seg.get("end", c_start + 1.0)))
            flagged_cues.append({
                "start": c_start,
                "end": c_end,
                "tokens": toks,
                "hits": cue_hits,
            })
            ws = max(0.0, c_start - float(pad_sec))
            we = c_end + float(pad_sec)
            if total_duration and total_duration > 1.0:
                we = min(float(total_duration) - 0.05, we)
            if we > ws + 0.1:
                raw_windows.append((ws, we))

    if not raw_windows:
        return {
            "windows": [],
            "flagged_cues": flagged_cues,
            "total_clip_sec": 0.0,
            "fallback_reason": None,
        }

    raw_windows.sort(key=lambda r: (r[0], r[1]))
    merged = [list(raw_windows[0])]
    for ws, we in raw_windows[1:]:
        if ws <= merged[-1][1] + float(merge_gap_sec):
            merged[-1][1] = max(merged[-1][1], we)
        else:
            merged.append([ws, we])
    windows = [(round(ws, 3), round(we, 3)) for ws, we in merged]
    total_clip_sec = sum(we - ws for ws, we in windows)

    fallback_reason = None
    if total_duration and total_duration > 0 and (total_clip_sec / float(total_duration)) > float(max_coverage_ratio):
        pct = int(100 * total_clip_sec / float(total_duration))
        fallback_reason = f"Flagged clips cover {pct}% of movie; full Whisper is more reliable."

    return {
        "windows": windows,
        "flagged_cues": flagged_cues,
        "total_clip_sec": total_clip_sec,
        "fallback_reason": fallback_reason,
    }


def _normalize_clip_intervals(windows, sr):
    """Convert (ws, we) windows into sorted disjoint frame intervals.

    Returns list of tuples: (f0, f1, orig_start, orig_end).
    """
    raw = []
    for ws, we in windows:
        try:
            s = max(0.0, float(ws))
            e = float(we)
        except (TypeError, ValueError):
            continue
        if e <= s:
            continue
        f0 = max(0, int(round(s * sr)))
        f1 = int(round(e * sr))
        if f1 > f0:
            raw.append((f0, f1, s, e))
    if not raw:
        return []
    raw.sort(key=lambda item: (item[0], item[1]))
    merged = [list(raw[0])]
    for f0, f1, s, e in raw[1:]:
        if f0 <= merged[-1][1]:
            if f1 > merged[-1][1]:
                merged[-1][1] = f1
            if e > merged[-1][3]:
                merged[-1][3] = e
        else:
            merged.append([f0, f1, s, e])
    return [tuple(item) for item in merged]


def _stop_ffmpeg_process(proc):
    """Close stdout and terminate an active FFmpeg streaming process cleanly."""
    try:
        if proc.stdout:
            proc.stdout.close()
    except Exception:
        pass
    if proc.poll() is None:
        try:
            proc.terminate()
            proc.wait(timeout=3)
        except Exception:
            try:
                proc.kill()
                proc.wait(timeout=2)
            except Exception:
                pass


def extract_express_clips_wav(
    video_path,
    output_wav,
    windows,
    stream_index=0,
    stereo_for_demucs=False,
    isolate_center=False,
    dialogue_boost=False,
    audio_start_time=None,
    gap_sec=0.50,
    batch_size=45,
):
    """Extract only padded windows into a compact concatenated PCM WAV in one pass.

    Streams raw s16le PCM from a single FFmpeg process, skipping frames outside
    requested windows, inserting exact silence gaps between clips, and stopping
    FFmpeg early once the last window finishes.

    Returns (ok: bool, clip_map: list[dict]) where each clip_map entry has
    concat_start, concat_end, orig_start, orig_end.
    """
    _ = batch_size  # kept for signature compatibility
    if not windows or not video_path or not os.path.exists(video_path):
        return False, []
    if engine_shared.is_cancelled():
        return False, []

    sr = 44100 if stereo_for_demucs else 16000
    channels = 2 if stereo_for_demucs else 1
    frame_bytes = channels * 2
    gap_sec = max(0.0, float(gap_sec))
    gap_frames = int(round(gap_sec * sr))
    silence_bytes = b"\x00" * (gap_frames * frame_bytes)

    intervals = _normalize_clip_intervals(windows, sr)
    if not intervals:
        return False, []

    # Guard against high-PTS MPEG-TS / Blu-ray streams (e.g. start_time = 36000s)
    use_first_pts_zero = True
    if audio_start_time is not None:
        try:
            st = float(audio_start_time)
            if st >= 30.0 or st < -2.0:
                use_first_pts_zero = False
        except Exception:
            pass

    af = [
        "aresample=async=1:first_pts=0:max_soft_comp=0"
        if use_first_pts_zero
        else "aresample=async=1:max_soft_comp=0",
        f"aresample={sr}",
    ]
    if stereo_for_demucs:
        af.append("aformat=channel_layouts=stereo")
    elif isolate_center:
        af.append("pan=mono|c0=FC")
    else:
        af.append("aformat=channel_layouts=mono")

    if dialogue_boost:
        lp_freq = min(7000, int(sr * 0.44))
        af.extend([
            "highpass=f=80",
            f"lowpass=f={lp_freq}",
            "dynaudnorm=f=150:g=15:p=0.9:m=4.0:t=0.02",
        ])

    ffmpeg_exe = engine_shared.resolve_ffmpeg()
    cmd = [
        ffmpeg_exe, "-y", "-v", "error",
        "-i", video_path,
        "-map", f"0:a:{int(stream_index)}",
        "-vn", "-sn", "-dn",
        "-af", ",".join(af),
        "-f", "s16le",
        "-acodec", "pcm_s16le",
        "-ar", str(sr),
        "-ac", str(channels),
        "pipe:1",
    ]

    proc = None
    stderr_thread = None
    stderr_tail = []
    stderr_lock = threading.Lock()
    clip_map = []
    early_stopped = False
    cancelled = False
    out_frames = 0

    def _drain_stderr(pipe):
        try:
            while True:
                chunk = pipe.read(4096)
                if not chunk:
                    break
                with stderr_lock:
                    stderr_tail.append(chunk)
                    if len(stderr_tail) > 16:
                        del stderr_tail[0]
        except Exception:
            pass

    try:
        out_dir = os.path.dirname(os.path.abspath(output_wav))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)

        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            creationflags=engine_shared.SUBPROCESS_FLAGS,
        )
        engine_shared.register_active_process(proc)
        stderr_thread = threading.Thread(target=_drain_stderr, args=(proc.stderr,), daemon=True)
        stderr_thread.start()

        cur_frame = 0
        win_idx = 0
        clip_started_out = None
        clip_written = 0
        leftover = b""

        with wave.open(output_wav, "wb") as out_wf:
            out_wf.setnchannels(channels)
            out_wf.setsampwidth(2)
            out_wf.setframerate(sr)

            while True:
                if engine_shared.is_cancelled():
                    cancelled = True
                    break
                raw = proc.stdout.read(65536)
                if not raw:
                    break
                data = leftover + raw if leftover else raw
                usable = (len(data) // frame_bytes) * frame_bytes
                leftover = data[usable:]
                if usable == 0:
                    continue

                chunk_frames = usable // frame_bytes
                chunk_pos = 0
                while chunk_pos < chunk_frames and win_idx < len(intervals):
                    f0, f1, orig_s, orig_e = intervals[win_idx]
                    stream_pos = cur_frame + chunk_pos
                    if stream_pos < f0:
                        chunk_pos += min(f0 - stream_pos, chunk_frames - chunk_pos)
                        continue

                    if clip_started_out is None:
                        if clip_map and gap_frames > 0:
                            out_wf.writeframesraw(silence_bytes)
                            out_frames += gap_frames
                        clip_started_out = out_frames
                        clip_written = 0

                    take = min(f1 - stream_pos, chunk_frames - chunk_pos)
                    start_b = chunk_pos * frame_bytes
                    end_b = (chunk_pos + take) * frame_bytes
                    out_wf.writeframesraw(data[start_b:end_b])
                    out_frames += take
                    clip_written += take
                    chunk_pos += take

                    if stream_pos + take >= f1:
                        clip_map.append({
                            "concat_start": round(clip_started_out / float(sr), 4),
                            "concat_end": round((clip_started_out + clip_written) / float(sr), 4),
                            "orig_start": float(orig_s),
                            "orig_end": float(orig_e),
                        })
                        clip_started_out = None
                        clip_written = 0
                        win_idx += 1

                cur_frame += chunk_frames
                if win_idx >= len(intervals):
                    early_stopped = True
                    break

            if not cancelled and clip_started_out is not None and clip_written > 0:
                _, _, orig_s, _ = intervals[win_idx]
                actual_dur = clip_written / float(sr)
                clip_map.append({
                    "concat_start": round(clip_started_out / float(sr), 4),
                    "concat_end": round((clip_started_out + clip_written) / float(sr), 4),
                    "orig_start": float(orig_s),
                    "orig_end": round(orig_s + actual_dur, 4),
                })

        if early_stopped or cancelled:
            _stop_ffmpeg_process(proc)
        else:
            try:
                proc.wait(timeout=30)
            except Exception:
                _stop_ffmpeg_process(proc)

        if stderr_thread is not None:
            stderr_thread.join(timeout=2.0)

        rc = proc.returncode
        with stderr_lock:
            err_msg = b"".join(stderr_tail).decode("utf-8", errors="replace").strip()[-400:]

        if cancelled or engine_shared.is_cancelled():
            try:
                if os.path.exists(output_wav):
                    os.remove(output_wav)
            except Exception:
                pass
            return False, []

        ok = (
            (early_stopped or rc == 0)
            and bool(clip_map)
            and out_frames > 0
            and os.path.isfile(output_wav)
            and os.path.getsize(output_wav) > 44
        )
        if not ok:
            try:
                if os.path.exists(output_wav):
                    os.remove(output_wav)
            except Exception:
                pass
            if isolate_center and not stereo_for_demucs and not engine_shared.is_cancelled():
                print("WARNING: Express center channel extraction failed. Retrying full mix...", flush=True)
                return extract_express_clips_wav(
                    video_path, output_wav, windows,
                    stream_index=stream_index, stereo_for_demucs=False,
                    isolate_center=False, dialogue_boost=dialogue_boost,
                    audio_start_time=audio_start_time, gap_sec=gap_sec, batch_size=batch_size,
                )
            if err_msg:
                print(f"WARNING: Express clip extraction failed: {err_msg}", flush=True)
            return False, []

        if isolate_center and not stereo_for_demucs and step1_extract._wav_is_near_silent(output_wav):
            print(
                "WARNING: Express extracted center channel (FC) is silent. Retrying full mix...",
                flush=True,
            )
            return extract_express_clips_wav(
                video_path, output_wav, windows,
                stream_index=stream_index, stereo_for_demucs=False,
                isolate_center=False, dialogue_boost=dialogue_boost,
                audio_start_time=audio_start_time, gap_sec=gap_sec, batch_size=batch_size,
            )

        return True, clip_map
    except Exception as exc:
        if proc is not None:
            _stop_ffmpeg_process(proc)
        if stderr_thread is not None:
            stderr_thread.join(timeout=2.0)
        try:
            if os.path.exists(output_wav):
                os.remove(output_wav)
        except Exception:
            pass
        print(f"WARNING: Express clip extraction error: {exc}", flush=True)
        return False, []
    finally:
        if proc is not None:
            engine_shared.clear_active_process(proc)
            try:
                if proc.stderr:
                    proc.stderr.close()
            except Exception:
                pass


def remap_clip_words_to_movie_time(words_data, clip_map, tolerance=0.35):
    """Map transcribed words from concatenated clip time back to exact movie timestamps."""
    if not words_data or not clip_map:
        return []

    tol = max(0.0, float(tolerance))
    remapped = []
    for w in words_data:
        try:
            ws = float(w["start"])
            we = float(w["end"])
        except (KeyError, TypeError, ValueError):
            continue
        mid = 0.5 * (ws + we)

        chosen = None
        for cm in clip_map:
            if cm["concat_start"] <= mid <= cm["concat_end"]:
                chosen = cm
                break

        if chosen is None:
            best_dist = None
            for cm in clip_map:
                if mid < cm["concat_start"]:
                    dist = cm["concat_start"] - mid
                else:
                    dist = mid - cm["concat_end"]
                if dist <= tol and (best_dist is None or dist < best_dist):
                    best_dist = dist
                    chosen = cm

        if chosen is None:
            continue

        offset = chosen["orig_start"] - chosen["concat_start"]
        orig_s = max(chosen["orig_start"], min(chosen["orig_end"], ws + offset))
        orig_e = max(orig_s, min(chosen["orig_end"], we + offset))
        remapped.append({
            "word": str(w.get("word") or ""),
            "start": round(orig_s, 3),
            "end": round(orig_e, 3),
        })

    remapped.sort(key=lambda item: (item["start"], item["end"]))
    return remapped


def check_express_sync_health(
    remapped_words,
    flagged_cues,
    candidate_words,
    allowlist_phrases=None,
    window_margin=3.5,
):
    """Verify subtitles actually match the audio inside flagged windows.

    Returns (ok: bool, message: str). Returns False only when both target hits
    AND dialogue token overlap indicate out-of-sync subtitles.
    """
    n_cues = len(flagged_cues or [])
    if n_cues < 5:
        return True, "Sync OK (small cue count)."

    hits = step3_mute.hunt_target_words(
        remapped_words or [],
        candidate_words or [],
        0.0,
        0.0,
        allowlist_phrases=allowlist_phrases,
        emit_logs=False,
    )

    margin = float(window_margin)
    matched_cues = 0
    total_long_tokens = 0
    overlap_long_tokens = 0

    for cue in flagged_cues:
        c_lo = float(cue["start"]) - margin
        c_hi = float(cue["end"]) + margin
        if any(not (he < c_lo or hs > c_hi) for hs, he, _ in hits):
            matched_cues += 1

        cue_long = {t for t in (cue.get("tokens") or []) if len(t) >= 4}
        if cue_long:
            total_long_tokens += len(cue_long)
            heard_tokens = {
                step3_mute.clean_word(w.get("word", ""))
                for w in (remapped_words or [])
                if c_lo <= float(w.get("start", -9999.0)) <= c_hi
            }
            overlap_long_tokens += len(cue_long & heard_tokens)

    overlap = (overlap_long_tokens / float(total_long_tokens)) if total_long_tokens > 0 else 0.0
    if matched_cues == 0 and overlap < 0.15:
        return False, (
            f"Subtitles appear out of sync with audio "
            f"(0/{n_cues} flagged cues matched, {int(overlap * 100)}% dialogue overlap)."
        )
    return True, (
        f"Sync verified ({matched_cues}/{n_cues} flagged cues matched, "
        f"{int(overlap * 100)}% dialogue overlap)."
    )
