import datetime
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import engine_shared
import express_mode as _express_mode
import sniper_mode as _sniper_mode

from step1_extract import extract_audio
import step3_mute
from step3_mute import apply_censor
import vocal_separator

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def get_duration(file_path):
    """Return media duration in seconds (0.0 if probing fails)."""
    try:
        res = subprocess.run(
            [
                engine_shared.resolve_ffprobe(), "-v", "error", "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1", file_path,
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
            creationflags=engine_shared.SUBPROCESS_FLAGS,
        )
        val = float((res.stdout or "").strip())
        return val if val > 0 else 0.0
    except Exception:
        return 0.0


def get_file_size_mb(file_path):
    try:
        size_bytes = os.path.getsize(file_path)
        return round(size_bytes / (1024 * 1024), 2)
    except Exception:
        return 0.0


def _extract_verification_clips_wav(
    video_path,
    output_wav,
    mute_regions,
    stream_index=0,
    isolate_center=False,
    total_duration=0.0,
    pad_sec=1.25,
    max_clips=60,
):
    """Extract ONLY short padded clips around each mute region (concatenated with 0.35s silence
    separators) into a compact 16 kHz mono WAV so Step 4 Verification runs in ~3-5 seconds
    instead of re-transcribing an entire 2-hour movie (~60x-100x faster!).

    Returns (ok: bool, clip_count: int, total_clip_sec: float). Falls back cleanly (False)
    when there are no regions or >max_clips regions so the caller can use full extraction.
    """
    if not mute_regions or not video_path or not os.path.exists(video_path):
        return False, 0, 0.0

    # Expand each mute region by +/- pad_sec and merge overlapping/nearby windows
    expanded = []
    for s, e, _ in mute_regions:
        ws = max(0.0, float(s) - pad_sec)
        we = float(e) + pad_sec
        if total_duration and total_duration > 0:
            we = min(float(total_duration), we)
        if we > ws + 0.1:
            expanded.append((ws, we))
    if not expanded:
        return False, 0, 0.0

    expanded.sort(key=lambda r: (r[0], r[1]))
    merged = [list(expanded[0])]
    for ws, we in expanded[1:]:
        if ws <= merged[-1][1] + 1.5:
            merged[-1][1] = max(merged[-1][1], we)
        else:
            merged.append([ws, we])

    if len(merged) > max_clips:
        return False, len(merged), 0.0

    total_clip_sec = sum(we - ws for ws, we in merged)
    # Build a single FFmpeg filtergraph script extracting & concatenating all clips
    parts = []
    concat_inputs = []
    base_pre = f"[0:a:{stream_index}]aresample=16000"
    if isolate_center:
        base_pre += ",pan=mono|c0=FC"
    else:
        base_pre += ",aformat=channel_layouts=mono"
    n_clips = len(merged)
    if n_clips > 1:
        split_labels = "".join(f"[s{i}]" for i in range(n_clips))
        parts.append(f"{base_pre},asplit={n_clips}{split_labels}")
    else:
        parts.append(f"{base_pre}[s0]")

    for i, (ws, we) in enumerate(merged):
        parts.append(f"[s{i}]atrim=start={ws:.3f}:end={we:.3f},asetpts=PTS-STARTPTS[c{i}]")
        concat_inputs.append(f"[c{i}]")
        if i + 1 < n_clips:
            parts.append(f"aevalsrc=0:s=16000:c=mono:d=0.35[g{i}]")
            concat_inputs.append(f"[g{i}]")

    n_seg = len(concat_inputs)
    parts.append(f"{''.join(concat_inputs)}concat=n={n_seg}:v=0:a=1[vout]")
    graph = ";".join(parts)

    fd, fc_path = tempfile.mkstemp(prefix="mm_vclips_", suffix=".txt")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(graph)
        ffmpeg_exe = engine_shared.resolve_ffmpeg()
        fc_flag = step3_mute._get_filter_complex_file_flag(ffmpeg_exe)
        cmd = [
            ffmpeg_exe, "-y", "-v", "error",
            "-i", video_path,
            fc_flag, fc_path,
            "-map", "[vout]",
            "-acodec", "pcm_s16le",
            "-ar", "16000",
            "-ac", "1",
            output_wav,
        ]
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
            proc.communicate(timeout=120)
        finally:
            engine_shared.clear_active_process(proc)
        ok = (
            not engine_shared.is_cancelled()
            and proc.returncode == 0
            and os.path.isfile(output_wav)
            and os.path.getsize(output_wav) > 1024
        )
        return ok, n_clips, total_clip_sec
    except Exception:
        return False, n_clips, total_clip_sec
    finally:
        try:
            if os.path.exists(fc_path):
                os.remove(fc_path)
        except Exception:
            pass


def _json_file_is_valid(path):
    """Return True if path exists and parses as valid non-empty JSON."""
    if not path or not os.path.exists(path) or os.path.getsize(path) <= 10:
        return False
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return isinstance(data, (dict, list))
    except Exception:
        return False


def run_transcription(
    temp_wav,
    temp_json,
    device="cuda",
    whisper_model="base.en",
    extraction_mode=None,
    progress_range=(15, 75),
):
    """Run transcription in an isolated subprocess, piping output through sys.stdout.

    Returns (success: bool, exit_code: int).
    Remaps child [PROGRESS] 15..75 into progress_range so Step 4 verification never
    causes the GUI progress bar to jump backwards.
    """
    if engine_shared.is_cancelled():
        return False, engine_shared.EXIT_CANCELLED

    is_frozen = getattr(sys, "frozen", False)
    if is_frozen:
        worker = os.path.join(os.path.dirname(sys.executable), "transcribe_worker.exe")
        cmd = [worker, temp_wav, temp_json, device, whisper_model]
    else:
        step2 = os.path.join(BASE_DIR, "step2_transcribe.py")
        cmd = [sys.executable, step2, temp_wav, temp_json, device, whisper_model]

    if extraction_mode:
        cmd.append(extraction_mode)

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"

    try:
        with open(engine_shared.get_settings_path(), "r", encoding="utf-8") as _sf:
            _cfg = json.load(_sf)
        _cache = (_cfg.get("model_cache_dir") or "").strip()
        if _cache and os.path.isdir(_cache):
            env["HF_HOME"] = _cache
            env["HUGGINGFACE_HUB_CACHE"] = _cache
            print(f"INFO: Using custom model cache: {_cache}", flush=True)
    except Exception:
        pass

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
        env=env,
        creationflags=engine_shared.SUBPROCESS_FLAGS,
    )
    engine_shared.register_active_process(proc)

    p_lo, p_hi = progress_range
    remap_progress = (p_lo, p_hi) != (15, 75)

    try:
        for line in proc.stdout:
            if remap_progress and line.startswith("[PROGRESS]"):
                try:
                    raw_p = int(line.split(" ", 1)[1].strip())
                    frac = max(0.0, min(1.0, (raw_p - 15) / 60.0))
                    mapped = p_lo + int(frac * (p_hi - p_lo))
                    print(f"[PROGRESS] {mapped}", flush=True)
                    continue
                except Exception:
                    pass
            print(line, end="", flush=True)
        proc.wait()
    finally:
        engine_shared.clear_active_process(proc)

    if engine_shared.is_cancelled():
        return False, engine_shared.EXIT_CANCELLED

    if proc.returncode != 0:
        # Long movies occasionally exit 0xC0000409 during C++ teardown AFTER writing valid JSON.
        if _json_file_is_valid(temp_json):
            print(
                f"INFO: {device.upper()} transcription subprocess exited with code "
                f"{proc.returncode} after writing a valid transcript. Continuing...",
                flush=True,
            )
            return True, 0

        print(
            f"WARNING: {device.upper()} transcription subprocess exited with code {proc.returncode}.",
            flush=True,
        )
        return False, proc.returncode
    return True, 0


def get_word_counts(json_path, settings_path):
    """Reads the timestamps and returns counts for every word/phrase mentioned
    in all setting lists (Filter, Clean, DreamClean, Custom Presets).
    """
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        words_data = raw.get("words", []) if isinstance(raw, dict) else raw

        with open(settings_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)

        all_candidate_phrases = set()
        for key in ("filter_words", "clean_words", "dreamclean_words"):
            for phrase in cfg.get(key, []):
                p = phrase.lower().strip()
                if p:
                    all_candidate_phrases.add(p)
        for custom_list in cfg.get("custom_presets", {}).values():
            for phrase in custom_list:
                p = phrase.lower().strip()
                if p:
                    all_candidate_phrases.add(p)

        target_mappings = engine_shared.expand_target_phrases(all_candidate_phrases, preserve_mapping=True)
        exact_by_len = {}
        for phrase, canon_name in target_mappings:
            exact_by_len.setdefault(len(phrase), {})[tuple(phrase)] = canon_name
        sorted_lengths = sorted(exact_by_len.keys(), reverse=True)

        counts = {p: 0 for p in all_candidate_phrases}
        cleaned = [engine_shared.clean_token(w.get("word", "")) for w in words_data]
        n = len(cleaned)
        i = 0
        while i < n:
            match_found = False
            for plen in sorted_lengths:
                if i + plen <= n:
                    key = tuple(cleaned[i : i + plen])
                    canon_name = exact_by_len[plen].get(key)
                    if canon_name is not None:
                        if canon_name in counts:
                            counts[canon_name] += 1
                        else:
                            joined = " ".join(key)
                            counts[joined] = counts.get(joined, 0) + 1
                        i += plen
                        match_found = True
                        break
            if not match_found:
                i += 1
        return counts
    except Exception as e:
        print(f"Error counting words: {e}", flush=True)
        return {}


def process_movie(
    target_movie,
    mode="full",
    custom_words=None,
    edition=None,
    whisper_model="base.en",
    series_info=None,
    custom_mutes=None,
    audio_track_index=0,
    version_tracks=None,
    backup_audio=False,
    express_mode=None,
    sniper_mode=None,
):
    engine_shared.reset_cancel()
    settings_path = engine_shared.get_settings_path()

    # Dedicated per-run temporary directory inside OS temp (never read-only Program Files!)
    work_dir = tempfile.mkdtemp(prefix="moviemuter_")
    try:
        temp_wav = os.path.join(work_dir, f"temp_audio_track_{audio_track_index}.wav")

        movie_id = engine_shared.get_movie_id(target_movie)
        timestamps_dir = engine_shared.get_timestamps_dir()

        if movie_id:
            track_suffix = f"_track{audio_track_index}" if audio_track_index > 0 else ""
            persistent_json = os.path.join(timestamps_dir, f"{movie_id}{track_suffix}.json")
        else:
            persistent_json = os.path.join(work_dir, f"temp_timestamps_track_{audio_track_index}.json")

        temp_json = persistent_json

        # Single combined ffprobe call for duration + audio tracks + start_time
        media_info = engine_shared.probe_media(target_movie)
        _probe_tracks = media_info.get("audio_tracks") or []
        total_duration = media_info.get("duration") or get_duration(target_movie)
        print(f"[DURATION] {total_duration}", flush=True)

        original_size = get_file_size_mb(target_movie)
        print(f"[ORIGINAL_SIZE] {original_size}", flush=True)

        # Read transcription & extraction settings once
        cfg = {}
        try:
            with open(settings_path, "r", encoding="utf-8") as _sf:
                cfg = json.load(_sf)
        except Exception:
            cfg = {}

        # Support per-file automatic language track selection (audio_track_index < 0 in Batch/Watch mode)
        if int(audio_track_index) < 0:
            audio_track_index = engine_shared.select_best_audio_track(
                _probe_tracks, preferred_lang=(cfg.get("language") or "en")
            )
            if _probe_tracks and 0 <= audio_track_index < len(_probe_tracks):
                print(
                    f"INFO: Auto-selected audio track {audio_track_index + 1}: "
                    f"{_probe_tracks[audio_track_index].get('display_label', '')}",
                    flush=True,
                )
            # Re-bind per-track temp paths after auto-selection
            temp_wav = os.path.join(work_dir, f"temp_audio_track_{audio_track_index}.wav")
            if movie_id:
                track_suffix = f"_track{audio_track_index}" if audio_track_index > 0 else ""
                persistent_json = os.path.join(timestamps_dir, f"{movie_id}{track_suffix}.json")
                temp_json = persistent_json

        # Only isolate center channel when the probed track ACTUALLY has an FC channel
        selected_track_info = (
            _probe_tracks[audio_track_index]
            if _probe_tracks and 0 <= audio_track_index < len(_probe_tracks)
            else {}
        )
        isolate_center = step3_mute.track_has_center_channel(selected_track_info)
        audio_start_time = selected_track_info.get("start_time")

        dialogue_boost = bool(cfg.get("dialogue_boost", False))
        # Default vocal_separation ON when HTDemucs is installed & user hasn't explicitly disabled it
        demucs_available = vocal_separator.is_available()
        vocal_separation = bool(cfg.get("vocal_separation", demucs_available))
        speech_capture_mode = (cfg.get("speech_capture_mode") or "balanced").strip().lower()
        if cfg.get("disable_vad", False):
            speech_capture_mode = "max_capture"
        lang_setting = (cfg.get("language") or "en").strip().lower()
        prompt_setting = (cfg.get("initial_prompt") or "").strip()

        # CRITICAL: When HTDemucs vocal separation is active, feed the FULL stereo mix
        # (NOT center-only!) so panned FL/FR dialogue & off-screen voices are NEVER missed!
        will_use_htdemucs = bool(vocal_separation and demucs_available)
        if will_use_htdemucs:
            _mode_parts = ["htdemucs_vocals"]
        else:
            _mode_parts = ["center" if isolate_center else "full"]
        if dialogue_boost:
            _mode_parts.append("boost")
        if speech_capture_mode != "balanced":
            _mode_parts.append(speech_capture_mode)
        if lang_setting and lang_setting != "en":
            _mode_parts.append(f"lang={lang_setting}")
        if prompt_setting:
            p_hash = hashlib.sha1(prompt_setting.encode("utf-8", "ignore")).hexdigest()[:8]
            _mode_parts.append(f"p={p_hash}")
        extraction_mode = "+".join(_mode_parts)
        use_express = (
            bool(cfg.get("subtitle_express_mode", False))
            if express_mode is None
            else bool(express_mode)
        )
        allowlist_enabled = bool(cfg.get("allowlist_enabled", True))
        allowlist_phrases = (
            cfg.get("allowlist_phrases", engine_shared.DEFAULT_ALLOWLIST_PHRASES)
            if allowlist_enabled
            else None
        )
        candidate_words_all = _express_mode.collect_all_candidate_words(cfg, custom_words=custom_words)
        words_sig = _express_mode.words_signature(candidate_words_all)
        express_tag = f"express+w={words_sig}+{extraction_mode}"
        use_sniper = (
            bool(cfg.get("turbo_sniper_mode", False))
            if sniper_mode is None
            else bool(sniper_mode)
        )
        sniper_tag = f"sniper+w={words_sig}+{extraction_mode}"

        # Build the output path
        _, extension = os.path.splitext(target_movie)
        if extension.lower() == ".ts":
            extension = ".mp4"
        id_tag = f" [MovieMuterID-{movie_id}]" if movie_id else ""

        if series_info:
            series_name = engine_shared.sanitize_filename(series_info.get("name", "Unknown Series"))
            season_num = int(series_info.get("season", 1))
            episode_num = int(series_info.get("episode", 1))
            base_out_dir = series_info.get("output_dir") or os.path.dirname(target_movie)

            norm_base = os.path.normpath(base_out_dir)
            base_folder_name = os.path.basename(norm_base).lower()
            base_folder_name = re.sub(r"\[(?:imdbid|tvdbid|tmdbid)-[^\]]*\]", "", base_folder_name).strip()
            series_base_name = series_name.split(" (")[0].lower()

            if base_folder_name == series_name.lower() or base_folder_name == series_base_name:
                clean_dir = os.path.join(base_out_dir, f"Season {season_num:02d}")
            else:
                clean_dir = os.path.join(base_out_dir, series_name, f"Season {season_num:02d}")

            try:
                os.makedirs(clean_dir, exist_ok=True)
            except Exception:
                clean_dir = os.path.dirname(target_movie)

            edition_tag = f" {{edition-{engine_shared.sanitize_filename(edition)}}}" if edition else ""
            base_name = f"{series_name} - S{season_num:02d}E{episode_num:02d}{edition_tag}{id_tag}{extension}"
        else:
            clean_dir = os.path.join(os.path.dirname(target_movie), "Clean Movies")
            try:
                os.makedirs(clean_dir, exist_ok=True)
            except Exception:
                clean_dir = os.path.dirname(target_movie)

            clean_name = engine_shared.clean_movie_name(os.path.basename(target_movie))
            if id_tag and id_tag in clean_name:
                id_tag = ""

            if edition:
                safe_ed = engine_shared.sanitize_filename(edition)
                base_name = f"{clean_name}{id_tag} {{edition-{safe_ed}}}{extension}"
            else:
                base_name = f"{clean_name}{id_tag}{extension}"

        final_output = os.path.join(clean_dir, base_name)

        # Hard safety guard: never allow ffmpeg to overwrite the source movie in place!
        if os.path.abspath(final_output) == os.path.abspath(target_movie):
            stem, ext2 = os.path.splitext(final_output)
            final_output = f"{stem}_clean{ext2}"

        # ── Steps 1 & 2: Extract + Transcribe ──────────────────────────────
        if mode in ("full", "analyze"):
            print(f"--- Starting Analysis for: {target_movie} ---", flush=True)
            print("[STEP] 1", flush=True)
            print("[PROGRESS] 2", flush=True)

            # In analyze-only mode, map transcription 15..98 so progress finishes at 100% cleanly!
            transcribe_range = (15, 95) if mode == "analyze" else (15, 75)

            cache_valid = False
            if os.path.exists(persistent_json):
                cache_model = None
                cache_extraction = "full"
                try:
                    with open(persistent_json, "r", encoding="utf-8") as f:
                        cached = json.load(f)
                    if isinstance(cached, dict):
                        cache_model = cached.get("whisper_model")
                        cache_extraction = cached.get("extraction", "full")
                except Exception:
                    cache_model = None

                if cache_extraction == extraction_mode and (
                    cache_model == whisper_model
                    or (use_sniper and cache_model == "large-v3")
                ):
                    print(f"Found persistent transcript (model: {cache_model}): {persistent_json}", flush=True)
                    print("Skipping slow AI transcription phase...", flush=True)
                    print(f"[PROGRESS] {transcribe_range[1]}", flush=True)
                    cache_valid = True
                elif (
                    use_sniper
                    and cache_model == _sniper_mode.SNIPER_MODEL_TAG
                    and cache_extraction == sniper_tag
                ):
                    print(f"Found persistent Sniper transcript (model: {cache_model}): {persistent_json}", flush=True)
                    print("Skipping Two-Stage Sniper AI transcription phase...", flush=True)
                    print(f"[PROGRESS] {transcribe_range[1]}", flush=True)
                    cache_valid = True
                elif cache_model == whisper_model and use_express and cache_extraction == express_tag:
                    print(f"Found persistent Express transcript (model: {cache_model}): {persistent_json}", flush=True)
                    print("Skipping Express AI transcription phase...", flush=True)
                    print(f"[PROGRESS] {transcribe_range[1]}", flush=True)
                    cache_valid = True
                else:
                    if cache_model == whisper_model:
                        print(f"Transcript used '{cache_extraction}' extraction, now '{express_tag if use_express else (sniper_tag if use_sniper else extraction_mode)}'. Re-transcribing...", flush=True)
                    elif cache_model:
                        print(f"Model changed ({cache_model} -> {_sniper_mode.SNIPER_MODEL_TAG if use_sniper else whisper_model}). Re-transcribing...", flush=True)
                    else:
                        print("Stale transcript (old format). Re-transcribing...", flush=True)
                    try:
                        os.remove(persistent_json)
                    except Exception:
                        pass

            express_succeeded = False
            if not cache_valid:
                if use_express and not engine_shared.is_cancelled():
                    segs, sub_err = _express_mode.load_subtitle_segments_for_express(
                        target_movie,
                        work_dir,
                        lang_code=lang_setting,
                        pre_probed_subs=media_info.get("subtitle_streams"),
                    )
                    if engine_shared.is_cancelled():
                        return False
                    if sub_err:
                        print(f"INFO: Express Mode — {sub_err} Falling back to full Whisper analysis.", flush=True)
                    else:
                        scan = _express_mode.find_flagged_subtitle_windows(
                            segs,
                            candidate_words_all,
                            allowlist_phrases=allowlist_phrases,
                            total_duration=total_duration,
                        )
                        if scan.get("fallback_reason"):
                            print(
                                f"INFO: Express Mode — {scan['fallback_reason']} Falling back to full Whisper analysis.",
                                flush=True,
                            )
                        elif not scan.get("windows"):
                            print(
                                f"INFO: Express Mode scanned {len(segs)} subtitle cues — "
                                f"0 target words found across all presets! Skipping Whisper.",
                                flush=True,
                            )
                            empty_payload = {
                                "whisper_model": whisper_model,
                                "extraction": express_tag,
                                "express_mode": True,
                                "express_windows": 0,
                                "express_audio_sec": 0.0,
                                "words": [],
                            }
                            tmp_json_out = temp_json + ".tmp"
                            with open(tmp_json_out, "w", encoding="utf-8") as _ef:
                                json.dump(empty_payload, _ef, indent=2)
                                _ef.flush()
                                try:
                                    os.fsync(_ef.fileno())
                                except Exception:
                                    pass
                            os.replace(tmp_json_out, temp_json)
                            print(f"[PROGRESS] {transcribe_range[1]}", flush=True)
                            print(f"Transcription complete. Saved to: {persistent_json}", flush=True)
                            express_succeeded = True
                        else:
                            print(
                                f"INFO: Express Mode — scanning {len(scan['windows'])} clipped window(s) "
                                f"({scan['total_clip_sec']:.1f}s vs {total_duration:.0f}s full movie)...",
                                flush=True,
                            )
                            print("[PROGRESS] 6", flush=True)
                            clip_ok = False
                            clip_map = []
                            if will_use_htdemucs:
                                exp_stereo_wav = os.path.join(work_dir, "express_stereo_44k.wav")
                                s_ok, s_map = _express_mode.extract_express_clips_wav(
                                    target_movie,
                                    exp_stereo_wav,
                                    scan["windows"],
                                    stream_index=audio_track_index,
                                    stereo_for_demucs=True,
                                    isolate_center=False,
                                    dialogue_boost=dialogue_boost,
                                    audio_start_time=audio_start_time,
                                )
                                if s_ok and not engine_shared.is_cancelled():
                                    print("[PROGRESS] 10", flush=True)
                                    dem_ok = vocal_separator.separate_vocals(
                                        exp_stereo_wav,
                                        temp_wav,
                                        target_sr=16000,
                                        progress_range=(10, 14),
                                    )
                                    if dem_ok:
                                        clip_ok = True
                                        clip_map = s_map
                                    else:
                                        print("INFO: Express Mode — HTDemucs vocal extraction failed; falling back to mono clip extraction.", flush=True)
                            if not clip_ok and not engine_shared.is_cancelled():
                                clip_ok, clip_map = _express_mode.extract_express_clips_wav(
                                    target_movie,
                                    temp_wav,
                                    scan["windows"],
                                    stream_index=audio_track_index,
                                    stereo_for_demucs=False,
                                    isolate_center=isolate_center,
                                    dialogue_boost=dialogue_boost,
                                    audio_start_time=audio_start_time,
                                )
                            if engine_shared.is_cancelled():
                                return False
                            if not clip_ok or not clip_map:
                                print("INFO: Express Mode — clip extraction failed. Falling back to full Whisper analysis.", flush=True)
                            else:
                                print("[PROGRESS] 14", flush=True)
                                print("[STEP] 2", flush=True)
                                print("Express Mode: transcribing flagged clips with Whisper AI...", flush=True)
                                print("[PROGRESS] 15", flush=True)
                                express_raw_json = os.path.join(work_dir, "express_raw.json")
                                exp_tr_ok, exp_rc = run_transcription(
                                    temp_wav,
                                    express_raw_json,
                                    device="cuda",
                                    whisper_model=whisper_model,
                                    extraction_mode=express_tag,
                                    progress_range=transcribe_range,
                                )
                                if not exp_tr_ok and not engine_shared.is_cancelled() and exp_rc != engine_shared.EXIT_HOST_OOM:
                                    print("INFO: Retrying Express transcription on CPU...", flush=True)
                                    exp_tr_ok, _ = run_transcription(
                                        temp_wav,
                                        express_raw_json,
                                        device="cpu",
                                        whisper_model=whisper_model,
                                        extraction_mode=express_tag,
                                        progress_range=transcribe_range,
                                    )
                                if engine_shared.is_cancelled():
                                    return False
                                if exp_tr_ok and _json_file_is_valid(express_raw_json):
                                    with open(express_raw_json, "r", encoding="utf-8") as _rf:
                                        _raw_obj = json.load(_rf)
                                    _raw_words = _raw_obj.get("words", []) if isinstance(_raw_obj, dict) else _raw_obj
                                    remapped_words = _express_mode.remap_clip_words_to_movie_time(_raw_words, clip_map)
                                    sync_ok, sync_msg = _express_mode.check_express_sync_health(
                                        remapped_words,
                                        scan["flagged_cues"],
                                        candidate_words_all,
                                        allowlist_phrases=allowlist_phrases,
                                    )
                                    if sync_ok:
                                        print(f"INFO: Express Mode — {sync_msg}", flush=True)
                                        exp_payload = {
                                            "whisper_model": whisper_model,
                                            "extraction": express_tag,
                                            "express_mode": True,
                                            "express_windows": len(scan["windows"]),
                                            "express_audio_sec": round(scan["total_clip_sec"], 1),
                                            "words": remapped_words,
                                        }
                                        tmp_json_out = temp_json + ".tmp"
                                        with open(tmp_json_out, "w", encoding="utf-8") as _ef:
                                            json.dump(exp_payload, _ef, indent=2)
                                            _ef.flush()
                                            try:
                                                os.fsync(_ef.fileno())
                                            except Exception:
                                                pass
                                        os.replace(tmp_json_out, temp_json)
                                        print(f"Transcription complete. Saved to: {persistent_json}", flush=True)
                                        express_succeeded = True
                                    else:
                                        print(
                                            f"WARNING: Express Mode — {sync_msg} Falling back to full Whisper analysis...",
                                            flush=True,
                                        )
                                else:
                                    print("INFO: Express Mode — clip transcription failed. Falling back to full Whisper analysis...", flush=True)

            if not cache_valid and not express_succeeded and not engine_shared.is_cancelled():
                used_vocal_sep = False
                if will_use_htdemucs:
                    boost_note = " + dialogue boost" if dialogue_boost else ""
                    fast_gate = bool(cfg.get("fast_htdemucs_gate", False))
                    print(
                        f"Starting HTDemucs AI vocal extraction for audio track {audio_track_index}{boost_note} "
                        f"(streaming stereo mix -> clean vocals for Whisper)...",
                        flush=True,
                    )
                    print("[PROGRESS] 6", flush=True)
                    used_vocal_sep = vocal_separator.separate_vocals_stream(
                        input_media=target_movie,
                        output_wav_path=temp_wav,
                        stream_index=audio_track_index,
                        dialogue_boost=dialogue_boost,
                        audio_start_time=audio_start_time,
                        total_duration=total_duration,
                        fast_speech_gate=fast_gate,
                        target_sr=16000,
                        progress_range=(6, 14),
                    )
                    success = used_vocal_sep
                else:
                    if vocal_separation:
                        print(
                            "INFO: HTDemucs AI Vocal Separation requested but PyTorch+demucs runtime "
                            "was not found; using standard extraction.",
                            flush=True,
                        )
                    success = False

                if not used_vocal_sep and not engine_shared.is_cancelled():
                    center_note = " (center channel for AI)" if isolate_center else ""
                    boost_note = " + dialogue boost" if dialogue_boost else ""
                    print(f"Starting extraction for audio track {audio_track_index}{center_note}{boost_note}...", flush=True)
                    success = extract_audio(
                        target_movie,
                        temp_wav,
                        stream_index=audio_track_index,
                        isolate_center=isolate_center,
                        dialogue_boost=dialogue_boost,
                        audio_start_time=audio_start_time,
                    )
                if engine_shared.is_cancelled() or not success:
                    if not engine_shared.is_cancelled():
                        print("ERROR: Audio extraction failed. Aborting.", flush=True)
                    return False
                print(f"[PROGRESS] {14 if used_vocal_sep else 10}", flush=True)

                # ── Step 2: Transcribe ─────────────────────────────────────
                print("[STEP] 2", flush=True)
                print("Loading the Whisper AI model...", flush=True)
                print("[PROGRESS] 15", flush=True)

                if use_sniper:
                    p_lo, p_hi = transcribe_range
                    p_mid = p_lo + int((p_hi - p_lo) * 0.72)
                    p_s2_lo = min(p_hi - 1, p_mid + 2)
                    sniper_s1_json = os.path.join(work_dir, "sniper_stage1.json")
                    print(
                        "INFO: Sniper Mode Stage 1 — transcribing full audio with large-v3-turbo...",
                        flush=True,
                    )
                    success, rc = run_transcription(
                        temp_wav,
                        sniper_s1_json,
                        device="cuda",
                        whisper_model="large-v3-turbo",
                        extraction_mode=extraction_mode,
                        progress_range=(p_lo, p_mid),
                    )
                    if not success and not engine_shared.is_cancelled():
                        if rc == engine_shared.EXIT_HOST_OOM:
                            print("ERROR: Host system ran out of memory during Stage 1 transcription. Aborting.", flush=True)
                            return False
                        print("INFO: Retrying Sniper Stage 1 transcription on CPU...", flush=True)
                        success, _ = run_transcription(
                            temp_wav,
                            sniper_s1_json,
                            device="cpu",
                            whisper_model="large-v3-turbo",
                            extraction_mode=extraction_mode,
                            progress_range=(p_lo, p_mid),
                        )

                    if engine_shared.is_cancelled() or not success or not _json_file_is_valid(sniper_s1_json):
                        if not engine_shared.is_cancelled():
                            print("ERROR: Sniper Stage 1 transcription failed. Aborting.", flush=True)
                        return False

                    with open(sniper_s1_json, "r", encoding="utf-8") as _s1f:
                        _s1_obj = json.load(_s1f)
                    turbo_words = _s1_obj.get("words", []) if isinstance(_s1_obj, dict) else _s1_obj

                    # Best-effort subtitle cues for Source C gap detection (works fine without subs)
                    sub_segs = None
                    try:
                        sub_segs, _ = _express_mode.load_subtitle_segments_for_express(
                            target_movie,
                            work_dir,
                            lang_code=lang_setting,
                            pre_probed_subs=media_info.get("subtitle_streams"),
                        )
                    except Exception:
                        sub_segs = None

                    plan = _sniper_mode.collect_sniper_windows(
                        turbo_words,
                        candidate_words_all,
                        allowlist_phrases=allowlist_phrases,
                        subtitle_segs=sub_segs,
                        total_duration=total_duration,
                    )
                    final_words = list(turbo_words)
                    st = plan["stats"]
                    if plan["windows"]:
                        print(
                            f"INFO: Sniper Mode Stage 2 — refining {len(plan['windows'])} window(s) "
                            f"({plan['total_clip_sec']:.1f}s vs {total_duration:.0f}s full movie; "
                            f"hits={st['candidate_hits']}, low_conf={st['low_conf_clusters']}, "
                            f"sub_gaps={st['subtitle_gaps']}"
                            + (", capped" if st.get("capped") else "")
                            + ") with large-v3...",
                            flush=True,
                        )
                        sniper_clips_wav = os.path.join(work_dir, "sniper_clips.wav")
                        sniper_s2_json = os.path.join(work_dir, "sniper_stage2.json")
                        sl_ok, clip_map = _sniper_mode.slice_wav_windows(
                            temp_wav, sniper_clips_wav, plan["windows"]
                        )
                        if sl_ok and clip_map and not engine_shared.is_cancelled():
                            s2_ok, s2_rc = run_transcription(
                                sniper_clips_wav,
                                sniper_s2_json,
                                device="cuda",
                                whisper_model="large-v3",
                                extraction_mode=sniper_tag,
                                progress_range=(p_s2_lo, p_hi),
                            )
                            if not s2_ok and not engine_shared.is_cancelled() and s2_rc != engine_shared.EXIT_HOST_OOM:
                                print("INFO: Retrying Sniper Stage 2 transcription on CPU...", flush=True)
                                s2_ok, _ = run_transcription(
                                    sniper_clips_wav,
                                    sniper_s2_json,
                                    device="cpu",
                                    whisper_model="large-v3",
                                    extraction_mode=sniper_tag,
                                    progress_range=(p_s2_lo, p_hi),
                                )
                            if engine_shared.is_cancelled():
                                return False
                            if s2_ok and _json_file_is_valid(sniper_s2_json):
                                with open(sniper_s2_json, "r", encoding="utf-8") as _s2f:
                                    _s2_obj = json.load(_s2f)
                                s2_words = _s2_obj.get("words", []) if isinstance(_s2_obj, dict) else _s2_obj
                                remapped_s2 = _express_mode.remap_clip_words_to_movie_time(s2_words, clip_map)
                                final_words = _sniper_mode.splice_sniper_words(
                                    turbo_words, remapped_s2, plan["windows"]
                                )
                                print(
                                    f"INFO: Sniper Mode Stage 2 merged {len(remapped_s2)} refined word(s) "
                                    f"from large-v3 into timeline ({len(final_words)} total).",
                                    flush=True,
                                )
                            else:
                                print(
                                    "WARNING: Sniper Mode Stage 2 (large-v3) failed; keeping Stage 1 turbo transcript.",
                                    flush=True,
                                )
                        else:
                            print(
                                "WARNING: Sniper Mode clip slicing failed; keeping Stage 1 turbo transcript.",
                                flush=True,
                            )
                    else:
                        print(
                            "INFO: Sniper Mode — Stage 1 found 0 windows needing large-v3 refinement; "
                            "keeping Stage 1 transcript.",
                            flush=True,
                        )

                    sniper_payload = {
                        "whisper_model": _sniper_mode.SNIPER_MODEL_TAG,
                        "extraction": sniper_tag,
                        "sniper_mode": True,
                        "sniper_windows": len(plan["windows"]),
                        "sniper_audio_sec": round(plan["total_clip_sec"], 1),
                        "sniper_stats": st,
                        "words": final_words,
                    }
                    tmp_sniper_out = temp_json + ".tmp"
                    with open(tmp_sniper_out, "w", encoding="utf-8") as _sf_out:
                        json.dump(sniper_payload, _sf_out, indent=2)
                        _sf_out.flush()
                        try:
                            os.fsync(_sf_out.fileno())
                        except Exception:
                            pass
                    os.replace(tmp_sniper_out, temp_json)
                    print(f"[PROGRESS] {p_hi}", flush=True)
                else:
                    success, rc = run_transcription(
                        temp_wav,
                        temp_json,
                        device="cuda",
                        whisper_model=whisper_model,
                        extraction_mode=extraction_mode,
                        progress_range=transcribe_range,
                    )
                    if not success and not engine_shared.is_cancelled():
                        if rc == engine_shared.EXIT_HOST_OOM:
                            print("ERROR: Host system ran out of memory during transcription. Aborting.", flush=True)
                            return False
                        print("INFO: Retrying transcription on CPU...", flush=True)
                        success, _ = run_transcription(
                            temp_wav,
                            temp_json,
                            device="cpu",
                            whisper_model=whisper_model,
                            extraction_mode=extraction_mode,
                            progress_range=transcribe_range,
                        )

                    if engine_shared.is_cancelled() or not success:
                        if not engine_shared.is_cancelled():
                            print("ERROR: Transcription failed. Aborting.", flush=True)
                        return False

                print(f"Transcription complete. Saved to: {persistent_json}", flush=True)

            if mode == "analyze":
                print("Analyzing word counts for presets...", flush=True)
                counts = get_word_counts(temp_json, settings_path)
                print(f"[COUNTS] {json.dumps(counts)}", flush=True)
                print("[PROGRESS] 100", flush=True)
                print("Analysis complete. Waiting for your selection.", flush=True)
                return True

        if engine_shared.is_cancelled():
            return False

        # ── Optional: back up the original audio track before muting ───────
        if backup_audio:
            try:
                _b_dir = (cfg.get("audio_backup_dir") or "").strip() or engine_shared.get_backup_dir()
                _b_path = engine_shared.backup_audio_track(
                    target_movie, audio_track_index, _b_dir, movie_id, tracks=_probe_tracks
                )
                if _b_path:
                    print(f"INFO: Original audio track backed up to: {_b_path}", flush=True)
                else:
                    print("WARNING: Audio backup failed - continuing with mute.", flush=True)
            except Exception as e:
                print(f"WARNING: Audio backup error ({e}) - continuing with mute.", flush=True)

        # Determine progress ranges cleanly so the bar NEVER jumps backwards
        verify_enabled = bool(cfg.get("enable_verification", True)) and not bool(version_tracks)
        if mode == "mute":
            remux_range = (5, 70) if verify_enabled else (5, 98)
            verify_range = (72, 96)
        else:
            remux_range = (75, 88) if verify_enabled else (75, 98)
            verify_range = (89, 98)

        # ── Step 3: Mute & Remux ───────────────────────────────────────────
        print("[STEP] 3", flush=True)
        print("--- Step 3: Muting and Remuxing ---", flush=True)
        print(f"[PROGRESS] {remux_range[0]}", flush=True)

        success = apply_censor(
            target_movie,
            temp_json,
            final_output,
            total_duration,
            False,
            custom_words,
            custom_mutes,
            audio_track_index=audio_track_index,
            version_tracks=version_tracks,
            pre_probed_tracks=_probe_tracks,
            pre_probed_media=media_info,
            progress_range=remux_range,
            edition=edition,
        )
        if engine_shared.is_cancelled() or not success:
            if not engine_shared.is_cancelled():
                print("ERROR: Muting step failed. Aborting.", flush=True)
            return False

        # ── Step 4: Verification ───────────────────────────────────────────
        print("[STEP] 4", flush=True)
        if version_tracks:
            print("--- Step 4: Verification skipped (multi-version audio tracks) ---", flush=True)
        elif verify_enabled:
            print("--- Step 4: Verification Safety Check ---", flush=True)
            print(f"[PROGRESS] {verify_range[0]}", flush=True)
            temp_wav_check = os.path.join(work_dir, "temp_audio_check.wav")
            temp_json_check = os.path.join(work_dir, "temp_timestamps_check.json")

            # Output audio index: 0 if other tracks were stripped, else audio_track_index
            keep_other = bool(cfg.get("keep_other_audio_tracks", True))
            out_tracks = engine_shared.probe_audio_tracks(final_output)
            check_stream_idx = audio_track_index if (keep_other and audio_track_index < len(out_tracks)) else 0

            check_isolate_center = False
            if (
                bool(cfg.get("center_only_mute", False))
                and not bool(cfg.get("vocal_only_mute", False))
                and out_tracks
                and check_stream_idx < len(out_tracks)
            ):
                check_isolate_center = step3_mute.track_has_center_channel(out_tracks[check_stream_idx])

            # Fast clip-only verification (~3-5s instead of re-transcribing entire 2-hour movie!)
            allowlist_enabled = bool(cfg.get("allowlist_enabled", True))
            allowlist_phrases = (
                cfg.get("allowlist_phrases", engine_shared.DEFAULT_ALLOWLIST_PHRASES)
                if allowlist_enabled
                else []
            )
            verify_regions = []
            if custom_mutes is not None:
                verify_regions = step3_mute.normalize_custom_mutes(custom_mutes)
            elif _json_file_is_valid(temp_json):
                try:
                    with open(temp_json, "r", encoding="utf-8") as _vf:
                        _vraw = json.load(_vf)
                    _vwords = _vraw.get("words", []) if isinstance(_vraw, dict) else _vraw
                    _vtargets = custom_words if custom_words else cfg.get("filter_words", [])
                    verify_regions = step3_mute.hunt_target_words(
                        _vwords,
                        _vtargets,
                        cfg.get("start_padding", 0.15),
                        cfg.get("end_padding", 0.3),
                        fuzzy_matching=cfg.get("fuzzy_matching", True),
                        fuzzy_threshold=cfg.get("fuzzy_threshold", 0.82),
                        allowlist_phrases=allowlist_phrases,
                        emit_logs=False,
                    )
                except Exception:
                    verify_regions = []

            extract_success = False
            if verify_regions:
                clip_ok, n_clips, clip_sec = _extract_verification_clips_wav(
                    final_output,
                    temp_wav_check,
                    verify_regions,
                    stream_index=check_stream_idx,
                    isolate_center=check_isolate_center,
                    total_duration=total_duration,
                )
                if clip_ok:
                    print(
                        f"INFO: Fast clip-only verification extracted {n_clips} mute window(s) "
                        f"({clip_sec:.1f}s total vs {total_duration:.0f}s full movie).",
                        flush=True,
                    )
                    extract_success = True

            if not extract_success and not engine_shared.is_cancelled():
                extract_success = extract_audio(
                    final_output,
                    temp_wav_check,
                    stream_index=check_stream_idx,
                    isolate_center=check_isolate_center,
                )
            verify_ok = False
            if not extract_success or engine_shared.is_cancelled():
                if not engine_shared.is_cancelled():
                    print("ERROR: Verification audio extraction failed. Skipping safety check.", flush=True)
            else:
                verify_ok, v_rc = run_transcription(
                    temp_wav_check,
                    temp_json_check,
                    device="cuda",
                    whisper_model=whisper_model,
                    progress_range=verify_range,
                )
                if not verify_ok and not engine_shared.is_cancelled() and v_rc != engine_shared.EXIT_HOST_OOM:
                    verify_ok, _ = run_transcription(
                        temp_wav_check,
                        temp_json_check,
                        device="cpu",
                        whisper_model=whisper_model,
                        progress_range=verify_range,
                    )

            if verify_ok and not engine_shared.is_cancelled() and _json_file_is_valid(temp_json_check):
                try:
                    with open(temp_json_check, "r", encoding="utf-8") as f:
                        check_raw = json.load(f)
                    check_data = check_raw.get("words", []) if isinstance(check_raw, dict) else check_raw

                    raw_target_words = custom_words if custom_words else cfg.get("filter_words", [])
                    target_mappings = engine_shared.expand_target_phrases(raw_target_words, preserve_mapping=False)
                    exact_by_len = {}
                    for phrase in target_mappings:
                        exact_by_len.setdefault(len(phrase), set()).add(tuple(phrase))
                    sorted_lengths = sorted(exact_by_len.keys(), reverse=True)

                    cleaned_check = [engine_shared.clean_token(w.get("word", "")) for w in check_data]
                    allowlist_enabled = bool(cfg.get("allowlist_enabled", True))
                    allowlist_phrases = (
                        cfg.get("allowlist_phrases", engine_shared.DEFAULT_ALLOWLIST_PHRASES)
                        if allowlist_enabled
                        else []
                    )
                    protected_idx = step3_mute._build_protected_allowlist_indices(cleaned_check, allowlist_phrases)
                    leaked_count = 0
                    i = 0
                    n_chk = len(cleaned_check)
                    while i < n_chk:
                        if i in protected_idx:
                            i += 1
                            continue
                        matched = False
                        for plen in sorted_lengths:
                            if (
                                i + plen <= n_chk
                                and not any(k in protected_idx for k in range(i, i + plen))
                                and tuple(cleaned_check[i : i + plen]) in exact_by_len[plen]
                            ):
                                leaked_count += 1
                                i += plen
                                matched = True
                                break
                        if not matched:
                            i += 1

                    if leaked_count > 0:
                        print(f"[PROMPT_REDO] {leaked_count}", flush=True)
                        success = apply_censor(
                            target_movie,
                            temp_json,
                            final_output,
                            total_duration,
                            True,
                            custom_words,
                            custom_mutes,
                            audio_track_index=audio_track_index,
                            pre_probed_tracks=_probe_tracks,
                            pre_probed_media=media_info,
                            progress_range=(verify_range[1], 99),
                            edition=edition,
                        )
                        if not success:
                            print("ERROR: Verification redo failed. Aborting.", flush=True)
                            return False
                except Exception as e:
                    print(f"Verification failed silently: {e}", flush=True)

        if engine_shared.is_cancelled():
            return False

        # ── Log Generation ─────────────────────────────────────────────────
        try:
            log_dir = engine_shared.get_logs_dir()
            timestamp_str = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            movie_base = re.sub(r"[^\w\-_]", "_", os.path.splitext(os.path.basename(target_movie))[0])
            log_format = (cfg.get("log_format") or "txt").lower()
            if log_format not in ("txt", "json"):
                log_format = "txt"

            counts = get_word_counts(temp_json, settings_path) if os.path.exists(temp_json) else {}
            # Filter counts to active words if custom_words was provided
            if custom_words:
                active_set = {w.lower().strip() for w in custom_words if w}
                display_counts = {k: v for k, v in counts.items() if k in active_set and v > 0}
            else:
                display_counts = {k: v for k, v in counts.items() if v > 0}
            total_mutes = sum(display_counts.values())

            log_filename = f"{movie_base}_{timestamp_str}.{log_format}"
            log_filepath = os.path.join(log_dir, log_filename)

            if log_format == "json":
                log_data = {
                    "movie": target_movie,
                    "output_file": final_output,
                    "timestamp": timestamp_str,
                    "duration_seconds": total_duration,
                    "original_size_mb": original_size,
                    "whisper_model": whisper_model,
                    "edition": edition,
                    "total_mutes": total_mutes,
                    "word_counts": display_counts,
                }
                with open(log_filepath, "w", encoding="utf-8") as f:
                    json.dump(log_data, f, indent=4)
            else:
                with open(log_filepath, "w", encoding="utf-8") as f:
                    f.write("MovieMuter Process Log\n")
                    f.write("======================\n")
                    f.write(f"Date/Time       : {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                    f.write(f"Input Movie     : {target_movie}\n")
                    f.write(f"Output File     : {final_output}\n")
                    f.write(f"Duration (sec)  : {total_duration}\n")
                    f.write(f"Original Size   : {original_size} MB\n")
                    f.write(f"Whisper Model   : {whisper_model}\n")
                    f.write(f"Total Mutes     : {total_mutes}\n\n")
                    f.write("Muted Word Counts:\n")
                    if display_counts:
                        for word, count in sorted(display_counts.items()):
                            f.write(f"  - {word}: {count}\n")
                    else:
                        f.write("  None\n")
            print(f"INFO: Saved movie log to {log_filepath}", flush=True)
        except Exception as e:
            print(f"DEBUG: Failed to save movie log: {e}", flush=True)

        # Optional Plex / Jellyfin library refresh
        engine_shared.trigger_media_server_refresh(cfg)

        print("[PROGRESS] 100", flush=True)
        print(f"Success! Movie is ready at {final_output}", flush=True)
        return True
    finally:
        print("Cleaning up temporary files...", flush=True)
        shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        process_movie(sys.argv[1])
    else:
        print("Usage: main_muter.py <movie_path>")
