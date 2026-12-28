import gc
import hashlib
import inspect
import json
import os
import re
import sys

# Suppress HF warnings
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

try:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except (OSError, AttributeError, ValueError):
    pass

import engine_shared

engine_shared.inject_cuda_dlls()

import subtitle_generator


def transcribe_and_generate_subtitles(
    audio_path,
    output_sub_path,
    device="cuda",
    model_name="medium",
    language="ko",
    task="translate",
    suppress_music=True,
    smart_padding=True,
    max_end_padding=1.2,
    initial_prompt=None,
    format_type="srt",
    force_transcribe=False,
    vad_threshold=0.45,
    no_speech_threshold=0.60,
    vad_filter=True,
    source_video_path=None,
):
    """Subprocess execution target for subtitle generation.
    - task='translate': Translates foreign language audio directly to English subtitles.
    - task='transcribe': Generates subtitles in the native spoken language.
    - suppress_music: Filters out background music / noise segments.
    - smart_padding: Extends reading time without overlapping the next dialogue line.
    """
    # Always resolve lang before cache branch (prevents UnboundLocalError on cache hit)
    lang = None if language in ("auto", "", None) else language
    detected_lang = lang

    # ── Transcription cache ───────────────────────────────────────────────
    # Fingerprint the stable source_video_path (not freshly extracted temp WAV!)
    fingerprint_target = source_video_path if (source_video_path and os.path.exists(source_video_path)) else audio_path
    vad_params = dict(
        threshold=vad_threshold,
        min_speech_duration_ms=250,
        max_speech_duration_s=30,
        min_silence_duration_ms=500,
        speech_pad_ms=400,
    )
    vad_sig = f"{vad_params['threshold']}|{no_speech_threshold}|{vad_filter}"
    vad_hash = hashlib.sha1(
        (json.dumps(vad_params, sort_keys=True) + vad_sig).encode("utf-8", "ignore"),
        usedforsecurity=False,
    ).hexdigest()[:12]
    cache_path = subtitle_generator.get_transcription_cache_path(
        fingerprint_target, model_name, lang or "auto", task, initial_prompt, vad_hash
    )

    source_segments = None
    total_duration = 1.0

    if not force_transcribe:
        cached = subtitle_generator.load_cached_transcription(cache_path)
        if cached:
            source_segments = cached["segments"]
            total_duration = cached.get("duration") or 1.0
            detected_lang = cached.get("detected_language") or detected_lang
            print("Using cached transcription — skipping Whisper model load.", flush=True)

    model = None
    if source_segments is None:
        # K-Drama / general default context prompt if none specified
        if not initial_prompt:
            if lang == "ko" and task == "translate":
                initial_prompt = "Subtitles for Korean dialogue and conversations in natural English."
            elif lang == "ko":
                initial_prompt = "한국어 대화 및 드라마 자막."

        # Try requested device (with smart CUDA compute-type fallback + chunked STFT),
        # then fall back to CPU once if CUDA fails.
        devices_to_try = [device] if (device or "cpu").lower() == "cpu" else [device, "cpu"]
        audio_input = engine_shared.load_wav_16k_mono_float32(audio_path)
        if audio_input is None:
            audio_input = audio_path

        last_error = None
        for cur_dev in devices_to_try:
            try:
                model, actual_dev, _ = engine_shared.create_whisper_model(model_name, device=cur_dev)

                # Use BatchedInferencePipeline on CUDA when VAD is enabled (~4x faster!)
                runner = model
                use_batched = False
                if actual_dev == "cuda" and vad_filter:
                    try:
                        from faster_whisper import BatchedInferencePipeline
                        runner = BatchedInferencePipeline(model=model)
                        use_batched = True
                    except Exception:
                        runner = model
                        use_batched = False

                mode_note = " (GPU batched x16)" if use_batched else ""
                print(
                    f"Generating subtitles [Device={actual_dev.upper()}{mode_note}, Language={language or 'Auto'}, "
                    f"Task={task}, Format={format_type}]...",
                    flush=True,
                )

                supported_params = set(inspect.signature(runner.transcribe).parameters.keys())
                candidate_kwargs = {
                    "beam_size": 5,
                    "word_timestamps": True,
                    "vad_filter": vad_filter,
                    "vad_parameters": vad_params,
                    "language": lang,
                    "task": task,
                    "initial_prompt": initial_prompt,
                    "repetition_penalty": 1.1,
                    "no_speech_threshold": no_speech_threshold,
                    "temperature": [0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
                    "compression_ratio_threshold": 2.4,
                    "log_prob_threshold": -1.0,
                    "condition_on_previous_text": True,
                }
                if use_batched:
                    candidate_kwargs["batch_size"] = 16
                transcribe_kwargs = {k: v for k, v in candidate_kwargs.items() if k in supported_params}

                segments_gen, info = runner.transcribe(audio_input, **transcribe_kwargs)

                total_duration = info.duration if (info and info.duration) else 1.0
                if info and getattr(info, "language", None) and not detected_lang:
                    detected_lang = info.language

                source_segments = []
                _seg_count = 0
                _last_pct = -1
                _last_emit_pct = -1
                for seg in segments_gen:
                    text = (seg.text or "").strip()
                    if not text:
                        continue
                    words = [
                        {"word": w.word, "start": w.start, "end": w.end}
                        for w in (getattr(seg, "words", None) or [])
                    ]
                    source_segments.append({
                        "start": seg.start,
                        "end": seg.end,
                        "text": text,
                        "words": words,
                    })
                    _seg_count += 1
                    progress_val = min(99, max(0, int((seg.end / total_duration) * 100)))
                    if progress_val != _last_emit_pct:
                        _last_emit_pct = progress_val
                        print(f"[SUB_PROGRESS] {progress_val}", flush=True)
                    if progress_val // 10 > _last_pct // 10:
                        _last_pct = progress_val
                        print(f"Transcribing... {progress_val}% ({_seg_count} segments)", flush=True)

                last_error = None
                break
            except Exception as e:
                last_error = e
                print(f"WARNING: Subtitle transcription error on {cur_dev}: {e}", flush=True)
                source_segments = None
                try:
                    if model is not None:
                        del model
                        model = None
                except (NameError, RuntimeError):
                    pass
                gc.collect()

        if source_segments is None:
            print(f"ERROR: Subtitle transcription failed: {last_error}", flush=True)
            return False

        subtitle_generator.save_cached_transcription(
            cache_path, total_duration, source_segments, detected_language=detected_lang
        )
        print(f"Cached transcription ({len(source_segments)} segments) for future runs.", flush=True)

    # ── Build final cues (music suppression applied here, post-cache) ──────
    raw_segments = []
    print(f"Audio duration: {total_duration:.1f}s. Processing segments...", flush=True)

    for seg in source_segments:
        text = (seg.get("text") or "").strip()
        if not text:
            continue

        if suppress_music and subtitle_generator.is_music_or_noise(text):
            continue

        words = seg.get("words") or []
        if words:
            cues = _build_cues_from_words(words, max_chars=84, max_duration=6.5)
        else:
            cues = [{"start": seg["start"], "end": seg["end"], "text": text}]

        for c in cues:
            if not c["text"].strip():
                continue
            raw_segments.append(c)

    print("[SUB_PROGRESS] 100", flush=True)
    print(f"Transcribed {len(raw_segments)} dialogue segments. Applying smart timing & reading padding...", flush=True)

    target_lang = "en" if task == "translate" else (detected_lang or lang or "en")
    refined_segments = subtitle_generator.apply_smart_reading_padding(
        raw_segments,
        min_gap_between_subs=0.08,
        max_end_padding=max_end_padding,
        language=target_lang,
        auto_padding=smart_padding,
    )

    # Write atomically via .tmp so a crash never leaves a half-written/stale subtitle
    fmt = format_type.lower()
    tmp_sub_path = output_sub_path + ".tmp"
    if fmt == "vtt":
        subtitle_generator.export_to_vtt(refined_segments, tmp_sub_path)
    elif fmt == "ass":
        subtitle_generator.export_to_ass(refined_segments, tmp_sub_path)
    else:
        subtitle_generator.export_to_srt(refined_segments, tmp_sub_path)
    os.replace(tmp_sub_path, output_sub_path)

    print(f"SUCCESS: Subtitles generated and saved to: {output_sub_path}", flush=True)

    try:
        if model is not None:
            del model
        gc.collect()
    except (NameError, RuntimeError):
        pass
    return True


def _w_word(w):
    return w.get("word") if isinstance(w, dict) else w.word


def _w_start(w):
    return w.get("start") if isinstance(w, dict) else w.start


def _w_end(w):
    return w.get("end") if isinstance(w, dict) else w.end


_ABBREV_RE = re.compile(r"(?:^|\s)(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|vs|etc|e\.g|i\.e|U\.S|U\.K)\.$", re.IGNORECASE)


def _join_whisper_tokens(word_list):
    """Join faster-whisper word tokens without corrupting CJK or English contractions.

    faster-whisper tokens already carry leading whitespace where spaces belong
    (e.g. [" don", "'t", " stop"] or ["こん", "にち", "は"]). Concatenating
    directly preserves both English contractions and CJK scripts cleanly.
    """
    raw = "".join((_w_word(w) or "") for w in word_list)
    txt = re.sub(r"[ \t]+", " ", raw).strip()
    # Clean any stray space before Western punctuation
    txt = re.sub(r"\s+([,.!?;:])", r"\1", txt)
    return txt


def _build_cues_from_words(words, max_chars=84, max_duration=6.5, max_pause_gap=1.0):
    """Split a Whisper segment's word list into readable, in-sync subtitle cues.

    Flushes BEFORE appending a word that would overshoot max_chars, max_duration,
    or bridge a long silence gap (> max_pause_gap), and flushes after true sentence
    boundaries (ignoring common abbreviations like Dr. / Mr. / U.S.).
    """
    cues = []
    cur_words = []
    cur_start = None
    cur_end = None
    cur_len = 0
    sentence_end = ".!?。！？…"

    def flush():
        nonlocal cur_words, cur_start, cur_end, cur_len
        if not cur_words:
            return
        txt = _join_whisper_tokens(cur_words)
        if txt:
            cues.append({"start": cur_start, "end": cur_end, "text": txt})
        cur_words = []
        cur_start = None
        cur_end = None
        cur_len = 0

    for w in words:
        raw_tok = _w_word(w)
        if raw_tok is None or not raw_tok.strip():
            continue
        w_start = _w_start(w)
        w_end = _w_end(w)
        tok_len = len(raw_tok)

        # Flush before appending if there's a long silence gap or adding this word overshoots limits
        if cur_words:
            gap = (w_start - cur_end) if (w_start is not None and cur_end is not None) else 0.0
            projected_span = (w_end - cur_start) if (w_end is not None and cur_start is not None) else 0.0
            if gap > max_pause_gap or (cur_len + tok_len > max_chars) or (projected_span > max_duration):
                flush()

        if cur_start is None:
            cur_start = w_start
        cur_words.append(w)
        cur_end = w_end
        cur_len += tok_len

        stripped_tok = raw_tok.strip()
        last_char = stripped_tok[-1:] if stripped_tok else ""
        if last_char in sentence_end:
            # Don't split mid-sentence on abbreviations like "Dr." or "U.S."
            if last_char == "." and _ABBREV_RE.search(_join_whisper_tokens(cur_words)):
                continue
            flush()

    flush()
    return cues


if __name__ == "__main__":
    if len(sys.argv) <= 1:
        print("Usage: subtitle_worker.py <config_json_path>", flush=True)
        sys.exit(1)

    cfg_path = sys.argv[1]
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    success = transcribe_and_generate_subtitles(
        audio_path=cfg["audio_path"],
        output_sub_path=cfg["output_sub_path"],
        device=cfg.get("device", "cuda"),
        model_name=cfg.get("model_name", "medium"),
        language=cfg.get("language", "ko"),
        task=cfg.get("task", "translate"),
        suppress_music=cfg.get("suppress_music", True),
        smart_padding=cfg.get("smart_padding", True),
        max_end_padding=float(cfg.get("max_end_padding", 1.2)),
        initial_prompt=cfg.get("initial_prompt"),
        format_type=cfg.get("format_type", "srt"),
        force_transcribe=cfg.get("force_transcribe", False),
        vad_threshold=float(cfg.get("vad_threshold", 0.45)),
        no_speech_threshold=float(cfg.get("no_speech_threshold", 0.60)),
        vad_filter=cfg.get("vad_filter", True),
        source_video_path=cfg.get("source_video_path"),
    )
    try:
        sys.stdout.flush()
        sys.stderr.flush()
    except (OSError, ValueError):
        pass
    if success:
        os._exit(0)
    sys.exit(1)
