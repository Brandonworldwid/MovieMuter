import gc
import inspect
import json
import math
import os
import sys
import time

# Suppress Hugging Face Hub symlink warnings on Windows
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

try:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import engine_shared


def inject_dlls():
    """Backward-compatible wrapper around engine_shared.inject_cuda_dlls()."""
    engine_shared.inject_cuda_dlls()


inject_dlls()


def _is_cuda_related_error(exc):
    msg = str(exc).lower()
    cuda_tokens = (
        "cuda", "cublas", "cudnn", "curand", "cusolver", "ctranslate2",
        "driver", "gpu", "device", "dll", "library", "out of memory",
        "float16", "compute type",
    )
    return any(tok in msg for tok in cuda_tokens)


def _fmt_mmss(sec):
    sec = max(0, int(sec or 0))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h}h {m:02d}m {s:02d}s" if h else f"{m}m {s:02d}s"


# Innocent homophones / short words that should NEVER be pushed as Whisper hotwords
# (hotword-biasing them causes Whisper to mis-transcribe "got"->"god", "not"->"nut", "come"->"cum").
_HOTWORD_SKIP = {
    "god", "comes", "come", "nut", "nutted", "nutting", "cum", "cums", "cummed", "cumming",
    "ass", "hell", "sex", "dick", "cock", "piss", "damn", "christ", "jesus",
}


def transcribe_audio(audio_path, output_json_path, device="cuda", model_name="base.en", extraction_mode=None):
    """Transcribes audio using Whisper on the requested device.

    Uses BatchedInferencePipeline on CUDA (4x faster — ~4-5 min for a 1h50m movie on
    large-v3), chunked STFT feature extraction (<10 MB scratch RAM), smart CUDA compute
    fallback, real live progress logging, and atomic JSON save before CUDA teardown.
    """
    try:
        model, actual_device, _ = engine_shared.create_whisper_model(model_name, device=device)
    except MemoryError as e:
        print(f"ERROR: Host out of memory loading model: {e}", flush=True)
        return engine_shared.EXIT_HOST_OOM
    except Exception as e:
        print(f"ERROR: Failed to load Whisper model on {device}: {e}", flush=True)
        if device.lower() == "cuda":
            return engine_shared.EXIT_CUDA_ERROR
        return 1

    print(f"Analyzing {audio_path} for exact word timestamps...", flush=True)

    # --- Load transcription enhancement settings ---
    lang_setting = "en"
    hotwords_str = None
    initial_prompt = None
    speech_capture_mode = "balanced"
    is_turbo_or_small = any(
        k in (model_name or "").lower() for k in ("turbo", "tiny", "base", "small")
    )
    try:
        settings_path = engine_shared.get_settings_path()
        with open(settings_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        filter_words = cfg.get("filter_words", [])
        initial_prompt = cfg.get("initial_prompt", "") or None
        lang_setting = cfg.get("language", "en")
        speech_capture_mode = (cfg.get("speech_capture_mode") or "balanced").strip().lower()
        if cfg.get("disable_vad", False):
            speech_capture_mode = "max_capture"
        # Only pass filtered profanity hotwords to full-decoder models (large-v3/large-v2/medium);
        # turbo (4-layer decoder) and smaller models over-bias similar-sounding innocent words!
        if filter_words and not is_turbo_or_small:
            safe_hw = [
                w.strip() for w in filter_words
                if w and w.strip().lower() not in _HOTWORD_SKIP and len(w.strip()) >= 4
            ][:24]
            if safe_hw:
                hotwords_str = ", ".join(safe_hw)
                print(f"Hotwords active ({len(safe_hw)} filtered terms)", flush=True)
        elif filter_words and is_turbo_or_small:
            print("INFO: Skipping hotword biasing for turbo/compact model to avoid false sound-alike matches.", flush=True)
        if initial_prompt:
            print(f"Initial prompt: {initial_prompt}", flush=True)
    except Exception as e:
        print(f"DEBUG: Could not load transcription settings: {e}", flush=True)

    if lang_setting == "auto":
        language = None
    elif model_name.endswith(".en"):
        language = "en"
    else:
        language = lang_setting or None

    # Speech capture mode -> Silero VAD sensitivity + no_speech_threshold.
    # Even Maximum Capture uses ultra-low Silero VAD (0.08) so BatchedInferencePipeline
    # splits at natural dips (never chopping mid-word) and runs 16x parallel on GPU without
    # hitting faster-whisper's notorious 1-second hallucination seek-loop hang on music/silence.
    if speech_capture_mode == "max_capture":
        vad_filter = True
        no_speech_threshold = 0.85
        vad_params = dict(
            threshold=0.08,
            min_speech_duration_ms=80,
            max_speech_duration_s=30,
            min_silence_duration_ms=250,
            speech_pad_ms=600,
        )
        print("Speech Capture: Maximum Capture (ultra-low VAD=0.08 — speech over loud music)", flush=True)
    elif speech_capture_mode == "sensitive":
        vad_filter = True
        no_speech_threshold = 0.75
        vad_params = dict(
            threshold=0.20,
            min_speech_duration_ms=100,
            max_speech_duration_s=30,
            min_silence_duration_ms=350,
            speech_pad_ms=500,
        )
        print("Speech Capture: Sensitive (VAD threshold=0.20)", flush=True)
    else:
        vad_filter = True
        no_speech_threshold = 0.60
        vad_params = dict(
            threshold=0.35,
            min_speech_duration_ms=200,
            max_speech_duration_s=30,
            min_silence_duration_ms=500,
            speech_pad_ms=400,
        )
        print("Speech Capture: Balanced (VAD threshold=0.35)", flush=True)

    # Fast direct WAV load avoids PyAV decode_audio overhead & extra memory buffering
    audio_input = engine_shared.load_wav_16k_mono_float32(audio_path)
    if audio_input is None:
        audio_input = audio_path

    # Disable condition_on_previous_text when capture is max or audio is HTDemucs vocal-isolated
    # to eliminate Whisper repetition/skipping drift across silent or musical sections.
    use_prev_text = not (
        speech_capture_mode == "max_capture"
        or (extraction_mode and "vocals" in extraction_mode)
    )

    # Prefer BatchedInferencePipeline on CUDA for ~4x GPU speedup (auto-fallback on VRAM OOM)
    BatchedPipeline = None
    if actual_device == "cuda":
        try:
            from faster_whisper import BatchedInferencePipeline
            BatchedPipeline = BatchedPipeline or BatchedInferencePipeline
        except Exception:
            BatchedPipeline = None

    def _run_pass(use_batched, batch_size):
        runner = BatchedPipeline(model=model) if (use_batched and BatchedPipeline is not None) else model
        supported_params = set(inspect.signature(runner.transcribe).parameters.keys())
        candidate_kwargs = {
            "beam_size": 5,
            "word_timestamps": True,
            "vad_filter": vad_filter,
            "vad_parameters": vad_params,
            "language": language,
            "initial_prompt": initial_prompt,
            "hotwords": hotwords_str,
            "no_speech_threshold": no_speech_threshold,
            "condition_on_previous_text": use_prev_text,
        }
        if use_batched and BatchedPipeline is not None:
            candidate_kwargs["batch_size"] = int(batch_size)
            print(f"Transcribing audio with {model_name} on CUDA (GPU batched x{batch_size})...", flush=True)
        else:
            print(f"Transcribing audio with {model_name} on {actual_device.upper()}...", flush=True)

        transcribe_kwargs = {k: v for k, v in candidate_kwargs.items() if k in supported_params}
        segments, info = runner.transcribe(audio_input, **transcribe_kwargs)

        t_start = time.time()
        words_data = []
        total_duration = max(1.0, float(info.duration)) if (info and getattr(info, "duration", None)) else 1.0
        last_pct = -1
        last_log_decile = -1
        last_log_time = t_start

        for segment in segments:
            for word in (getattr(segment, "words", None) or []):
                w_start = getattr(word, "start", None)
                w_end = getattr(word, "end", None)
                if w_start is None or w_end is None:
                    continue
                try:
                    sf = float(w_start)
                    ef = float(w_end)
                except (TypeError, ValueError):
                    continue
                if not (math.isfinite(sf) and math.isfinite(ef)):
                    continue
                entry = {
                    "word": (word.word or "").strip().lower(),
                    "start": sf,
                    "end": ef,
                }
                w_prob = getattr(word, "probability", None)
                if w_prob is not None:
                    try:
                        pf = float(w_prob)
                        if math.isfinite(pf):
                            entry["prob"] = round(max(0.0, min(1.0, pf)), 3)
                    except (TypeError, ValueError):
                        pass
                words_data.append(entry)
            seg_end = float(getattr(segment, "end", 0.0) or 0.0)
            frac = max(0.0, min(1.0, seg_end / total_duration))
            pct = min(75, max(15, 15 + int(frac * 60)))
            if pct != last_pct:
                last_pct = pct
                print(f"[PROGRESS] {pct}", flush=True)

            # Emit real visible progress lines so the log box is never silent!
            real_pct = int(frac * 100)
            now = time.time()
            decile = real_pct // 10
            if decile > last_log_decile or (now - last_log_time) >= 20.0:
                last_log_decile = max(last_log_decile, decile)
                last_log_time = now
                elapsed = now - t_start
                eta_str = ""
                if frac >= 0.03 and elapsed >= 2.0:
                    rem = elapsed * (1.0 - frac) / frac
                    eta_str = f", ~{_fmt_mmss(rem)} left"
                print(
                    f"Whisper progress: {real_pct}% ({_fmt_mmss(seg_end)} / {_fmt_mmss(total_duration)} | "
                    f"{len(words_data)} words | {_fmt_mmss(elapsed)} elapsed{eta_str})",
                    flush=True,
                )

        elapsed_total = time.time() - t_start
        print(
            f"Transcription finished in {_fmt_mmss(elapsed_total)}! Saving timeline ({len(words_data)} words)...",
            flush=True,
        )
        return words_data

    # Build execution ladder: CUDA batched x16 -> x8 -> x4 -> unbatched (on VRAM OOM only)
    plans = [(True, 16), (True, 8), (True, 4), (False, 1)] if (actual_device == "cuda" and BatchedPipeline is not None) else [(False, 1)]
    words_data = None
    last_exc = None
    for use_b, bs in plans:
        try:
            words_data = _run_pass(use_b, bs)
            last_exc = None
            break
        except MemoryError as e:
            print(f"ERROR: Host out of memory during transcription: {e}", flush=True)
            return engine_shared.EXIT_HOST_OOM
        except Exception as e:
            last_exc = e
            msg = str(e).lower()
            if use_b and any(tok in msg for tok in ("out of memory", "oom", "alloc", "clip_timestamps")):
                print(f"INFO: GPU batch_size={bs} unavailable ({e}); retrying with smaller batch...", flush=True)
                gc.collect()
                continue
            break

    if last_exc is not None or words_data is None:
        print(f"ERROR: Transcription failed on {actual_device.upper()}: {last_exc}", flush=True)
        if actual_device == "cuda" and _is_cuda_related_error(last_exc):
            return engine_shared.EXIT_CUDA_ERROR
        if actual_device == "cuda":
            return engine_shared.EXIT_CUDA_ERROR
        return 1

    # CRITICAL: Save and fsync the transcript JSON *BEFORE* releasing/destroying the
    # CTranslate2 CUDA model! On long movies, CTranslate2's C++ CUDA destructor can
    # abort with 0xC0000409 during teardown; saving first guarantees zero lost work.
    output_data = {
        "whisper_model": model_name,
        "words": words_data,
    }
    if extraction_mode:
        output_data["extraction"] = extraction_mode

    out_dir = os.path.dirname(os.path.abspath(output_json_path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    tmp_path = output_json_path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=2)
        f.flush()
        try:
            os.fsync(f.fileno())
        except Exception:
            pass
    os.replace(tmp_path, output_json_path)

    print(f"Success! Saved {len(words_data)} timestamped words to {output_json_path}", flush=True)

    # Best-effort cleanup when called in-process (standalone __main__ uses os._exit(0)
    # on CUDA success so CTranslate2 atexit teardown never crashes the worker process).
    if actual_device != "cuda":
        try:
            del model
            gc.collect()
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--download-model":
        import model_manager
        _dl_code = model_manager.download_model_worker(
            sys.argv[2],
            sys.argv[3] if len(sys.argv) > 3 and sys.argv[3] else None,
        )
        try:
            sys.stdout.flush()
            sys.stderr.flush()
        except Exception:
            pass
        sys.exit(_dl_code)

    if len(sys.argv) >= 2 and sys.argv[1] == "--benchmark":
        import model_manager
        _bm_code = model_manager.run_benchmark_worker()
        try:
            sys.stdout.flush()
            sys.stderr.flush()
        except Exception:
            pass
        if _bm_code == 0:
            os._exit(0)
        sys.exit(_bm_code)

    if len(sys.argv) >= 3 and sys.argv[1] == "--translate-nllb":
        import nllb_translator
        _tr_code = nllb_translator.run_cli_worker(sys.argv[2])
        try:
            sys.stdout.flush()
            sys.stderr.flush()
        except Exception:
            pass
        if _tr_code == 0:
            os._exit(0)
        sys.exit(_tr_code)

    if len(sys.argv) >= 3 and sys.argv[1] == "--scene-guard":
        import scene_guard_worker
        _sg_code = scene_guard_worker.run_cli_worker(sys.argv[2])
        try:
            sys.stdout.flush()
            sys.stderr.flush()
        except (OSError, ValueError):
            pass
        if _sg_code == 0:
            os._exit(0)
        sys.exit(_sg_code)

    # Called as a subprocess:
    # python step2_transcribe.py <audio_path> <output_json> [device] [model_name] [extraction_mode]
    _audio = sys.argv[1] if len(sys.argv) > 1 else "temp_audio.wav"
    _json = sys.argv[2] if len(sys.argv) > 2 else "temp_timestamps.json"
    _device = sys.argv[3] if len(sys.argv) > 3 else "cuda"
    _model = sys.argv[4] if len(sys.argv) > 4 else "base.en"
    _ext_mode = sys.argv[5] if len(sys.argv) > 5 else None
    code = transcribe_audio(_audio, _json, _device, _model, extraction_mode=_ext_mode)
    try:
        sys.stdout.flush()
        sys.stderr.flush()
    except Exception:
        pass
    if code == 0:
        # Bypass CTranslate2/CUDA C++ atexit teardown crash (0xC0000409) on Windows
        os._exit(0)
    sys.exit(code)
