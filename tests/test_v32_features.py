"""Comprehensive v3.2.0 feature & regression test suite.

Run locally (includes CUDA HTDemucs streaming + multi-version 5.1 DSP tests):
    python tests/test_v32_features.py

Run in CI (skips local HTDemucs cache / CUDA GPU tests):
    python tests/test_v32_features.py --ci
"""
import os
import shutil
import subprocess
import sys
import tempfile
import wave

os.environ["QT_QPA_PLATFORM"] = "offscreen"
_ISO_APPDATA = tempfile.mkdtemp(prefix="mm_v32_test_")
os.environ["LOCALAPPDATA"] = _ISO_APPDATA

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np

import engine_shared
import step3_mute
import subtitle_aligner
import watch_folder
import update_checker
import smart_renamer

CI_MODE = "--ci" in sys.argv
PASS = 0
FAIL = 0


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"PASS: {name}")
    else:
        FAIL += 1
        print(f"FAIL: {name}" + (f" ({detail})" if detail else ""))


tmp_work = tempfile.mkdtemp(prefix="mm_v32_work_")

try:
    # ── 1. Per-file automatic audio track selection ─────────────────────────
    tracks_hindi_first = [
        {"audio_index": 0, "lang_code": "hin", "is_default": True},
        {"audio_index": 1, "lang_code": "eng", "is_default": False},
    ]
    check(
        "select_best_audio_track picks English over Hindi default",
        engine_shared.select_best_audio_track(tracks_hindi_first, "en") == 1,
    )
    tracks_two_eng = [
        {"audio_index": 0, "lang_code": "en", "is_default": False},
        {"audio_index": 1, "lang_code": "eng", "is_default": True},
    ]
    check(
        "select_best_audio_track prefers default English track",
        engine_shared.select_best_audio_track(tracks_two_eng, "en") == 1,
    )
    check(
        "select_best_audio_track falls back to default on missing language",
        engine_shared.select_best_audio_track(tracks_hindi_first, "ja") == 0,
    )

    # ── 2. Context-aware allowlist phrase protection ────────────────────────
    timeline = [
        {"word": "God", "start": 1.0, "end": 1.3},
        {"word": "bless", "start": 1.35, "end": 1.7},
        {"word": "you", "start": 1.75, "end": 2.0},
        {"word": "Thank", "start": 5.0, "end": 5.3},
        {"word": "God", "start": 5.35, "end": 5.6},
        {"word": "Oh", "start": 10.0, "end": 10.2},
        {"word": "god", "start": 10.25, "end": 10.6},
        {"word": "fuck", "start": 15.0, "end": 15.4},
        {"word": "Welcome", "start": 20.0, "end": 20.4},
        {"word": "to", "start": 20.45, "end": 20.6},
        {"word": "Hell's", "start": 20.65, "end": 21.0},
        {"word": "Kitchen", "start": 21.05, "end": 21.5},
        {"word": "what", "start": 25.0, "end": 25.2},
        {"word": "the", "start": 25.25, "end": 25.4},
        {"word": "hell", "start": 25.45, "end": 25.8},
        {"word": "in", "start": 30.0, "end": 30.15},
        {"word": "the", "start": 30.2, "end": 30.35},
        {"word": "cockpit", "start": 30.4, "end": 30.9},
    ]
    mutes_allow = step3_mute.hunt_target_words(
        timeline,
        ["god", "fuck", "hell", "cock"],
        0.0,
        0.0,
        allowlist_phrases=engine_shared.DEFAULT_ALLOWLIST_PHRASES,
    )
    muted_words = [p.lower() for _, _, p in mutes_allow]
    check(
        "Allowlist skips 'god bless', 'thank god', 'hell's kitchen', 'cockpit' while catching standalone hits",
        len(mutes_allow) == 3 and "fuck" in muted_words and "god" in muted_words and "hell" in muted_words,
        f"got {mutes_allow}",
    )

    # ── 3. Hybrid Subtitle + Whisper Cross-Check ("Zero-Miss Mode") ─────────
    fake_movie = os.path.join(tmp_work, "HybridTest.mkv")
    with open(fake_movie, "wb") as f:
        f.write(b"\x00")
    sidecar_srt = os.path.join(tmp_work, "HybridTest.srt")
    with open(sidecar_srt, "w", encoding="utf-8") as f:
        f.write(
            "1\n00:00:10,000 --> 00:00:12,000\nWhat the fuck is going on?\n\n"
            "2\n00:00:25,000 --> 00:00:27,000\nThis is complete bullshit!\n\n"
            "3\n00:00:40,000 --> 00:00:42,000\nGod bless everyone here.\n"
        )
    # Whisper already caught "fuck" around 10.6s, but missed "bullshit" at 25.8s
    existing_whisper_mutes = [(10.3, 11.1, "fuck")]
    sub_extras = step3_mute._find_subtitle_fallback_mutes(
        fake_movie,
        ["fuck", "bullshit", "god"],
        existing_whisper_mutes,
        0.25,
        0.30,
        allowlist_phrases=engine_shared.DEFAULT_ALLOWLIST_PHRASES,
    )
    check(
        "Hybrid cross-check catches missed 'bullshit' and skips covered 'fuck' & allowlisted 'God bless'",
        len(sub_extras) == 1 and "bullshit" in sub_extras[0][2].lower(),
        f"got {sub_extras}",
    )

    # ── 3a. normalize_custom_mutes + smarter cross-check regressions ────────
    norm_res = step3_mute.normalize_custom_mutes([
        {"word": "late", "start": 10.0, "end": 11.0},
        (2.0, 3.0, "early"),
        {"phrase": "fallback_key", "start": -1.0, "end": 0.5},
        {"word": "bad_zero", "start": 5.0, "end": 5.0},
        {"word": "bad_rev", "start": 6.0, "end": 4.0},
        "invalid_item",
    ])
    check(
        "normalize_custom_mutes handles dicts, tuples, invalid entries, and sorts chronologically",
        norm_res == [(0.0, 0.5, "fallback_key"), (2.0, 3.0, "early"), (10.0, 11.0, "late")],
        f"got {norm_res}",
    )

    sub_movie2 = os.path.join(tmp_work, "SubCrossEdge.mkv")
    with open(sub_movie2, "wb") as f:
        f.write(b"\x00")
    with open(os.path.join(tmp_work, "SubCrossEdge.srt"), "w", encoding="utf-8") as f:
        f.write(
            "1\n00:00:12,000 --> 00:00:13,000\nJesus!\n\n"
            "2\n00:00:20,000 --> 00:00:22,000\nOh—Jesus...Christ! Fuck!\n\n"
            "3\n00:00:30,000 --> 00:00:31,000\nShit!\n"
        )
    edge_extras = step3_mute._find_subtitle_fallback_mutes(
        sub_movie2,
        ["jesus", "christ", "jesus christ", "fuck", "shit"],
        # 'fuck' 2.0s before 'Jesus!' must NOT suppress 'Jesus!',
        # while 'shit' 1.5s from 'Shit!' MUST suppress duplicate 'shit'.
        [(10.0, 10.7, "fuck"), (28.8, 29.3, "shit")],
        0.15,
        0.20,
    )
    edge_labels = [p.lower() for _, _, p in edge_extras]
    check(
        "Cross-check keeps 'Jesus!' when different word muted 2s earlier",
        any("jesus" in lbl and lbl == "jesus (sub)" for lbl in edge_labels),
        f"got {edge_extras}",
    )
    check(
        "Cross-check splits punctuation-joined cue and captures both 'jesus christ' and 'fuck'",
        any(lbl == "jesus christ (sub)" for lbl in edge_labels) and any(lbl == "fuck (sub)" for lbl in edge_labels),
        f"got {edge_extras}",
    )
    check(
        "Cross-check still suppresses duplicate same-word hit within 3.0s",
        not any("shit" in lbl for lbl in edge_labels),
        f"got {edge_extras}",
    )

    picked_sub = step3_mute._pick_text_subtitle_index(
        [
            {"codec_name": "hdmv_pgs_subtitle", "tags": {"language": "eng", "title": "English PGS"}},
            {"codec_name": "subrip", "disposition": {"forced": 1}, "tags": {"language": "eng", "title": "English [Forced]"}},
            {"codec_name": "subrip", "disposition": {"forced": 0}, "tags": {"language": "eng", "title": "English [SDH]"}},
            {"codec_name": "subrip", "disposition": {"forced": 0}, "tags": {"language": "eng", "title": "English [SRT]"}},
        ],
        lang_code="en",
    )
    check(
        "_pick_text_subtitle_index skips PGS/Forced/SDH and picks full English dialogue SRT",
        picked_sub == 3,
        f"got {picked_sub}",
    )

    # ── 3c. hunt_target_words(emit_logs=False) emits no duplicate stdout ────
    import contextlib
    import io
    _buf = io.StringIO()
    with contextlib.redirect_stdout(_buf):
        silent_hits = step3_mute.hunt_target_words(
            [
                {"word": "jesus", "start": 5.0, "end": 5.4},
                {"word": "fck", "start": 9.0, "end": 9.3},
            ],
            ["jesus", "fuck"],
            0.15,
            0.20,
            emit_logs=False,
        )
    check(
        "hunt_target_words(emit_logs=False) returns hits with zero stdout output",
        len(silent_hits) == 2 and _buf.getvalue() == "",
        f"hits={silent_hits}, stdout={_buf.getvalue()!r}",
    )

    # ── 3b. 1-Click Synced Subtitle Censoring (sidecar .srt) ────────────────
    fake_out = os.path.join(tmp_work, "HybridTest_CLEAN.mkv")
    step3_mute._auto_censor_subtitles_for_output(fake_movie, fake_out, ["fuck", "bullshit"])
    censored_sc = os.path.join(tmp_work, "HybridTest_CLEAN.srt")
    sc_txt = open(censored_sc, encoding="utf-8").read() if os.path.isfile(censored_sc) else ""
    check(
        "Auto-censor sidecar .srt masks profanity and writes next to clean output",
        os.path.isfile(censored_sc) and "fuck" not in sc_txt.lower() and "bullshit" not in sc_txt.lower() and "f**k" in sc_txt.lower(),
        f"content={sc_txt!r}",
    )

    # ── 4. EDL & Clean Report Markdown Export ───────────────────────────────
    edl_path, rep_path = engine_shared.export_edl_and_report(
        fake_movie,
        [(10.2, 11.1, "fuck"), (25.5, 26.8, "bullshit")],
        word_counts={"fuck": 1, "bullshit": 1},
        edition="DreamClean",
    )
    check("EDL file created with valid mute entries", bool(edl_path and os.path.isfile(edl_path)))
    if edl_path and os.path.isfile(edl_path):
        edl_lines = [l.strip() for l in open(edl_path, encoding="utf-8").read().splitlines() if l.strip()]
        check("EDL contains 2 tab-separated action-1 lines", len(edl_lines) == 2 and all(l.endswith("\t1") for l in edl_lines), str(edl_lines))
    check("CleanReport markdown created", bool(rep_path and os.path.isfile(rep_path) and "DreamClean" in open(rep_path, encoding="utf-8").read()))

    # ── 5. Subtitle Aligner RANSAC (pure offset AND PAL/NTSC speed drift) ───
    base_sentences = [
        (10.0, "Extraordinary detectives investigate mysterious footprints."),
        (65.0, "Professor Montgomery discovered ancient manuscripts."),
        (140.0, "Submarine commander navigates treacherous icebergs."),
        (220.0, "Helicopter squadron approaches volcanic archipelago."),
        (310.0, "Astronomers celebrate breakthrough telescope discovery."),
        (420.0, "Parliamentary committee debates infrastructure legislation."),
        (530.0, "Orchestra rehearses Beethoven symphony passionately."),
        (640.0, "Cartographer sketches unexplored mountain wilderness."),
    ]
    sub_segs = [
        {"start": t, "end": t + 2.5, "text": txt}
        for t, txt in base_sentences
    ]
    # 5a. Pure offset: Whisper audio is +4.25s later than subtitles
    wh_offset = []
    for t, txt in base_sentences:
        words = txt.split()
        for idx, w in enumerate(words):
            wt = t + 4.25 + idx * 0.35
            wh_offset.append({"word": w, "start": wt, "end": wt + 0.3})
    sc1, off1, inl1, tot1 = subtitle_aligner.estimate_alignment_from_transcript(sub_segs, wh_offset, allow_scale=True)
    check(
        "Subtitle Aligner recovers pure +4.25s offset accurately",
        abs(sc1 - 1.0) < 0.005 and abs(off1 - 4.25) < 0.5 and inl1 >= 6,
        f"scale={sc1:.5f}, off={off1:.3f}, inliers={inl1}/{tot1}",
    )

    # 5b. PAL -> NTSC speed drift (scale = 1.0427, offset = +2.50s)
    wh_drift = []
    for t, txt in base_sentences:
        words = txt.split()
        for idx, w in enumerate(words):
            wt = (t + idx * 0.35) * 1.0427 + 2.50
            wh_drift.append({"word": w, "start": wt, "end": wt + 0.3})
    sc2, off2, inl2, tot2 = subtitle_aligner.estimate_alignment_from_transcript(sub_segs, wh_drift, allow_scale=True)
    check(
        "Subtitle Aligner recovers 1.0427x PAL/NTSC drift + 2.50s offset",
        abs(sc2 - 1.0427) < 0.005 and abs(off2 - 2.50) < 1.2 and inl2 >= 6,
        f"scale={sc2:.5f}, off={off2:.3f}, inliers={inl2}/{tot2}",
    )

    aligned = subtitle_aligner.apply_alignment(sub_segs, offset_sec=4.25, scale=1.0)
    check("apply_alignment shifts timestamps cleanly", abs(aligned[0]["start"] - 14.25) < 1e-6)

    # ── 6. Watch Folder filename filtering ──────────────────────────────────
    wf_ok = os.path.join(tmp_work, "Movie.2026.mkv")
    wf_part = os.path.join(tmp_work, "Movie.mkv.part")
    wf_clean_id = os.path.join(tmp_work, "Movie [MovieMuterID-abc123].mkv")
    clean_dir = os.path.join(tmp_work, "Clean Movies")
    os.makedirs(clean_dir, exist_ok=True)
    wf_in_clean = os.path.join(clean_dir, "Movie.mkv")
    for p in (wf_ok, wf_part, wf_clean_id, wf_in_clean):
        with open(p, "wb") as f:
            f.write(b"\x00")
    check("Watch folder accepts normal .mkv", watch_folder.is_watchable_video(wf_ok))
    check("Watch folder rejects .part downloads", not watch_folder.is_watchable_video(wf_part))
    check("Watch folder rejects already-cleaned MovieMuterID", not watch_folder.is_watchable_video(wf_clean_id))
    check("Watch folder rejects files inside Clean Movies/", not watch_folder.is_watchable_video(wf_in_clean))

    # ── 7. Update checker GitHub hosts & Smart Renamer iTunes helper ────────
    check("GitHub Releases hosts allowed in update_checker", "api.github.com" in update_checker.ALLOWED_UPDATE_HOSTS and "github.com" in update_checker.ALLOWED_UPDATE_HOSTS)
    check("Smart Renamer has Apple iTunes fallback", callable(getattr(smart_renamer, "_search_movie_itunes", None)))

    # ── 8. Headless backend check (replaced old offscreen PyQt5 dialogs in v4.0) ──
    from backend.api import create_app
    from fastapi.testclient import TestClient
    _app = create_app(frontend_dist=os.path.join(tmp_work, "no_dist"), auth_token="v32tok")
    with TestClient(_app) as _c:
        r_h = _c.get("/api/health", headers={"X-MM-Token": "v32tok"})
        check("v4 FastAPI backend /api/health responds cleanly", r_h.status_code == 200)

    # Verify resolve_whisper_model_path picks up a cached snapshot via HUGGINGFACE_HUB_CACHE (portable)
    fake_hf_hub = os.path.join(tmp_work, "fake_hf_hub")
    fake_snap = os.path.join(fake_hf_hub, "models--Systran--faster-whisper-large-v3", "snapshots", "abc123")
    os.makedirs(fake_snap, exist_ok=True)
    with open(os.path.join(fake_snap, "model.bin"), "wb") as f:
        f.write(b"fake")
    prev_hf_cache = os.environ.get("HUGGINGFACE_HUB_CACHE")
    os.environ["HUGGINGFACE_HUB_CACHE"] = fake_hf_hub
    try:
        resolved_synth = engine_shared.resolve_whisper_model_path("large-v3")
        check(
            "Whisper large-v3 resolves cached snapshot with model.bin via HUGGINGFACE_HUB_CACHE",
            os.path.normcase(os.path.abspath(resolved_synth)) == os.path.normcase(os.path.abspath(fake_snap)),
            f"resolved={resolved_synth}",
        )
    finally:
        if prev_hf_cache is None:
            os.environ.pop("HUGGINGFACE_HUB_CACHE", None)
        else:
            os.environ["HUGGINGFACE_HUB_CACHE"] = prev_hf_cache

    # ── 9. Local Machine Tests (Whisper Turbo Cache + CUDA HTDemucs Streaming & Multi-Version) ──
    if not CI_MODE:
        turbo_path = engine_shared.resolve_whisper_model_path("large-v3-turbo")
        check(
            "Whisper large-v3-turbo resolves to valid snapshot or CT2 HF repo (skipping incomplete blobs)",
            (os.path.isdir(turbo_path) and os.path.isfile(os.path.join(turbo_path, "model.bin")))
            or turbo_path == "deepdml/faster-whisper-large-v3-turbo-ct2",
            f"resolved={turbo_path}",
        )

        import vocal_separator
        vs_status = vocal_separator.get_status(force_refresh=True)
        check("HTDemucs worker detected with CUDA", bool(vs_status.get("available") and vs_status.get("has_cuda")), str(vs_status))
        # Verify disk cache makes second call instant
        vs_cached = vocal_separator.get_status(force_refresh=False)
        check("HTDemucs disk probe cache works", bool(vs_cached.get("available")))

        if vs_status.get("available"):
            # Build a 6-second synthetic 5.1 MKV (voice-like 260 Hz harmonic tone in FC + music 660 Hz in FL/FR)
            sr = 48000
            dur = 6.0
            t = np.linspace(0, dur, int(sr * dur), endpoint=False, dtype=np.float32)
            # Speech-like harmonic burst at 2.0s..3.5s on FC + slight L/R reverb
            voice = np.zeros_like(t)
            mask = (t >= 2.0) & (t <= 3.5)
            voice[mask] = (
                0.35 * np.sin(2 * np.pi * 240 * t[mask])
                + 0.25 * np.sin(2 * np.pi * 480 * t[mask])
                + 0.15 * np.sin(2 * np.pi * 720 * t[mask])
            )
            music_l = 0.20 * np.sin(2 * np.pi * 110 * t) + 0.10 * np.sin(2 * np.pi * 660 * t)
            music_r = 0.20 * np.sin(2 * np.pi * 165 * t) + 0.10 * np.sin(2 * np.pi * 880 * t)
            ch_fl = music_l + 0.08 * voice
            ch_fr = music_r + 0.08 * voice
            ch_fc = voice
            ch_lfe = 0.10 * np.sin(2 * np.pi * 55 * t)
            ch_sl = 0.15 * music_l
            ch_sr = 0.15 * music_r
            six_ch = np.stack([ch_fl, ch_fr, ch_fc, ch_lfe, ch_sl, ch_sr], axis=1)
            six_i16 = np.clip(six_ch * 32767.0, -32768, 32767).astype(np.int16)

            wav_51 = os.path.join(tmp_work, "synth_51.wav")
            with wave.open(wav_51, "wb") as wf:
                wf.setnchannels(6)
                wf.setsampwidth(2)
                wf.setframerate(sr)
                wf.writeframes(six_i16.tobytes())

            mkv_51 = os.path.join(tmp_work, "synth_51.mkv")
            ffmpeg = engine_shared.resolve_ffmpeg()
            r_mk = subprocess.run(
                [ffmpeg, "-y", "-v", "error", "-i", wav_51, "-c:a", "aac", "-b:a", "384k", mkv_51],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            )
            check("Synthetic 5.1 MKV created", r_mk.returncode == 0 and os.path.isfile(mkv_51))

            # Test streaming HTDemucs extraction (zero temp WAV!)
            streamed_vocals = os.path.join(tmp_work, "streamed_vocals_16k.wav")
            ok_stream = vocal_separator.separate_vocals_stream(
                mkv_51,
                streamed_vocals,
                stream_index=0,
                total_duration=dur,
                fast_speech_gate=False,
                target_sr=16000,
            )
            check(
                "HTDemucs streaming extract_vocals_stream produces valid 16 kHz mono WAV",
                ok_stream and os.path.isfile(streamed_vocals) and os.path.getsize(streamed_vocals) > 100000,
            )

            # Test single-pass multi-version 5.1 surgical vocal mute (2 versions in 1 pass: soft_chime + reverse)
            out_v1 = os.path.join(tmp_work, "v1_chime.mka")
            out_v2 = os.path.join(tmp_work, "v2_chime.mka")
            ok_multi = vocal_separator.mute_vocals_tracks_multi(
                input_media=mkv_51,
                stream_index=0,
                output_tracks=[
                    {"output_audio": out_v1, "mute_regions": [(2.0, 3.5, "fuck")]},
                    {"output_audio": out_v2, "mute_regions": [(2.0, 3.5, "fuck"), (4.2, 4.8, "shit")]},
                ],
                channels=6,
                sample_rate=48000,
                channel_layout="5.1",
                encoder="aac",
                bitrate=384000,
                fade_duration=0.10,
                mute_mode="bleep",
                bleep_style="soft_chime",
                total_duration=dur,
            )
            check(
                "Single-pass multi-version 5.1 HTDemucs (soft_chime) writes both MKA tracks",
                ok_multi and os.path.isfile(out_v1) and os.path.isfile(out_v2),
            )

            # Test reverse-speech vocal scramble mode
            out_rev = os.path.join(tmp_work, "v_reverse.mka")
            ok_rev = vocal_separator.mute_vocals_track(
                input_media=mkv_51,
                stream_index=0,
                output_audio=out_rev,
                channels=6,
                sample_rate=48000,
                channel_layout="5.1",
                encoder="aac",
                bitrate=384000,
                mute_regions=[(2.0, 3.5, "fuck")],
                fade_duration=0.10,
                mute_mode="reverse",
                total_duration=dur,
            )
            check("HTDemucs reverse-speech vocal scramble writes valid 5.1 MKA", ok_rev and os.path.isfile(out_rev))

finally:
    shutil.rmtree(tmp_work, ignore_errors=True)
    shutil.rmtree(_ISO_APPDATA, ignore_errors=True)

print(f"\nSUMMARY: {PASS} passed, {FAIL} failed")
sys.exit(0 if FAIL == 0 else 1)
