"""Comprehensive v3.0.0 regression test suite covering all audited fixes."""
import os
import shutil
import sys
import tempfile
import tracemalloc

os.environ["QT_QPA_PLATFORM"] = "offscreen"
_ISO_APPDATA = tempfile.mkdtemp(prefix="mm_v3_reg_")
os.environ["LOCALAPPDATA"] = _ISO_APPDATA

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np
from faster_whisper.feature_extractor import FeatureExtractor

import engine_shared
import step3_mute
import subtitle_censor
import subtitle_generator
import subtitle_worker
import smart_renamer
import update_checker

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


try:
    # ── 1. Chunked STFT FeatureExtractor equivalence & bounded memory ──────
    fe_ref = FeatureExtractor(feature_size=128)
    fe_chk = FeatureExtractor(feature_size=128)
    dummy_model = type("DummyModel", (), {"feature_extractor": fe_chk})()
    engine_shared.install_chunked_feature_extractor(dummy_model, chunk_seconds=30)
    rng = np.random.default_rng(123)
    wav = rng.uniform(-0.8, 0.8, size=16000 * 95).astype(np.float32)
    ref_mel = fe_ref(wav)
    tracemalloc.start()
    chk_mel = fe_chk(wav)
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    max_diff = float(np.max(np.abs(ref_mel - chk_mel)))
    check("stft_chunked_shape", ref_mel.shape == chk_mel.shape, f"{ref_mel.shape} vs {chk_mel.shape}")
    check("stft_chunked_exact", max_diff < 1e-4, f"max_diff={max_diff}")
    check("stft_chunked_low_ram", peak_bytes < 60 * 1024 * 1024, f"peak={peak_bytes / (1024*1024):.1f}MB")

    # ── 2. Fuzzy false-positive regression (innocent English words) ────────
    profanity_list = [
        "jesus christ", "oh my god", "jesus", "christ", "god", "goddamn",
        "fuck", "shit", "bitch", "pussy", "cunt", "cock", "ass", "damn", "piss", "whore", "hell",
    ]
    innocents = [
        "christmas", "chris", "christian", "christina", "christine", "christopher",
        "sitting", "shutting", "spitting", "shifting", "shirts", "shifts", "shift",
        "counting", "counts", "cuts", "cutting", "cunning",
        "goods", "golds", "goddess",
        "clocked", "clocking", "clocks", "cooking", "cooked",
        "passed", "passes", "passing",
        "asks", "assets",
        "biting", "bites", "births", "butcher", "butchers",
        "danced", "darned", "dawned", "dam",
        "jess", "jesse", "wore", "hello", "shell", "morning", "putting",
    ]
    innocent_timeline = [
        {"word": w, "start": float(i), "end": float(i) + 0.3}
        for i, w in enumerate(innocents)
    ]
    fp_hits = step3_mute.hunt_target_words(innocent_timeline, profanity_list, 0.1, 0.1, fuzzy_matching=True, fuzzy_threshold=0.82)
    check("fuzzy_zero_false_positives_on_innocents", len(fp_hits) == 0, f"hits={fp_hits}")

    # Real profanity variants still caught: hyphenated, self-censored, possessive
    real_timeline = [
        {"word": "fucking-hell", "start": 1.0, "end": 1.4},
        {"word": "f***", "start": 3.0, "end": 3.3},
        {"word": "Jesus's", "start": 5.0, "end": 5.4},
        {"word": "fck", "start": 7.0, "end": 7.3},
    ]
    real_hits = step3_mute.hunt_target_words(real_timeline, profanity_list, 0.1, 0.1, fuzzy_matching=True, fuzzy_threshold=0.82)
    check("real_variants_caught_4_of_4", len(real_hits) == 4, f"hits={real_hits}")

    # ── 3. step3_mute crashers, layouts, DSP math ──────────────────────────
    enc, br, warn = step3_mute.encode_args_for_track({"codec": "DTS", "bit_rate": 1536000, "channels": 6})
    check("dts_known_bitrate_no_unbound_warn", enc == "aac" and br == 640_000 and bool(warn), f"{enc},{br},{warn}")
    check("layout_71_wide_fixed", step3_mute.build_center_labels("7.1(wide)") == ["FL", "FR", "FC", "LFE", "BL", "BR", "FLC", "FRC"])
    check("track_21_no_center", not step3_mute.track_has_center_channel({"channels": 3, "channel_layout": "2.1"}))
    check("track_quad_no_center", not step3_mute.track_has_center_channel({"channels": 4, "channel_layout": "quad"}))
    check("track_51_has_center", step3_mute.track_has_center_channel({"channels": 6, "channel_layout": "5.1"}))
    g_empty = step3_mute.build_filtergraph(0, [], "silence", [], source_label="[s0]", out_label="out_a0")
    check("empty_version_track_anull", g_empty == "[s0]anull[out_a0]", g_empty)

    # Runaway Whisper start timestamp anchored to word.end (not word.start!),
    # while still preserving drawn-out yelled profanity (up to 2.2s/word).
    runaway = [{"word": "fuck", "start": 10.0, "end": 18.0}]
    rw_hits = step3_mute.hunt_target_words(runaway, ["fuck"], 0.15, 0.30, fuzzy_matching=False)
    check("runaway_cap_covers_word_end", len(rw_hits) == 1 and rw_hits[0][0] >= 15.5 and rw_hits[0][1] >= 18.2, str(rw_hits))
    yelled = [{"word": "fuck", "start": 20.0, "end": 21.8}]
    y_hits = step3_mute.hunt_target_words(yelled, ["fuck"], 0.15, 0.30, fuzzy_matching=False)
    check("yelled_word_not_chopped", len(y_hits) == 1 and abs(y_hits[0][0] - 19.85) < 1e-6 and abs(y_hits[0][1] - 22.1) < 1e-6, str(y_hits))

    # Fade intervals are strictly disjoint (1ms gap prevents 0.6*0.3 dip) and keep full silence over [start, end]
    chains, _ = step3_mute.build_silence_chains([(5.0, 6.0, "fuck")], 0.15, "silence")
    joined_chains = ";".join(chains)
    check("fade_disjoint_and_outer", "between(t,4.85,4.924)" in joined_chains and "between(t,4.925,4.999)" in joined_chains and "between(t,5.0,6.0)" in joined_chains, joined_chains)

    # ── 4. update_checker version comparison ───────────────────────────────
    check("ver_300_eq_30", not update_checker.is_newer_version("3.0.0", "3.0"))
    check("ver_30_eq_300", not update_checker.is_newer_version("3.0", "3.0.0"))
    check("ver_300_gt_219", update_checker.is_newer_version("3.0.0", "2.19"))
    check("ver_rc_lt_final", not update_checker.is_newer_version("3.0.0-rc1", "3.0.0"))
    check("ver_final_gt_rc", update_checker.is_newer_version("3.0.0", "3.0.0-rc1"))
    check("ver_none_safe", not update_checker.is_newer_version(None, "3.0.0"))

    # ── 5. subtitle_censor parsing, encoding, tags & boundaries ────────────
    srt_1digit = "1\n00:01:02,5 --> 00:01:04,25\n'Fuck' this bitch's <i>class</i> FUCKING!\n\n"
    segs_srt = subtitle_censor.parse_srt(srt_1digit)
    check("srt_1digit_frac_time", len(segs_srt) == 1 and abs(segs_srt[0]["start"] - 62.5) < 1e-6 and abs(segs_srt[0]["end"] - 64.25) < 1e-6, str(segs_srt))
    vtt_short = "WEBVTT\n\n01:23.456 --> 01:26.789\nHello world\n"
    segs_vtt = subtitle_censor.parse_vtt(vtt_short)
    check("vtt_mmss_parses", len(segs_vtt) == 1 and abs(segs_vtt[0]["start"] - 83.456) < 1e-6, str(segs_vtt))

    rules = [
        {"word": "fucking", "replace": "f***ing"},
        {"word": "fuck", "replace": "f***"},
        {"word": "bitch", "replace": "b**ch"},
        {"word": "ass", "replace": "a**"},
    ]
    out_txt, cnt = subtitle_censor.censor_text("'Fuck' this bitch's <i class=\"ass\">scunthorpe</i> FUCKING!", rules)
    check("censor_tags_quotes_possessive_caps",
          out_txt == "'F***' this b**ch's <i class=\"ass\">scunthorpe</i> F***ING!" and cnt == 3,
          f"got={out_txt!r} cnt={cnt}")

    # UTF-16 & CP1252 loading
    cp_file = os.path.join(_ISO_APPDATA, "cp1252.srt")
    with open(cp_file, "wb") as f:
        f.write("1\n00:00:01,000 --> 00:00:02,000\nCaf\xe9 — fuck!\n".encode("cp1252"))
    cp_segs = subtitle_censor.load_subtitle_file(cp_file)
    check("censor_cp1252_loads", len(cp_segs) == 1 and "Café" in cp_segs[0]["text"], str(cp_segs))

    u16_file = os.path.join(_ISO_APPDATA, "u16.srt")
    with open(u16_file, "wb") as f:
        f.write("1\n00:00:01,000 --> 00:00:02,000\nHello shit!\n".encode("utf-16"))
    u16_segs = subtitle_censor.load_subtitle_file(u16_file)
    check("censor_utf16_loads", len(u16_segs) == 1 and "Hello shit!" in u16_segs[0]["text"], str(u16_segs))

    # ASS in-place preserves styles
    ass_src = os.path.join(_ISO_APPDATA, "in.ass")
    ass_dst = os.path.join(_ISO_APPDATA, "out.ass")
    with open(ass_src, "w", encoding="utf-8") as f:
        f.write("[Script Info]\nPlayResX: 1920\n[V4+ Styles]\nStyle: CustomFont,Impact,48\n[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\nDialogue: 0,0:00:01.00,0:00:03.00,CustomFont,,0,0,0,,{\\i1}Fuck this!{\\i0}\n")
    ok_ass, n_ass, n_lines = subtitle_censor.censor_ass_file_in_place(ass_src, ass_dst, rules)
    with open(ass_dst, "r", encoding="utf-8") as f:
        ass_out = f.read()
    check("ass_inplace_preserves_style", ok_ass and n_ass == 1 and "Style: CustomFont,Impact,48" in ass_out and "{\\i1}F*** this!{\\i0}" in ass_out, ass_out)

    # ── 6. subtitle_generator & subtitle_worker ────────────────────────────
    check("format_ts_rounds_cleanly", subtitle_generator.format_timestamp(59.9999, "srt") == "00:01:00,000")
    check("music_keeps_isabella", not subtitle_generator.is_music_or_noise("(Isabella!)"))
    check("music_keeps_cross_bracket", not subtitle_generator.is_music_or_noise("[Door slams] Turn down that music! [Sighs]"))
    check("music_drops_pure_music", subtitle_generator.is_music_or_noise("[dramatic music]"))
    padded = subtitle_generator.apply_smart_reading_padding(
        [{"start": 1.0, "end": 2.5, "text": "One"}, {"start": 2.0, "end": 3.0, "text": "Two"}],
        auto_padding=False,
    )
    check("padding_clamps_overlap_even_off", padded[0]["end"] <= 2.0, str(padded))
    cjk_wrap = subtitle_generator.wrap_subtitle_text("これはとても長い日本語の字幕テキストで折り返しが必要です")
    check("cjk_wraps_into_2_lines", "\n" in cjk_wrap, repr(cjk_wrap))

    cues_en = subtitle_worker._build_cues_from_words([
        {"word": " Dr.", "start": 0.0, "end": 0.2},
        {"word": " Smith", "start": 0.2, "end": 0.5},
        {"word": " don", "start": 0.5, "end": 0.7},
        {"word": "'t", "start": 0.7, "end": 0.8},
        {"word": " go.", "start": 0.8, "end": 1.0},
    ])
    check("worker_keeps_contraction_and_dr", len(cues_en) == 1 and cues_en[0]["text"] == "Dr. Smith don't go.", str(cues_en))
    cues_jp = subtitle_worker._build_cues_from_words([
        {"word": "こん", "start": 0.0, "end": 0.2},
        {"word": "にち", "start": 0.2, "end": 0.4},
        {"word": "は", "start": 0.4, "end": 0.6},
    ])
    check("worker_keeps_cjk_no_spaces", len(cues_jp) == 1 and cues_jp[0]["text"] == "こんにちは", str(cues_jp))

    # ── 7. smart_renamer & engine_shared.clean_movie_name ──────────────────
    check("rename_sanitizes_colon",
          smart_renamer.generate_new_name("a.mkv", {"name": "Spider-Man: No Way Home", "year": "2021", "id": "tt10872600"}, is_movie=True)
          == "Spider-Man - No Way Home (2021) [imdbid-tt10872600].mkv")
    check("rename_none_id_omitted",
          "[imdbid-None]" not in smart_renamer.generate_new_name("a.mkv", {"name": "Test", "year": "2024", "id": None}, is_movie=True))
    check("rename_preserves_sub_lang",
          smart_renamer.generate_new_name("Show.S01E01.en.srt", {"name": "Show", "year": "2020"}, target_season=1).endswith(".en.srt"))
    check("search_inception_no_paren", smart_renamer.clean_movie_filename_for_search("Inception (2010).mkv") == ("Inception", "2010"))
    check("search_1917_preserved", smart_renamer.clean_movie_filename_for_search("1917 (2019).mkv") == ("1917", "2019"))
    check("parse_ep_ignores_1920x1080", smart_renamer.parse_episode_from_filename("Show.1920x1080.AAC2.0.HDR10.mkv", target_season=1) == (None, None))
    check("parse_ep_ignores_type2", smart_renamer.parse_episode_from_filename("Type2.Demo.mkv", target_season=1) == (None, None))
    check("parse_ep_s01e03", smart_renamer.parse_episode_from_filename("The.100.S01E03.1080p.mkv") == (1, 3))

    check("clean_name_1917", engine_shared.clean_movie_name("1917.2019.1080p.BluRay.mkv") == "1917 (2019)")
    check("clean_name_blade_runner", engine_shared.clean_movie_name("Blade.Runner.2049.2017.2160p.mkv") == "Blade Runner 2049 (2017)")
    check("clean_name_free_guy", engine_shared.clean_movie_name("Free.Guy.2021.1080p.WEB-DL.mkv") == "Free Guy (2021)")

    # clear_timestamp track 2+
    ts_dir = engine_shared.get_timestamps_dir()
    t2 = os.path.join(ts_dir, "abc123_track2.json")
    with open(t2, "w", encoding="utf-8") as f:
        f.write("{}")
    check("clear_timestamp_track2", engine_shared.clear_timestamp("abc123", audio_track_index=2) and not os.path.exists(t2))

finally:
    shutil.rmtree(_ISO_APPDATA, ignore_errors=True)

print(f"\nRESULT: PASS={PASS} FAIL={FAIL}")
sys.exit(1 if FAIL else 0)
