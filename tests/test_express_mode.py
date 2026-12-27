"""Unit & synthetic FFmpeg integration tests for Subtitle-Guided Express Mode."""

import os
import shutil
import subprocess
import sys
import tempfile
import wave

_ISO_APPDATA = tempfile.mkdtemp(prefix="mm_express_test_")
os.environ["LOCALAPPDATA"] = _ISO_APPDATA

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import engine_shared  # noqa: E402
import express_mode  # noqa: E402
import main_muter  # noqa: E402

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


def _write_srt(path, cues):
    with open(path, "w", encoding="utf-8") as f:
        for i, (s, e, txt) in enumerate(cues, 1):
            sm, ss = divmod(s, 60.0)
            sh, sm = divmod(sm, 60.0)
            em, es = divmod(e, 60.0)
            eh, em = divmod(em, 60.0)
            f.write(
                f"{i}\n"
                f"{int(sh):02d}:{int(sm):02d}:{ss:06.3f}".replace(".", ",")
                + " --> "
                + f"{int(eh):02d}:{int(em):02d}:{es:06.3f}".replace(".", ",")
                + f"\n{txt}\n\n"
            )


def main():
    work = tempfile.mkdtemp(prefix="mm_exp_work_")
    try:
        # 1. collect_all_candidate_words & words_signature
        cfg = {
            "filter_words": ["Fuck", "god"],
            "clean_words": ["god", "jesus"],
            "dreamclean_words": ["shit"],
            "custom_presets": {"Family": ["damn", "hell"]},
        }
        cand = express_mode.collect_all_candidate_words(cfg, custom_words=["Bitch"])
        check(
            "collect_all_candidate_words unions all presets and custom words",
            cand == ["bitch", "damn", "fuck", "god", "hell", "jesus", "shit"],
            str(cand),
        )
        sig1 = express_mode.words_signature(["fuck", "shit"])
        sig2 = express_mode.words_signature(["Shit", "FUCK"])
        sig3 = express_mode.words_signature(["fuck", "shit", "jesus"])
        check(
            "words_signature is order/case-insensitive and changes on edits",
            len(sig1) == 8 and sig1 == sig2 and sig1 != sig3,
            f"{sig1}, {sig2}, {sig3}",
        )

        # 2. find_subtitle_source & load_subtitle_segments_for_express
        ffmpeg = engine_shared.resolve_ffmpeg()
        mkv = os.path.join(work, "ExpressSample.mkv")
        subprocess.run(
            [
                ffmpeg, "-y", "-loglevel", "error",
                "-f", "lavfi", "-i", "color=c=black:s=160x120:d=15",
                "-f", "lavfi", "-i", "sine=f=440:d=15",
                "-c:v", "libx264", "-c:a", "aac", "-ac", "2", "-ar", "48000", "-shortest", mkv,
            ],
            check=True,
            creationflags=engine_shared.SUBPROCESS_FLAGS,
        )

        check(
            "has_eligible_text_subtitle false when no subs exist",
            not express_mode.has_eligible_text_subtitle(mkv)["available"],
        )

        sidecar = os.path.join(work, "ExpressSample.srt")
        _write_srt(sidecar, [(i * 1.0, i * 1.0 + 0.8, f"Line {i}") for i in range(10)])
        elig = express_mode.has_eligible_text_subtitle(mkv)
        check(
            "has_eligible_text_subtitle detects sidecar .srt",
            elig["available"] and elig["source"] == "sidecar" and elig["label"] == "ExpressSample.srt",
            str(elig),
        )
        segs_short, err_short = express_mode.load_subtitle_segments_for_express(mkv, work, min_cues=15)
        check(
            "load_subtitle_segments_for_express rejects forced/short tracks (<15 cues)",
            segs_short is None and "10 cue(s)" in (err_short or ""),
            f"{segs_short}, {err_short}",
        )

        _write_srt(sidecar, [(i * 1.0, i * 1.0 + 0.8, f"Dialogue line {i}") for i in range(20)])
        segs_ok, err_ok = express_mode.load_subtitle_segments_for_express(mkv, work, min_cues=15)
        check(
            "load_subtitle_segments_for_express loads full sidecar .srt",
            segs_ok is not None and len(segs_ok) == 20 and err_ok is None,
            f"{len(segs_ok or [])}, {err_ok}",
        )

        # 3. find_flagged_subtitle_windows (allowlist, self-censored f***, merge, coverage guard)
        cues = [
            {"start": 10.0, "end": 12.0, "text": "God bless you all."},
            {"start": 50.0, "end": 52.0, "text": "What the fuck is that?"},
            {"start": 56.0, "end": 57.5, "text": "Don't say f*** again!"},
            {"start": 200.0, "end": 201.0, "text": "Oh—Jesus!"},
        ]
        scan = express_mode.find_flagged_subtitle_windows(
            cues,
            ["god", "fuck", "jesus"],
            allowlist_phrases=engine_shared.DEFAULT_ALLOWLIST_PHRASES,
            pad_sec=3.5,
            merge_gap_sec=2.0,
            total_duration=300.0,
        )
        check(
            "find_flagged_subtitle_windows skips allowlist, catches f***, merges nearby windows",
            scan["fallback_reason"] is None
            and len(scan["flagged_cues"]) == 3
            and len(scan["windows"]) == 2
            and scan["windows"][0] == (46.5, 61.0)
            and scan["windows"][1] == (196.5, 204.5),
            str(scan),
        )

        cues_cov = [
            {"start": 4.0, "end": 11.0, "text": "What the fuck?"},
            {"start": 19.0, "end": 26.0, "text": "Jesus!"},
        ]
        scan_cov = express_mode.find_flagged_subtitle_windows(
            cues_cov,
            ["fuck", "jesus"],
            pad_sec=3.5,
            total_duration=30.0,
            max_coverage_ratio=0.65,
        )
        check(
            "find_flagged_subtitle_windows triggers coverage fallback > 65%",
            scan_cov["fallback_reason"] is not None and "cover" in scan_cov["fallback_reason"],
            str(scan_cov),
        )

        # 4. extract_express_clips_wav (mono 16k, stereo 44.1k, multi-batch batch_size=2)
        wins = [(1.0, 2.5), (5.0, 6.2), (10.0, 11.5)]
        mono_wav = os.path.join(work, "exp_mono.wav")
        ok_m, cmap_m = express_mode.extract_express_clips_wav(
            mkv, mono_wav, wins, stream_index=0, stereo_for_demucs=False, gap_sec=0.50, batch_size=2
        )
        with wave.open(mono_wav, "rb") as wf:
            m_info = (wf.getnchannels(), wf.getframerate(), wf.getnframes())
        expected_sec = (1.5 + 0.5 + 1.2) + 0.5 + 1.5
        actual_sec = m_info[2] / 16000.0
        check(
            "extract_express_clips_wav multi-batch mono 16kHz duration & clip_map accurate",
            ok_m
            and m_info[0] == 1
            and m_info[1] == 16000
            and abs(actual_sec - expected_sec) < 0.08
            and len(cmap_m) == 3,
            f"ok={ok_m}, info={m_info}, actual={actual_sec:.3f}s vs {expected_sec:.3f}s, map={cmap_m}",
        )

        stereo_wav = os.path.join(work, "exp_stereo.wav")
        ok_s, cmap_s = express_mode.extract_express_clips_wav(
            mkv, stereo_wav, [(1.0, 2.0), (8.0, 9.5)], stream_index=0, stereo_for_demucs=True, gap_sec=0.50
        )
        with wave.open(stereo_wav, "rb") as wf:
            s_info = (wf.getnchannels(), wf.getframerate(), wf.getnframes())
        check(
            "extract_express_clips_wav stereo 44.1kHz for HTDemucs accurate",
            ok_s and s_info[0] == 2 and s_info[1] == 44100 and abs(s_info[2] / 44100.0 - 3.0) < 0.08 and len(cmap_s) == 2,
            f"ok={ok_s}, info={s_info}, map={cmap_s}",
        )

        # 4b. Single-pass streaming with 75 windows (early-stop before EOF)
        wins_75 = [(round(i * 0.18, 3), round(i * 0.18 + 0.10, 3)) for i in range(75)]
        wav_75 = os.path.join(work, "exp_75.wav")
        ok_75, cmap_75 = express_mode.extract_express_clips_wav(
            mkv, wav_75, wins_75, stream_index=0, stereo_for_demucs=False, gap_sec=0.20
        )
        with wave.open(wav_75, "rb") as wf:
            info_75 = (wf.getnchannels(), wf.getframerate(), wf.getnframes())
        expected_75 = 75 * 0.10 + 74 * 0.20
        actual_75 = info_75[2] / 16000.0
        check(
            "extract_express_clips_wav single-pass streams 75 windows accurately with early-stop",
            ok_75
            and info_75[0] == 1
            and info_75[1] == 16000
            and len(cmap_75) == 75
            and abs(actual_75 - expected_75) < 0.02
            and abs(cmap_75[-1]["concat_end"] - expected_75) < 0.02,
            f"ok={ok_75}, info={info_75}, actual={actual_75:.4f}s vs {expected_75:.4f}s, len={len(cmap_75)}",
        )

        # 4c. main_muter._extract_verification_clips_wav handles 75 separate mute regions (no 60-clip ceiling)
        long_mkv = os.path.join(work, "LongVerifySample.mkv")
        subprocess.run(
            [
                ffmpeg, "-y", "-loglevel", "error",
                "-f", "lavfi", "-i", "sine=f=440:d=180",
                "-c:a", "aac", "-ac", "2", "-ar", "48000", long_mkv,
            ],
            check=True,
            creationflags=engine_shared.SUBPROCESS_FLAGS,
        )
        regions_75 = [(i * 2.2 + 0.5, i * 2.2 + 0.8, "word") for i in range(75)]
        verify_wav = os.path.join(work, "verify_75.wav")
        v_ok, v_count, v_sec = main_muter._extract_verification_clips_wav(
            long_mkv, verify_wav, regions_75, stream_index=0, total_duration=180.0, pad_sec=0.10
        )
        with wave.open(verify_wav, "rb") as wf:
            v_frames = wf.getnframes()
        v_expected = 75 * 0.50 + 74 * 0.35
        v_actual = v_frames / 16000.0
        check(
            "_extract_verification_clips_wav extracts 75 mute regions with no 60-clip cap",
            v_ok and v_count == 75 and abs(v_sec - 37.5) < 0.05 and abs(v_actual - v_expected) < 0.05,
            f"ok={v_ok}, count={v_count}, clip_sec={v_sec:.3f}, actual={v_actual:.3f} vs {v_expected:.3f}",
        )

        # 5. remap_clip_words_to_movie_time
        cmap = [
            {"concat_start": 0.0, "concat_end": 8.0, "orig_start": 100.0, "orig_end": 108.0},
            {"concat_start": 8.5, "concat_end": 16.5, "orig_start": 500.0, "orig_end": 508.0},
        ]
        remapped = express_mode.remap_clip_words_to_movie_time(
            [
                {"word": "fuck", "start": 3.0, "end": 3.4},
                {"word": "jesus", "start": 11.0, "end": 11.5},
                {"word": "boundary", "start": 8.1, "end": 8.2},
            ],
            cmap,
            tolerance=0.35,
        )
        check(
            "remap_clip_words_to_movie_time remaps exact offsets and clamps boundary words",
            len(remapped) == 3
            and remapped[0] == {"word": "fuck", "start": 103.0, "end": 103.4}
            and remapped[1] == {"word": "boundary", "start": 108.0, "end": 108.0}
            and remapped[2] == {"word": "jesus", "start": 502.5, "end": 503.0},
            str(remapped),
        )

        # 6. check_express_sync_health
        flagged = [
            {"start": 10.0 + i * 20.0, "end": 12.0 + i * 20.0, "tokens": ["hello", "fuck", "there", "friend"], "hits": ["fuck"]}
            for i in range(6)
        ]
        ok_sync_bad, msg_bad = express_mode.check_express_sync_health(
            [{"word": "totally", "start": 10.5, "end": 11.0}, {"word": "unrelated", "start": 30.5, "end": 31.0}],
            flagged,
            ["fuck"],
        )
        check(
            "check_express_sync_health flags out-of-sync subtitles",
            not ok_sync_bad and "out of sync" in msg_bad,
            f"{ok_sync_bad}, {msg_bad}",
        )
        ok_sync_good, msg_good = express_mode.check_express_sync_health(
            [{"word": "hello", "start": 10.5, "end": 10.8}, {"word": "fuck", "start": 10.9, "end": 11.2}],
            flagged,
            ["fuck"],
        )
        check(
            "check_express_sync_health accepts synced subtitles",
            ok_sync_good and "verified" in msg_good,
            f"{ok_sync_good}, {msg_good}",
        )

        print(f"\nSUMMARY: {PASS} passed, {FAIL} failed")
        if FAIL:
            sys.exit(1)
    finally:
        shutil.rmtree(work, ignore_errors=True)
        shutil.rmtree(_ISO_APPDATA, ignore_errors=True)


if __name__ == "__main__":
    main()
