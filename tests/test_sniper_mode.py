"""Unit tests for Two-Stage 'Turbo + large-v3 Sniper' Pipeline."""

import os
import shutil
import sys
import tempfile
import wave

_ISO_APPDATA = tempfile.mkdtemp(prefix="mm_sniper_test_")
os.environ["LOCALAPPDATA"] = _ISO_APPDATA

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import engine_shared  # noqa: E402
import sniper_mode  # noqa: E402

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


def _make_wav(path, dur_sec=60.0, sr=16000):
    import numpy as np
    t = np.linspace(0, dur_sec, int(sr * dur_sec), endpoint=False, dtype=np.float32)
    sig = 0.2 * np.sin(2 * np.pi * 440 * t)
    pcm = np.clip(sig * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def main():
    work = tempfile.mkdtemp(prefix="mm_sniper_work_")
    try:
        # 1. collect_sniper_windows: Source A (exact + loose fuzzy), Source B (clusters + very low single),
        #    Source C (subtitle gap), and allowlist protection.
        turbo_words = [
            {"word": "god", "start": 10.0, "end": 10.3, "prob": 0.95},
            {"word": "bless", "start": 10.35, "end": 10.7, "prob": 0.95},
            {"word": "fck", "start": 30.0, "end": 30.3, "prob": 0.80},
            {"word": "mumbled", "start": 60.0, "end": 60.4, "prob": 0.40},
            {"word": "speech", "start": 60.5, "end": 60.9, "prob": 0.48},
            {"word": "whisper", "start": 90.0, "end": 90.4, "prob": 0.22},
            {"word": "okay", "start": 120.0, "end": 120.3, "prob": 0.40},  # single >= 0.30 -> ignored
            {"word": "normal", "start": 150.0, "end": 150.4, "prob": 0.99},
        ]
        sub_segs = [
            {"start": 200.0, "end": 202.0, "text": "Oh Jesus!"},  # missed by turbo -> Source C
            {"start": 29.5, "end": 31.0, "text": "Fuck you!"},   # covered by Source A
            {"start": 10.0, "end": 11.0, "text": "God bless you."},  # allowlisted
        ]
        plan = sniper_mode.collect_sniper_windows(
            turbo_words,
            ["god", "fuck", "jesus"],
            allowlist_phrases=engine_shared.DEFAULT_ALLOWLIST_PHRASES,
            subtitle_segs=sub_segs,
            pad_sec=3.0,
            merge_gap_sec=2.0,
            total_duration=300.0,
            max_coverage_ratio=0.45,
        )
        st = plan["stats"]
        check(
            "collect_sniper_windows finds Source A, B, C and skips allowlist",
            st["candidate_hits"] == 1
            and st["low_conf_clusters"] == 2
            and st["subtitle_gaps"] == 1
            and len(plan["windows"]) == 4
            and not st["capped"],
            str(plan),
        )

        # 2. Coverage budget cap prioritizes Source A + C over Source B
        cap_plan = sniper_mode.collect_sniper_windows(
            turbo_words,
            ["god", "fuck", "jesus"],
            allowlist_phrases=engine_shared.DEFAULT_ALLOWLIST_PHRASES,
            subtitle_segs=sub_segs,
            pad_sec=3.0,
            merge_gap_sec=2.0,
            total_duration=300.0,
            max_coverage_ratio=0.07,  # 21s budget: holds Source A (6.3s) + C (8.0s) + worst B (6.4s)
        )
        check(
            "collect_sniper_windows caps coverage prioritizing Source A+C and lowest-prob B",
            cap_plan["stats"]["capped"]
            and any(w[0] <= 30.0 <= w[1] for w in cap_plan["windows"])
            and any(w[0] <= 200.0 <= w[1] for w in cap_plan["windows"])
            and any(w[0] <= 90.0 <= w[1] for w in cap_plan["windows"])
            and not any(w[0] <= 60.0 <= w[1] for w in cap_plan["windows"]),
            str(cap_plan),
        )

        # 3. slice_wav_windows sample-exact pure-Python slicing
        src_wav = os.path.join(work, "full.wav")
        out_wav = os.path.join(work, "clips.wav")
        _make_wav(src_wav, dur_sec=60.0, sr=16000)
        ok_sl, cmap = sniper_mode.slice_wav_windows(src_wav, out_wav, [(5.0, 8.0), (20.0, 22.5)], gap_sec=0.5)
        with wave.open(out_wav, "rb") as wf:
            actual_sec = wf.getnframes() / float(wf.getframerate())
        check(
            "slice_wav_windows slices exact PCM windows with silence gap",
            ok_sl
            and abs(actual_sec - 6.0) < 0.005
            and len(cmap) == 2
            and cmap[0]["orig_start"] == 5.0
            and cmap[0]["orig_end"] == 8.0
            and cmap[1]["concat_start"] == 3.5
            and cmap[1]["orig_start"] == 20.0,
            f"ok={ok_sl}, actual={actual_sec}, map={cmap}",
        )

        # 4. splice_sniper_words replaces turbo words inside windows & preserves outside words
        turbo_all = [
            {"word": "hello", "start": 1.0, "end": 1.4},
            {"word": "gold", "start": 29.8, "end": 30.2},    # false word inside window
            {"word": "friend", "start": 50.0, "end": 50.4},
        ]
        sniper_refined = [
            {"word": "fuck", "start": 29.85, "end": 30.25},  # large-v3 fix
            {"word": "outside", "start": 50.1, "end": 50.3}, # outside window -> ignored
        ]
        spliced = sniper_mode.splice_sniper_words(turbo_all, sniper_refined, [(27.0, 33.0)])
        words_list = [w["word"] for w in spliced]
        check(
            "splice_sniper_words replaces inside window and preserves outside words",
            words_list == ["hello", "fuck", "friend"],
            str(spliced),
        )

        print(f"\nSUMMARY: {PASS} passed, {FAIL} failed")
        if FAIL:
            sys.exit(1)
    finally:
        shutil.rmtree(work, ignore_errors=True)
        shutil.rmtree(_ISO_APPDATA, ignore_errors=True)


if __name__ == "__main__":
    main()
