"""Unit, dynamic-fallback, and synthetic FFmpeg integration tests for Dubbing Studio."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import wave

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

_ISO_APPDATA = tempfile.mkdtemp(prefix="mm_dub_appdata_")
_ISO_CACHE = tempfile.mkdtemp(prefix="mm_dub_cache_")
os.environ["LOCALAPPDATA"] = _ISO_APPDATA

import dubbing_engine as de  # noqa: E402
import engine_shared  # noqa: E402
import model_manager  # noqa: E402
import nllb_translator  # noqa: E402
import vocal_separator  # noqa: E402


def _touch(path: str, payload: bytes = b"x" * 128) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(payload)


def _write_settings(cfg: dict) -> None:
    sp = engine_shared.get_settings_path()
    os.makedirs(os.path.dirname(sp), exist_ok=True)
    with open(sp, "w", encoding="utf-8") as f:
        json.dump(cfg, f)


def test_dynamic_active_model_first_fallback():
    old_dirs_fn = vocal_separator.get_htdemucs_cache_search_dirs
    vocal_separator.get_htdemucs_cache_search_dirs = lambda: [_ISO_CACHE]
    try:
        rev = "rev1"
        _touch(os.path.join(_ISO_CACHE, "models--adefossez--HTDemucs", "snapshots", rev, "955717e8.safetensors"))
        _touch(os.path.join(_ISO_CACHE, "models--JusperLee--DBS-TIGER-DnR", "snapshots", rev, "model.safetensors"))
        _touch(os.path.join(_ISO_CACHE, "models--JusperLee--DBS-TIGER-DnR", "snapshots", rev, "config.json"), b"{}")
        _touch(
            os.path.join(
                _ISO_CACHE,
                "models--AEmotionStudio--roformer-models",
                "snapshots",
                rev,
                "bs_roformer",
                "vocals_viperx",
                "model.safetensors",
            )
        )
        _touch(
            os.path.join(
                _ISO_CACHE,
                "models--AEmotionStudio--roformer-models",
                "snapshots",
                rev,
                "bs_roformer",
                "vocals_viperx",
                "config.yaml",
            ),
            b"audio: {}\n",
        )

        # User's active cached engine (dbs_tiger_dnr) beats HTDemucs when requested bandit_dnr is uncached
        _write_settings({"vocal_separator_engine": "dbs_tiger_dnr"})
        eid, _disp, _mp, _cp, note = vocal_separator.resolve_separator_engine("bandit_dnr")
        assert eid == "dbs_tiger_dnr", f"expected dbs_tiger_dnr, got {eid}"
        assert "DBS-TIGER" in note and "HTDemucs" not in note, f"unexpected note: {note}"

        # When active model (mel_band_roformer) is uncached, next cached model in priority wins over HTDemucs
        _write_settings({"vocal_separator_engine": "mel_band_roformer"})
        eid2, _d2, _mp2, _cp2, note2 = vocal_separator.resolve_separator_engine("bandit_dnr")
        assert eid2 == "dbs_tiger_dnr", f"expected dbs_tiger_dnr, got {eid2}"
        assert "DBS-TIGER" in note2, f"unexpected note2: {note2}"

        # When DBS-TIGER is unavailable, BS-RoFormer still wins over HTDemucs
        eid3, _d3, _mp3, _cp3, note3 = vocal_separator.resolve_separator_engine(
            "bandit_dnr", fallback_order=("bs_roformer", "htdemucs")
        )
        assert eid3 == "bs_roformer", f"expected bs_roformer, got {eid3}"
        assert "BS-RoFormer" in note3, f"unexpected note3: {note3}"
    finally:
        vocal_separator.get_htdemucs_cache_search_dirs = old_dirs_fn


def test_nllb_languages_and_catalog():
    langs = nllb_translator.CHATTERBOX_LANGUAGES
    assert len(langs) == 23
    assert len({item["code"] for item in langs}) == 23
    assert len({item["iso3"] for item in langs}) == 23
    assert len({item["flores"] for item in langs}) == 23
    assert nllb_translator.get_language_info("nb")["code"] == "no"
    assert nllb_translator.iso_to_flores("es") == "spa_Latn"
    assert nllb_translator.translate_lines([], "en", "es") == []
    assert nllb_translator.translate_lines(["Hi", ""], "en", "en") == ["Hi", ""]
    st = nllb_translator.get_status()
    assert {"available", "ct2_ready", "model_installed", "model_id"}.issubset(st.keys())
    spec = model_manager.get_model_spec("nllb_200_600m_ct2")
    assert spec is not None and spec["kind"] == "translator"


def test_clean_subtitle_and_prepare_cues():
    cleaned = de.clean_subtitle_text("<i>{\\an8}- [music] Hello (laughs) ♪\n- world!</i>")
    assert cleaned == "Hello world!"
    raw = [
        {"start": 1.0, "end": 2.0, "text": "Too early."},
        {"start": 10.5, "end": 11.4, "text": "I think we"},
        {"start": 11.55, "end": 12.6, "text": "should go now."},
        {"start": 13.5, "end": 14.1, "text": "Run!"},
        {"start": 14.2, "end": 17.4, "text": "Get to the car before they see us."},
        {"start": 45.0, "end": 46.5, "text": "Past preview window."},
    ]
    cues = de.prepare_dub_cues(raw, start_sec=10.0, end_sec=40.0)
    assert len(cues) == 3
    assert cues[0]["text"] == "I think we should go now."
    assert cues[0]["max_slot_end"] == 13.46
    assert cues[1]["text"] == "Run!"
    assert cues[1]["max_slot_end"] == 14.16
    assert cues[2]["start"] == 14.2 and cues[2]["end"] == 17.4


def test_reference_windows_and_math_helpers():
    cues = [
        {"start": 10.0, "end": 10.6, "text": "No!"},
        {"start": 11.0, "end": 14.2, "text": "Wait right there."},
    ]
    refs = de.select_reference_windows(cues, min_ref_sec=2.0, max_ref_sec=10.0)
    assert (refs[0]["ref_start"], refs[0]["ref_end"]) == (11.0, 14.2)
    assert (refs[1]["ref_start"], refs[1]["ref_end"]) == (11.0, 14.2)

    solo_short = de.select_reference_windows([{"start": 0.5, "end": 1.1, "text": "Hi"}], total_duration=5.0)
    assert (solo_short[0]["ref_start"], solo_short[0]["ref_end"]) == (0.0, 2.6)

    assert de.build_atempo_filter(1.0, 1.0) is None
    assert de.build_atempo_filter(2.0, 1.0) == "atempo=1.3800"
    assert de.build_atempo_filter(0.5, 1.0) == "atempo=0.8200"
    assert de.build_atempo_filter(0.0, 1.0) is None

    assert de.compute_rms_gain_db(0.2, 0.1) == 6.02
    assert de.compute_rms_gain_db(1.0, 0.01) == 12.0
    assert de.compute_rms_gain_db(0.01, 1.0) == -12.0
    assert de.compute_rms_gain_db(0.0, 0.1) == 0.0

    src = os.path.join(_ISO_CACHE, "Movie.2026.mkv")
    out = de.build_dub_output_path(src, "es")
    assert out.endswith("[Dubbed-ES].mkv") and os.path.abspath(out) != os.path.abspath(src)


def _write_sine_wav(path: str, freq_hz: float, dur_sec: float, sr: int = 44100, channels: int = 2, amp: float = 0.25) -> None:
    t = np.arange(int(round(dur_sec * sr)), dtype=np.float32) / float(sr)
    sig = amp * np.sin(2.0 * np.pi * freq_hz * t)
    if channels == 2:
        sig = np.stack([sig, sig], axis=1)
    pcm = (np.clip(sig, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(path, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def test_ffmpeg_assemble_and_lossless_remux():
    ffmpeg = engine_shared.resolve_ffmpeg()
    work = tempfile.mkdtemp(prefix="mm_dub_ff_")
    try:
        bed_wav = os.path.join(work, "bed.wav")
        cue_wav = os.path.join(work, "cue.wav")
        mixed_wav = os.path.join(work, "mixed.wav")
        src_mkv = os.path.join(work, "src.mkv")
        out_mkv = os.path.join(work, "out.mkv")
        _write_sine_wav(bed_wav, 220.0, 2.0, sr=44100, channels=2, amp=0.15)
        _write_sine_wav(cue_wav, 880.0, 0.8, sr=24000, channels=1, amp=0.35)

        ok_mix = de.assemble_dubbed_audio(
            bed_wav,
            [{"start": 0.4, "end": 1.2, "max_slot_end": 1.3, "ref_rms": 0.22, "wav_path": cue_wav}],
            mixed_wav,
            total_dur_sec=2.0,
        )
        assert ok_mix and os.path.isfile(mixed_wav)
        mixed_arr, mixed_sr = de._read_wav_float32(mixed_wav)
        assert mixed_sr == 44100 and mixed_arr.shape == (2, 88200)
        assert 0.05 < float(np.max(np.abs(mixed_arr))) <= 1.0

        res_mk = subprocess.run(
            [
                ffmpeg, "-nostdin", "-y", "-v", "error",
                "-f", "lavfi", "-i", "color=c=black:s=320x240:r=25:d=2",
                "-f", "lavfi", "-i", "sine=f=440:d=2",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", src_mkv,
            ],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=30,
            creationflags=engine_shared.SUBPROCESS_FLAGS,
        )
        assert res_mk.returncode == 0, res_mk.stderr.decode("utf-8", "replace")

        ok_mux = de.remux_dubbed_video(
            src_mkv, mixed_wav, out_mkv, target_lang="es", make_default=True, keep_original_audio=True
        )
        assert ok_mux and os.path.isfile(out_mkv)
        probe = engine_shared.probe_media(out_mkv)
        assert len(probe.get("video_streams") or []) == 1
        tracks = probe.get("audio_tracks") or []
        assert len(tracks) == 2, f"expected 2 audio tracks, got {tracks}"
        assert tracks[1].get("lang_code") == "spa"
        assert "Spanish" in str(tracks[1].get("title") or "")
    finally:
        shutil.rmtree(work, ignore_errors=True)


def main() -> int:
    tests = [
        test_dynamic_active_model_first_fallback,
        test_nllb_languages_and_catalog,
        test_clean_subtitle_and_prepare_cues,
        test_reference_windows_and_math_helpers,
        test_ffmpeg_assemble_and_lossless_remux,
    ]
    try:
        for fn in tests:
            fn()
            print(f"PASS: {fn.__name__}")
        print(f"\nSUMMARY: {len(tests)} passed, 0 failed")
        return 0
    finally:
        shutil.rmtree(_ISO_APPDATA, ignore_errors=True)
        shutil.rmtree(_ISO_CACHE, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
