"""Unit, security, and real FFmpeg end-to-end tests for Trailer Studio."""

from __future__ import annotations

import math
import os
import shutil
import subprocess
import sys
import tempfile
import wave
from array import array

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

_ISO_APPDATA = tempfile.mkdtemp(prefix="mm_tr_appdata_")
os.environ["LOCALAPPDATA"] = _ISO_APPDATA
os.environ["APPDATA"] = _ISO_APPDATA

import engine_shared  # noqa: E402
import trailer_engine  # noqa: E402
import trailer_planner  # noqa: E402
import trailer_render  # noqa: E402

PASS = 0
FAIL = 0


def check(name: str, cond: bool, detail: str = "") -> None:
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  PASS: {name}")
    else:
        FAIL += 1
        print(f"  FAIL: {name} -- {detail}")


def _wav_rms_and_dur(path: str) -> tuple[float, float, int, int, int]:
    with wave.open(path, "rb") as wf:
        ch, sw, sr, nf = wf.getnchannels(), wf.getsampwidth(), wf.getframerate(), wf.getnframes()
        raw = wf.readframes(nf)
    arr = array("h")
    arr.frombytes(raw[: len(raw) & ~1])
    rms = math.sqrt(sum(s * s for s in arr) / max(1, len(arr))) / 32768.0 if arr else 0.0
    return rms, nf / max(1, sr), sr, ch, sw


def _probe_streams(path: str) -> dict:
    import json
    cmd = [
        engine_shared.resolve_ffprobe(), "-v", "error",
        "-show_entries", "stream=codec_type,codec_name,width,height,sample_rate,channels:format=duration",
        "-of", "json", path,
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace", timeout=20)
    return json.loads(res.stdout or "{}") if res.returncode == 0 else {}


def _decoded_audio_rms(media_path: str) -> float:
    cmd = [
        engine_shared.resolve_ffmpeg(), "-nostdin", "-v", "error",
        "-i", media_path, "-vn", "-ac", "1", "-ar", "8000", "-f", "s16le", "-",
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=30)
    if res.returncode != 0 or len(res.stdout) < 4:
        return 0.0
    arr = array("h")
    arr.frombytes(res.stdout[: len(res.stdout) & ~1])
    return math.sqrt(sum(s * s for s in arr) / max(1, len(arr))) / 32768.0


def test_planner_styles_and_spoiler_guard() -> None:
    dur = 1200.0
    motion = [0.15 + (0.65 if 300 <= i < 360 or 700 <= i < 740 or 900 <= i < 940 else 0.0) for i in range(int(dur))]
    audio = [0.15 + (0.70 if 900 <= i < 940 else 0.0) for i in range(int(dur))]
    cues = [
        {"start": 95.0, "end": 98.5, "text": "Nobody escapes this vault alive tonight!"},
        {"start": 410.0, "end": 413.5, "text": "Do you really trust him with everything?"},
        {"start": 620.0, "end": 623.0, "text": "We only get one chance before dawn."},
    ]
    for style in ("epic_action", "dramatic_story", "fast_teaser"):
        items = trailer_planner.plan_trailer_storyboard(
            dur, motion, audio, cues, style=style, target_duration=60,
            spoiler_safe=True, title_text="TEST HEIST", tagline_text="THIS SUMMER",
        )
        clips = [it for it in items if it["kind"] == "clip"]
        cards = [it for it in items if it["kind"] == "title_card"]
        acts = {it["act"] for it in clips}
        check(f"style_{style}_has_3_acts_and_card", acts == {1, 2, 3} and len(cards) >= 1, str((acts, len(cards))))
        check(f"style_{style}_spoiler_safe_cutoff", all(it["end"] <= dur * 0.85 + 0.05 for it in clips), str([(c["start"], c["end"]) for c in clips]))
        ordered = sorted((it["start"], it["end"]) for it in clips)
        no_overlap = all(ordered[i][1] <= ordered[i + 1][0] + 0.05 for i in range(len(ordered) - 1))
        check(f"style_{style}_non_overlapping", no_overlap, str(ordered))

    motion_end = [0.05] * int(dur)
    audio_end = [0.05] * int(dur)
    for i in range(1120, 1190):
        motion_end[i] = 0.99
        audio_end[i] = 0.99
    safe_items = trailer_planner.plan_trailer_storyboard(dur, motion_end, audio_end, [], spoiler_safe=True, target_duration=30)
    unsafe_items = trailer_planner.plan_trailer_storyboard(dur, motion_end, audio_end, [], spoiler_safe=False, target_duration=30)
    check("spoiler_safe_blocks_ending_spike", all(it["end"] <= dur * 0.85 + 0.05 for it in safe_items if it["kind"] == "clip"))
    check("spoiler_unsafe_allows_ending_spike", any(it["end"] > dur * 0.85 for it in unsafe_items if it["kind"] == "clip"))


def test_dialogue_and_sfx(work: str) -> None:
    words = [
        {"word": "We", "start": 10.0, "end": 10.2},
        {"word": "cannot", "start": 10.2, "end": 10.5},
        {"word": "stop", "start": 10.5, "end": 10.8},
        {"word": "now!", "start": 10.8, "end": 11.3},
        {"word": "Run!", "start": 13.0, "end": 13.4},
    ]
    grouped = trailer_planner.extract_dialogue_cues_from_words(words)
    check("whisper_word_grouping", len(grouped) == 2 and grouped[0]["text"] == "We cannot stop now!", str(grouped))
    s_cap = trailer_planner.score_dialogue_cue({"start": 1.0, "end": 3.0, "text": "[dramatic music]"}, [], 60.0)
    s_cred = trailer_planner.score_dialogue_cue({"start": 1.0, "end": 3.0, "text": "Subtitles by MovieFan"}, [], 60.0)
    s_flat = trailer_planner.score_dialogue_cue({"start": 1.0, "end": 3.2, "text": "I walked down the street today."}, [], 60.0)
    s_hook = trailer_planner.score_dialogue_cue({"start": 1.0, "end": 3.2, "text": "Are you ready to escape before midnight?"}, [], 60.0)
    check("dialogue_scorer_filters_and_ranks", s_cap == 0.0 and s_cred == 0.0 and s_hook > s_flat, str((s_cap, s_cred, s_flat, s_hook)))

    expected_durs = {"boom": 1.6, "riser": 2.2, "whoosh": 0.55}
    for kind, exp_d in expected_durs.items():
        wp = os.path.join(work, f"{kind}.wav")
        trailer_planner.synthesize_sfx_wav(kind, wp)
        rms, dur, sr, ch, sw = _wav_rms_and_dur(wp)
        check(f"sfx_{kind}_valid_wav", os.path.isfile(wp) and sr == 48000 and ch == 1 and sw == 2 and abs(dur - exp_d) < 0.05 and rms > 0.02, f"rms={rms:.4f} dur={dur:.2f} sw={sw}")
    bad_raised = False
    try:
        trailer_planner.synthesize_sfx_wav("laser", os.path.join(work, "bad.wav"))
    except ValueError:
        bad_raised = True
    check("sfx_invalid_kind_raises", bad_raised)


def test_security_and_title() -> None:
    for bad in ("../secret.jpg", "..\\secret.jpg", "sub/a.jpg", "C:/Windows/win.ini", "bad.txt", ""):
        check(f"thumb_guard_blocks_{bad or 'empty'}", trailer_engine.resolve_safe_thumb_path(bad) is None)
    good = trailer_engine.resolve_safe_thumb_path("abc123_tr_001.jpg")
    thumbs_root = os.path.realpath(trailer_engine.get_thumbs_dir())
    check("thumb_guard_allows_safe_basename", bool(good) and os.path.commonpath([thumbs_root, good or ""]) == thumbs_root)
    title = trailer_engine.derive_default_title("F:/Movies/Inception.2010.1080p.BluRay.x264 [MovieMuterID-abc123] {edition-Clean}.mkv")
    check("derive_default_title_cleans_tags", title == "Inception 2010", repr(title))


def test_real_ffmpeg_e2e(work: str) -> None:
    ffmpeg = engine_shared.resolve_ffmpeg()
    src_mkv = os.path.join(work, "Demo.Movie.2026.1080p.mkv")
    cmd_gen = [
        ffmpeg, "-nostdin", "-v", "error", "-y",
        "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=24:duration=20",
        "-f", "lavfi", "-i", "sine=frequency=330:duration=20",
        "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-ar", "48000", "-ac", "2", src_mkv,
    ]
    r = subprocess.run(cmd_gen, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=60)
    check("e2e_synthetic_mkv_created", r.returncode == 0 and os.path.isfile(src_mkv), r.stderr.decode("utf-8", "replace"))
    if r.returncode != 0:
        return

    srt_path = os.path.join(work, "Demo.Movie.2026.1080p.srt")
    with open(srt_path, "w", encoding="utf-8") as f:
        f.write(
            "1\n00:00:01,000 --> 00:00:03,800\nDo you hear that coming tonight?\n\n"
            "2\n00:00:07,000 --> 00:00:09,600\nWe have to escape before it ends!\n\n"
            "3\n00:00:12,000 --> 00:00:14,500\nNever look back after this moment.\n"
        )
    music_wav = os.path.join(work, "bed.wav")
    subprocess.run(
        [ffmpeg, "-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i", "sine=frequency=196:duration=3", "-ar", "48000", "-ac", "2", music_wav],
        check=True, timeout=30,
    )

    an_res = trailer_engine.analyze_movie_for_trailer({
        "video_path": src_mkv, "style": "epic_action", "target_duration": 30,
        "spoiler_safe": True, "title_text": "DEMO: HEIST '26", "tagline_text": "COMING SOON",
        "include_title_cards": True, "sfx_enabled": True,
    })
    check("e2e_analyze_ok_and_sidecar_loaded", bool(an_res.get("ok")) and an_res.get("dialogue_source") == "sidecar_subtitles", str(an_res.get("notes")))
    clips = an_res.get("clips") or []
    vid_clips = [c for c in clips if c["kind"] == "clip"]
    check("e2e_analyze_spoiler_safe", all(c["end"] <= 20.0 * 0.85 + 0.05 for c in vid_clips), str(vid_clips))
    check("e2e_thumbnails_created", bool(vid_clips) and all(os.path.isfile(os.path.join(trailer_engine.get_thumbs_dir(), c["thumb_file"])) for c in vid_clips if c.get("thumb_file")))
    check("e2e_cache_persisted", trailer_engine.load_cached_storyboard(src_mkv) is not None)

    expected_dur = sum(float(c["duration"]) for c in clips)
    ren_res = trailer_render.render_trailer(
        src_mkv, clips, output_dir=work, output_format="mp4",
        sfx_enabled=True, music_path=music_wav, music_volume=0.35, title_text="DEMO: HEIST '26",
    )
    check("e2e_render_ok", bool(ren_res.get("ok")) and os.path.isfile(str(ren_res.get("output_file") or "")), str(ren_res))
    if ren_res.get("ok"):
        out_mp4 = ren_res["output_file"]
        probe = _probe_streams(out_mp4)
        streams = probe.get("streams") or []
        vs = next((s for s in streams if s.get("codec_type") == "video"), {})
        aus = next((s for s in streams if s.get("codec_type") == "audio"), {})
        out_dur = float((probe.get("format") or {}).get("duration") or 0.0)
        rms = _decoded_audio_rms(out_mp4)
        check("e2e_output_h264_and_48k_stereo_aac", vs.get("codec_name") == "h264" and aus.get("codec_name") == "aac" and str(aus.get("sample_rate")) == "48000" and int(aus.get("channels") or 0) == 2, str((vs, aus)))
        check("e2e_output_duration_close", abs(out_dur - expected_dur) <= 1.5, f"out={out_dur:.2f} expected={expected_dur:.2f}")
        check("e2e_output_audio_non_silent", rms > 0.01, f"rms={rms:.4f}")


def test_portrait_and_silent_video(work: str) -> None:
    cw, ch = trailer_render._compute_canvas_size(360, 640)
    check("portrait_canvas_preserves_aspect", ch > cw and cw % 2 == 0 and ch % 2 == 0, f"{cw}x{ch}")

    silent_mkv = os.path.join(work, "portrait_silent.mkv")
    subprocess.run(
        [
            engine_shared.resolve_ffmpeg(), "-nostdin", "-v", "error", "-y",
            "-f", "lavfi", "-i", "testsrc2=size=360x640:rate=24:duration=6",
            "-an", "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", silent_mkv,
        ],
        check=True, timeout=60,
    )
    clips = [
        {"id": "c1", "kind": "clip", "act": 1, "start": 1.0, "end": 3.0, "duration": 2.0, "sfx": "none"},
        {"id": "t1", "kind": "title_card", "act": 3, "duration": 1.5, "title_text": "VERTICAL", "subtitle_text": "SOON", "sfx": "boom"},
    ]
    res = trailer_render.render_trailer(silent_mkv, clips, output_dir=work, output_format="mp4", sfx_enabled=True, title_text="Vertical")
    check("silent_portrait_render_ok", bool(res.get("ok")), str(res))
    if res.get("ok"):
        probe = _probe_streams(res["output_file"])
        streams = probe.get("streams") or []
        vs = next((s for s in streams if s.get("codec_type") == "video"), {})
        aus = next((s for s in streams if s.get("codec_type") == "audio"), {})
        check("silent_portrait_output_dims_and_audio", int(vs.get("height") or 0) > int(vs.get("width") or 0) and aus.get("codec_name") == "aac" and int(aus.get("channels") or 0) == 2, str((vs, aus)))


def main() -> None:
    work = tempfile.mkdtemp(prefix="mm_tr_test_")
    try:
        test_planner_styles_and_spoiler_guard()
        test_dialogue_and_sfx(work)
        test_security_and_title()
        test_real_ffmpeg_e2e(work)
        test_portrait_and_silent_video(work)
        print(f"\nSUMMARY: {PASS} passed, {FAIL} failed")
        if FAIL:
            sys.exit(1)
    finally:
        shutil.rmtree(work, ignore_errors=True)
        shutil.rmtree(_ISO_APPDATA, ignore_errors=True)


if __name__ == "__main__":
    main()
