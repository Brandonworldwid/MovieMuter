"""End-to-end and unit tests for Visual Scene Guard (zero mock theater)."""

import contextlib
import io
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import wave

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import engine_shared
import model_manager
import scene_guard_detectors as det
import scene_guard_engine
import scene_guard_render as render
import scene_guard_subs as subs
import scene_guard_worker as worker

PASS = 0
FAIL = 0


def check(name: str, ok: bool, detail: str = "") -> None:
    global PASS, FAIL
    if ok:
        PASS += 1
        print(f"PASS: {name}")
    else:
        FAIL += 1
        print(f"FAIL: {name} -- {detail}")


def _make_synthetic_mkv(path: str, srt_path: str, duration: float = 6.0) -> None:
    ff = engine_shared.resolve_ffmpeg()
    cmd = [
        ff, "-nostdin", "-y", "-v", "error",
        "-f", "lavfi", "-i", f"testsrc2=s=320x240:r=25:d={duration}",
        "-f", "lavfi", "-i", f"sine=f=440:r=44100:d={duration}",
        "-c:v", "libx264", "-g", "25", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "128k",
        path,
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=30)
    assert res.returncode == 0, f"Synthetic MKV failed: {res.stderr}"
    with open(srt_path, "w", encoding="utf-8") as f:
        f.write(
            "1\n00:00:00,300 --> 00:00:01,200\nBefore cut line.\n\n"
            "2\n00:00:02,300 --> 00:00:03,500\nInside cut line.\n\n"
            "3\n00:00:04,400 --> 00:00:05,400\nAfter cut line.\n\n"
        )


def _audio_rms(media_path: str, start: float, dur: float) -> float:
    ff = engine_shared.resolve_ffmpeg()
    fd, wav_p = tempfile.mkstemp(prefix="mm_sg_rms_", suffix=".wav")
    os.close(fd)
    try:
        subprocess.run(
            [ff, "-nostdin", "-y", "-v", "error", "-ss", str(start), "-t", str(dur), "-i", media_path, "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", wav_p],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15, check=True,
        )
        with wave.open(wav_p, "rb") as wf:
            raw = wf.readframes(wf.getnframes())
        samples = struct.unpack(f"<{len(raw) // 2}h", raw) if raw else ()
        if not samples:
            return 0.0
        return math.sqrt(sum(s * s for s in samples) / len(samples))
    finally:
        if os.path.exists(wav_p):
            os.remove(wav_p)


def test_catalog_and_traversal() -> None:
    by_id = {m["id"]: m for m in model_manager.MODEL_CATALOG}
    ok = all(k in by_id and by_id[k]["kind"] == "vision" for k in ("nudenet_320n", "nudenet_640m", "vit_violence_int8"))
    check("catalog_contains_vision_models", ok, str([k for k in ("nudenet_320n", "nudenet_640m", "vit_violence_int8") if k not in by_id]))
    check("thumb_rejects_dotdot", scene_guard_engine.resolve_safe_thumb_path("../secret.jpg") is None)
    check("thumb_rejects_slash", scene_guard_engine.resolve_safe_thumb_path("sub/a.jpg") is None)
    check("thumb_rejects_bad_ext", scene_guard_engine.resolve_safe_thumb_path("thumb.png") is None)
    safe = scene_guard_engine.resolve_safe_thumb_path("abc123_sg_001.jpg")
    check("thumb_accepts_safe_basename", safe is not None and safe.endswith("abc123_sg_001.jpg"))


def test_nudenet_and_vit_math() -> None:
    img = np.full((216, 384, 3), 127, dtype=np.uint8)
    ten, scale, px, py = det.preprocess_nudenet(img, 320)
    check("nudenet_preprocess_shape_range", ten.shape == (1, 3, 320, 320) and 0.45 <= float(ten[0, 0, 160, 160]) <= 0.55)

    # Synthetic YOLOv8 [1, 22, 2100]: 2 overlapping exposed breast boxes + 1 covered breast box
    raw = np.zeros((1, 22, 2100), dtype=np.float32)
    breasts_exp = det.NUDENET_CLASSES.index("FEMALE_BREAST_EXPOSED")
    breasts_cov = det.NUDENET_CLASSES.index("FEMALE_BREAST_COVERED")
    raw[0, :4, 0] = [160, 160, 80, 60]
    raw[0, 4 + breasts_exp, 0] = 0.88
    raw[0, :4, 1] = [162, 160, 78, 60]
    raw[0, 4 + breasts_exp, 1] = 0.72
    raw[0, :4, 2] = [80, 140, 40, 40]
    raw[0, 4 + breasts_cov, 2] = 0.48

    bal = det.get_sensitivity_preset("balanced")
    res_bal = det.decode_nudenet_output(raw, 384, 216, 320, scale, px, py, bal["nudity_classes"], bal["nudity_conf"])
    check("nudenet_nms_and_balanced_filter", len(res_bal) == 1 and res_bal[0]["label"] == "FEMALE_BREAST_EXPOSED" and abs(res_bal[0]["score"] - 0.88) < 1e-3, str(res_bal))
    b = res_bal[0]["box"]
    check("nudenet_unletterbox_coords_normalized", 0.0 <= b[0] < 0.5 and 0.0 <= b[1] < 0.5 and 0.1 < b[2] < 0.5 and 0.1 < b[3] < 0.6, str(b))

    str_p = det.get_sensitivity_preset("strict")
    res_str = det.decode_nudenet_output(raw, 384, 216, 320, scale, px, py, str_p["nudity_classes"], str_p["nudity_conf"])
    check("nudenet_strict_includes_covered", len(res_str) == 2, str(res_str))

    vten = det.preprocess_vit_violence(img, 224)
    check("vit_preprocess_normalized_range", vten.shape == (1, 3, 224, 224) and -0.05 <= float(vten.mean()) <= 0.05)
    prob = det.decode_vit_violence_output(np.array([[-2.0, 2.0]], dtype=np.float32), violence_idx=1)
    check("vit_softmax_decode", prob > 0.98, str(prob))


def test_strobe_and_merging() -> None:
    # 4 Hz alternating black/white at 10 fps (20 frames = 2s)
    flash_frames = [(i / 10.0, np.full((32, 32, 3), 245 if (i % 2 == 0) else 10, dtype=np.uint8)) for i in range(20)]
    ev_flash = det.detect_strobe_events(flash_frames, min_flashes_per_sec=3)
    check("strobe_flags_rapid_flashes", len(ev_flash) > 0, str(ev_flash))

    slow_frames = [(i / 10.0, np.full((32, 32, 3), int(10 + i * 10), dtype=np.uint8)) for i in range(20)]
    ev_slow = det.detect_strobe_events(slow_frames, min_flashes_per_sec=3)
    check("strobe_ignores_slow_ramp", len(ev_slow) == 0, str(ev_slow))

    hits = [
        {"time": 10.0, "category": "nudity", "label": "FEMALE_BREAST_EXPOSED", "confidence": 0.7, "boxes": [[0.2, 0.2, 0.2, 0.2]]},
        {"time": 12.0, "category": "nudity", "label": "FEMALE_BREAST_EXPOSED", "confidence": 0.9, "boxes": [[0.3, 0.25, 0.2, 0.2]]},
        {"time": 30.0, "category": "violence", "label": "VIOLENCE_GORE", "confidence": 0.85, "boxes": []},
    ]
    merged = det.merge_frame_hits_to_scenes(hits, merge_gap_sec=3.0, pad_before=1.0, pad_after=1.5, duration=60.0, default_action="auto")
    check("merge_groups_and_selects_actions", len(merged) == 2 and merged[0]["action"] == "box_blur" and merged[1]["action"] == "full_blur" and merged[0]["peak_time"] == 12.0, str(merged))

    # O(1) shared-blur filter regression checks (opaque area downscale, no slow boxblur)
    fc_small, _ = render.build_visual_filter_for_segment(
        0.0, 10.0, [{"start": 2.0, "end": 5.0, "boxes": [[0.1, 0.1, 0.2, 0.2]], "action": "box_blur"}], 1920, 1080
    )
    check("filter_small_box_uses_area_blur_overlay", "boxblur" not in fc_small and "flags=area" in fc_small and "overlay=" in fc_small, fc_small)

    fc_wide_full, _ = render.build_visual_filter_for_segment(
        0.0, 10.0, [{"start": 0.0, "end": 10.0, "boxes": [[0.0, 0.0, 0.93, 0.97]], "action": "box_blur"}], 1920, 1080
    )
    check("filter_wide_full_seg_bypasses_overlay", "boxblur" not in fc_wide_full and "flags=area" in fc_wide_full and "overlay=" not in fc_wide_full and "split=" not in fc_wide_full, fc_wide_full)

    fc_multi_full, _ = render.build_visual_filter_for_segment(
        0.0, 10.0, [
            {"start": 1.0, "end": 3.0, "boxes": [], "action": "full_blur"},
            {"start": 5.0, "end": 7.0, "boxes": [], "action": "full_blur"},
        ], 1920, 1080
    )
    check("filter_multi_full_shares_single_blur_overlay", fc_multi_full.count("flags=area") == 1 and "between(t,1.000,3.000)+between(t,5.000,7.000)" in fc_multi_full, fc_multi_full)
    check("scan_size_preserves_portrait_aspect", worker.compute_scan_size(1080, 1920, 384) == (216, 384) and worker.compute_scan_size(1920, 1080, 384) == (384, 216))


def _frame_stats(media_path: str, t_sec: float, w: int, h: int) -> tuple[float, float]:
    """Return (mean_luma, horiz_edge_energy) for a single frame at t_sec."""
    ff = engine_shared.resolve_ffmpeg()
    res = subprocess.run(
        [ff, "-nostdin", "-v", "error", "-ss", str(t_sec), "-i", media_path, "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "gray", "pipe:1"],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=15, check=True,
    )
    arr = np.frombuffer(res.stdout, dtype=np.uint8).reshape((h, w)).astype(np.float32)
    edge = float(np.mean(np.abs(np.diff(arr, axis=1))))
    return float(np.mean(arr)), edge


def test_real_ffmpeg_rendering() -> None:
    work = tempfile.mkdtemp(prefix="mm_sg_test_")
    try:
        src = os.path.join(work, "Sample.mkv")
        srt = os.path.join(work, "Sample.srt")
        _make_synthetic_mkv(src, srt, duration=6.0)

        # 1. EDL + lossless chapters
        edl_dir = os.path.join(work, "edl_out")
        res_edl = render.apply_scene_guard(
            src,
            [{"id": "sg_001", "category": "strobe", "label": "FLASH", "start": 2.0, "end": 4.0, "boxes": [], "action": "edl_chapter", "mute_audio": False}],
            output_dir=edl_dir, export_edl=True, shift_subtitles=False,
        )
        check("edl_chapter_render_ok", res_edl.get("ok") and res_edl.get("encoder") == "copy" and os.path.isfile(res_edl.get("edl_path", "")), str(res_edl))

        # 2. Smart GOP blur/blackout with muted audio + verify live intermediate progress
        vis_dir = os.path.join(work, "vis_out")
        prog_buf = io.StringIO()
        with contextlib.redirect_stdout(prog_buf):
            res_vis = render.apply_scene_guard(
                src,
                [
                    {"id": "sg_001", "category": "nudity", "label": "BOX", "start": 0.5, "end": 1.5, "boxes": [[0.2, 0.2, 0.3, 0.3]], "action": "box_blur", "mute_audio": False},
                    {"id": "sg_002", "category": "violence", "label": "BLUR", "start": 2.2, "end": 3.2, "boxes": [], "action": "full_blur", "mute_audio": False},
                    {"id": "sg_003", "category": "strobe", "label": "BLK", "start": 4.1, "end": 5.3, "boxes": [], "action": "blackout", "mute_audio": True},
                ],
                output_dir=vis_dir, export_edl=True, shift_subtitles=False,
            )
        prog_vals = [int(ln.split()[1]) for ln in prog_buf.getvalue().splitlines() if ln.startswith("[PROGRESS] ") and ln.split()[1].isdigit()]
        check("smart_gop_emits_live_progress", any(10 < p < 100 for p in prog_vals), str(prog_vals))
        vis_ok = res_vis.get("ok") and os.path.isfile(res_vis.get("output_file", ""))
        check("smart_gop_visual_render_ok", bool(vis_ok), str(res_vis))
        if vis_ok:
            vis_info = render.probe_video_stream_info(res_vis["output_file"])
            check("single_pass_preserves_exact_duration", abs(vis_info["duration"] - 6.0) < 0.15, str(vis_info))
            _, edge_clean = _frame_stats(res_vis["output_file"], 0.1, 320, 240)
            _, edge_full_blur = _frame_stats(res_vis["output_file"], 2.7, 320, 240)
            mean_blk, _ = _frame_stats(res_vis["output_file"], 4.5, 320, 240)
            check("full_blur_reduces_sharpness_at_exact_time", edge_full_blur < edge_clean * 0.65, f"clean={edge_clean:.2f}, blur={edge_full_blur:.2f}")
            check("blackout_frame_is_black_at_exact_time", mean_blk < 5.0, f"mean={mean_blk:.2f}")
            rms_clean = _audio_rms(res_vis["output_file"], 0.6, 0.6)
            rms_blk = _audio_rms(res_vis["output_file"], 4.3, 0.6)
            drop_db = 20.0 * math.log10(max(rms_clean, 1.0) / max(rms_blk, 1e-3))
            check("blackout_mutes_audio_rms", drop_db > 25.0, f"clean={rms_clean:.1f}, blk={rms_blk:.1f}, drop={drop_db:.1f}dB")

        # 2b. Portrait video (160x288) exact timing & blur check
        port_src = os.path.join(work, "Portrait.mkv")
        ff = engine_shared.resolve_ffmpeg()
        subprocess.run(
            [ff, "-nostdin", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=160x288:r=25:d=10", "-f", "lavfi", "-i", "sine=f=440:r=44100:d=10", "-c:v", "libx264", "-g", "25", "-pix_fmt", "yuv420p", "-c:a", "aac", port_src],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30, check=True,
        )
        res_port = render.apply_scene_guard(
            port_src,
            [{"id": "sg_001", "category": "nudity", "label": "BOX", "start": 3.0, "end": 5.5, "boxes": [[0.1, 0.2, 0.5, 0.5]], "action": "box_blur", "mute_audio": False}],
            output_dir=os.path.join(work, "port_out"), export_edl=False, shift_subtitles=False,
        )
        port_info = render.probe_video_stream_info(res_port["output_file"]) if res_port.get("ok") else {}
        check("portrait_render_exact_duration_and_dims", res_port.get("ok") and port_info.get("width") == 160 and port_info.get("height") == 288 and abs(port_info.get("duration", 0.0) - 10.0) < 0.15, str(port_info))

        # 3. Cut / Skip [2.0, 4.0] + sidecar .srt timestamp shift
        cut_dir = os.path.join(work, "cut_out")
        res_cut = render.apply_scene_guard(
            src,
            [{"id": "sg_001", "category": "violence", "label": "CUT", "start": 2.0, "end": 4.0, "boxes": [], "action": "cut", "mute_audio": True}],
            output_dir=cut_dir, export_edl=True, shift_subtitles=True,
        )
        cut_ok = res_cut.get("ok") and os.path.isfile(res_cut.get("output_file", "")) and os.path.isfile(res_cut.get("shifted_srt", ""))
        check("cut_and_srt_shift_ok", bool(cut_ok), str(res_cut))
        if cut_ok:
            cut_info = render.probe_video_stream_info(res_cut["output_file"])
            check("cut_trims_duration_to_4s", abs(cut_info["duration"] - 4.0) < 0.35, str(cut_info))
            cues = subs.subtitle_censor.load_subtitle_file(res_cut["shifted_srt"])
            texts = [c["text"].strip() for c in cues]
            check("cut_drops_inside_cue", "Inside cut line." not in texts and "Before cut line." in texts and "After cut line." in texts, str(texts))
            after = next((c for c in cues if "After cut line." in c["text"]), None)
            check("cut_shifts_post_cue_left_2s", after is not None and abs(after["start"] - 2.4) < 0.15 and abs(after["end"] - 3.4) < 0.15, str(after))
    finally:
        shutil.rmtree(work, ignore_errors=True)


def main() -> int:
    test_catalog_and_traversal()
    test_nudenet_and_vit_math()
    test_strobe_and_merging()
    test_real_ffmpeg_rendering()
    print(f"\nSUMMARY: {PASS} passed, {FAIL} failed")
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
