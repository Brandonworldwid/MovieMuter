"""Uniform NVENC/x264 FFmpeg renderer and audio master for Trailer Studio."""

from __future__ import annotations

import os
import shutil
import tempfile
from typing import Any

import engine_shared
import scene_guard_render
import trailer_engine
import trailer_planner

_FONT_CANDIDATES = (
    "C:/Windows/Fonts/arialbd.ttf",
    "C:/Windows/Fonts/segoeui.ttf",
    "C:/Windows/Fonts/arial.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
)
_SFX_VALID = frozenset({"boom", "riser", "whoosh"})


def _escape_filter_path(path: str) -> str:
    return path.replace("\\", "/").replace(":", r"\:").replace("'", r"\'")


def _resolve_title_font() -> str | None:
    for p in _FONT_CANDIDATES:
        if os.path.isfile(p):
            return p
    return None


def _compute_canvas_size(width: int, height: int) -> tuple[int, int]:
    """Preserve portrait/landscape aspect ratio with even dimensions capped at 1080p."""
    w, h = max(320, int(width or 1280)), max(320, int(height or 720))
    if h > w:
        max_w, max_h = 1080, 1920
    else:
        max_w, max_h = 1920, 1080
    scale = min(1.0, max_w / w, max_h / h)
    cw = max(320, int(round(w * scale)) & ~1)
    ch = max(320, int(round(h * scale)) & ~1)
    return cw, ch


def _normalize_clips(raw_clips: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for idx, raw in enumerate(raw_clips or [], start=1):
        kind = str(raw.get("kind") or "clip").strip().lower()
        sfx = str(raw.get("sfx") or "none").strip().lower()
        sfx = sfx if sfx in _SFX_VALID else "none"
        act = int(raw.get("act") or 1)
        if kind == "title_card":
            dur = max(0.8, min(10.0, float(raw.get("duration") or 3.0)))
            out.append({
                "id": str(raw.get("id") or f"tr_{idx:03d}"), "kind": "title_card", "act": act,
                "start": 0.0, "end": 0.0, "duration": dur,
                "title_text": str(raw.get("title_text") or "COMING SOON").strip() or "COMING SOON",
                "subtitle_text": str(raw.get("subtitle_text") or "").strip(), "sfx": sfx,
            })
        else:
            start = max(0.0, float(raw.get("start") or 0.0))
            end = float(raw.get("end") or (start + float(raw.get("duration") or 0.0)))
            if end - start < 0.4:
                continue
            out.append({
                "id": str(raw.get("id") or f"tr_{idx:03d}"), "kind": "clip", "act": act,
                "start": start, "end": end, "duration": end - start,
                "title_text": "", "subtitle_text": "", "sfx": sfx,
            })
    return out


def _write_textfile(tmp_dir: str, name: str, text: str) -> str:
    path = os.path.join(tmp_dir, name)
    clean = str(text or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(clean)
    return path


def _build_title_card_segment(
    item: dict[str, Any], cw: int, ch: int, enc_flags: list[str],
    out_path: str, tmp_dir: str, idx: int,
) -> tuple[bool, str]:
    dur = float(item["duration"])
    fade_d = min(0.35, dur * 0.25)
    font = _resolve_title_font()
    font_opt = f"fontfile='{_escape_filter_path(font)}':" if font else ""
    main_fs = max(24, min(80, int(min(cw, ch) * 0.085)))
    sub_fs = max(16, int(main_fs * 0.46))

    t_file = _write_textfile(tmp_dir, f"card_t_{idx}.txt", item["title_text"])
    sub_text = str(item.get("subtitle_text") or "").strip()
    y_main = "(h-text_h)/2-24" if sub_text else "(h-text_h)/2"
    vf_parts = [
        f"drawtext={font_opt}textfile='{_escape_filter_path(t_file)}':reload=0:"
        f"fontcolor=white:fontsize={main_fs}:x=(w-text_w)/2:y={y_main}",
    ]
    if sub_text:
        s_file = _write_textfile(tmp_dir, f"card_s_{idx}.txt", sub_text)
        vf_parts.append(
            f"drawtext={font_opt}textfile='{_escape_filter_path(s_file)}':reload=0:"
            f"fontcolor=white@0.82:fontsize={sub_fs}:x=(w-text_w)/2:y=(h/2)+{int(main_fs * 0.65)}"
        )
    vf_parts.append(
        f"fade=t=in:st=0:d={fade_d:.3f},fade=t=out:st={max(0.0, dur - fade_d):.3f}:d={fade_d:.3f},format=yuv420p"
    )
    cmd = [
        engine_shared.resolve_ffmpeg(), "-nostdin", "-v", "error", "-y",
        "-f", "lavfi", "-i", f"color=c=black:s={cw}x{ch}:r=30:d={dur:.3f}",
        "-f", "lavfi", "-t", f"{dur:.3f}", "-i", "anullsrc=r=48000:cl=stereo",
        "-vf", ",".join(vf_parts), *enc_flags, "-r", "30", "-fps_mode", "cfr",
        "-c:a", "aac", "-ar", "48000", "-ac", "2", "-b:a", "192k", "-shortest", out_path,
    ]
    res = scene_guard_render._run_ffmpeg(cmd, timeout=180)
    return res.returncode == 0 and os.path.isfile(out_path), res.stderr


def _build_video_clip_segment(
    video_path: str, item: dict[str, Any], has_audio: bool,
    cw: int, ch: int, enc_flags: list[str], out_path: str,
) -> tuple[bool, str]:
    start, dur = float(item["start"]), float(item["duration"])
    pre = max(0.0, start - 2.0)
    rem = start - pre
    vf = (
        f"trim=start={rem:.3f}:duration={dur:.3f},setpts=PTS-STARTPTS,"
        f"scale={cw}:{ch}:force_original_aspect_ratio=decrease,"
        f"pad={cw}:{ch}:(ow-iw)/2:(oh-ih)/2:black,setsar=1,fps=30,format=yuv420p"
    )
    if int(item.get("act") or 1) in (1, 2) and dur >= 1.0:
        fd = min(0.12, dur * 0.1)
        vf += f",fade=t=in:st=0:d={fd:.3f},fade=t=out:st={max(0.0, dur - fd):.3f}:d={fd:.3f}"

    cmd = [engine_shared.resolve_ffmpeg(), "-nostdin", "-v", "error", "-y", "-ss", f"{pre:.3f}", "-i", video_path]
    if not has_audio:
        cmd += ["-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo"]
    cmd += ["-t", f"{dur:.3f}", "-map", "0:v:0"]
    if has_audio:
        af = (
            f"atrim=start={rem:.3f}:duration={dur:.3f},asetpts=PTS-STARTPTS,"
            f"afade=t=in:st=0:d=0.05,afade=t=out:st={max(0.0, dur - 0.06):.3f}:d=0.06,"
            f"aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo"
        )
        cmd += ["-map", "0:a:0", "-af", af]
    else:
        cmd += ["-map", "1:a:0", "-af", f"atrim=0:{dur:.3f},asetpts=PTS-STARTPTS"]
    cmd += ["-vf", vf, *enc_flags, "-r", "30", "-fps_mode", "cfr", "-c:a", "aac", "-ar", "48000", "-ac", "2", "-b:a", "192k", out_path]
    res = scene_guard_render._run_ffmpeg(cmd, timeout=300)
    return res.returncode == 0 and os.path.isfile(out_path), res.stderr


def _master_audio_and_mux(
    assembled_mkv: str, timeline: list[tuple[float, dict[str, Any]]], total_dur: float,
    sfx_enabled: bool, music_path: str | None, music_volume: float,
    final_tmp: str, out_ext: str, tmp_dir: str,
) -> tuple[bool, str]:
    ffmpeg = engine_shared.resolve_ffmpeg()
    sfx_events: list[tuple[float, str]] = []
    if sfx_enabled:
        for t_start, it in timeline:
            sk = it.get("sfx", "none")
            if sk == "boom":
                sfx_events.append((max(0.0, t_start), "boom"))
            elif sk == "whoosh":
                sfx_events.append((max(0.0, t_start - 0.30), "whoosh"))
            elif sk == "riser":
                sfx_events.append((max(0.0, t_start - 2.10), "riser"))

    has_music = bool(music_path and os.path.isfile(music_path))
    faststart = ["-movflags", "+faststart"] if out_ext == ".mp4" else []
    if not sfx_events and not has_music:
        cmd = [ffmpeg, "-nostdin", "-v", "error", "-y", "-i", assembled_mkv, "-c", "copy", *faststart, final_tmp]
        res = scene_guard_render._run_ffmpeg(cmd, timeout=600, progress_range=(78, 98), seg_dur=total_dur)
        return res.returncode == 0 and os.path.isfile(final_tmp), res.stderr

    inputs = ["-i", assembled_mkv]
    next_idx = 1
    sfx_by_kind: dict[str, list[float]] = {}
    for ts, kind in sfx_events:
        sfx_by_kind.setdefault(kind, []).append(ts)
    sfx_input_idx: dict[str, int] = {}
    for kind in sorted(sfx_by_kind):
        wav_path = trailer_planner.synthesize_sfx_wav(kind, os.path.join(tmp_dir, f"sfx_{kind}.wav"))
        inputs += ["-i", wav_path]
        sfx_input_idx[kind] = next_idx
        next_idx += 1

    music_idx = -1
    if has_music and music_path:
        inputs += ["-stream_loop", "-1", "-i", music_path]
        music_idx = next_idx

    filters: list[str] = []
    mix_labels: list[str] = []
    if has_music:
        filters.append("[0:a]aresample=48000,aformat=channel_layouts=stereo,asplit=2[dlg_mix][dlg_sc]")
        mix_labels.append("[dlg_mix]")
        vol = max(0.05, min(1.0, float(music_volume)))
        fi, fo = min(0.8, total_dur * 0.2), min(1.5, total_dur * 0.3)
        filters.append(
            f"[{music_idx}:a]atrim=0:{total_dur:.3f},asetpts=PTS-STARTPTS,aresample=48000,"
            f"aformat=channel_layouts=stereo,volume={vol:.3f},afade=t=in:st=0:d={fi:.2f},"
            f"afade=t=out:st={max(0.0, total_dur - fo):.2f}:d={fo:.2f}[mus_bed]"
        )
        filters.append("[mus_bed][dlg_sc]sidechaincompress=threshold=0.04:ratio=6:attack=30:release=350[mus_ducked]")
        mix_labels.append("[mus_ducked]")
    else:
        filters.append("[0:a]aresample=48000,aformat=channel_layouts=stereo[dlg_mix]")
        mix_labels.append("[dlg_mix]")

    s_count = 0
    for kind, times in sfx_by_kind.items():
        inp = sfx_input_idx[kind]
        if len(times) == 1:
            pads = [f"[{inp}:a]"]
        else:
            pads = [f"[sfx_{kind}_{k}]" for k in range(len(times))]
            filters.append(f"[{inp}:a]asplit={len(times)}{''.join(pads)}")
        for pad, ts in zip(pads, times):
            ms = max(0, int(round(ts * 1000.0)))
            lbl = f"[sxm_{s_count}]"
            s_count += 1
            filters.append(
                f"{pad}aresample=48000,aformat=channel_layouts=stereo,volume=0.85,"
                f"adelay={ms}|{ms},apad=whole_dur={total_dur:.3f},atrim=0:{total_dur:.3f}{lbl}"
            )
            mix_labels.append(lbl)

    filters.append(f"{''.join(mix_labels)}amix=inputs={len(mix_labels)}:duration=first:normalize=0:dropout_transition=0,alimiter=limit=0.95[aout]")
    cmd = [
        ffmpeg, "-nostdin", "-v", "error", "-y", *inputs,
        "-filter_complex", ";".join(filters),
        "-map", "0:v:0", "-map", "[aout]", "-c:v", "copy",
        "-c:a", "aac", "-ar", "48000", "-ac", "2", "-b:a", "192k", *faststart, final_tmp,
    ]
    res = scene_guard_render._run_ffmpeg(cmd, timeout=900, progress_range=(78, 98), seg_dur=total_dur)
    return res.returncode == 0 and os.path.isfile(final_tmp), res.stderr


def render_trailer(
    video_path: str, clips: list[dict[str, Any]], *, output_dir: str | None = None,
    output_format: str = "mp4", sfx_enabled: bool = True, music_path: str | None = None,
    music_volume: float = 0.35, title_text: str = "",
) -> dict[str, Any]:
    """Render an editable storyboard into a uniform, glitch-free MP4 or MKV trailer."""
    if not video_path or not os.path.isfile(video_path):
        return {"ok": False, "error": "Video file not found."}
    if music_path and not os.path.isfile(music_path):
        return {"ok": False, "error": "Background music file not found."}
    valid_clips = _normalize_clips(clips)
    if not valid_clips:
        return {"ok": False, "error": "Storyboard has no valid clips to render."}

    info = scene_guard_render.probe_video_stream_info(video_path)
    cw, ch = _compute_canvas_size(int(info.get("width") or 1280), int(info.get("height") or 720))
    has_audio = bool(info.get("has_audio"))
    enc_name, enc_flags = scene_guard_render.choose_video_encoder("h264")
    out_ext = ".mkv" if str(output_format or "mp4").strip().lower() == "mkv" else ".mp4"
    stem = (title_text or trailer_engine.derive_default_title(video_path)).strip()
    safe_stem = "".join(c if c not in '<>:"/\\|?*' else "_" for c in stem).strip(" .") or "Trailer"
    dest_dir = output_dir if (output_dir and os.path.isdir(output_dir)) else os.path.dirname(os.path.abspath(video_path))
    os.makedirs(dest_dir, exist_ok=True)
    final_out = os.path.join(dest_dir, f"{safe_stem} [Trailer]{out_ext}")
    final_tmp = os.path.join(dest_dir, f"{safe_stem} [Trailer].tmp{out_ext}")

    tmp_dir = tempfile.mkdtemp(prefix="mm_trailer_")
    try:
        seg_paths: list[str] = []
        timeline: list[tuple[float, dict[str, Any]]] = []
        cursor = 0.0
        for idx, item in enumerate(valid_clips, start=1):
            if engine_shared.is_cancelled():
                return {"ok": False, "error": "Cancelled."}
            seg_path = os.path.join(tmp_dir, f"seg_{idx:03d}.mkv")
            if item["kind"] == "title_card":
                ok, err = _build_title_card_segment(item, cw, ch, enc_flags, seg_path, tmp_dir, idx)
            else:
                ok, err = _build_video_clip_segment(video_path, item, has_audio, cw, ch, enc_flags, seg_path)
            if not ok:
                return {"ok": False, "error": f"Failed rendering clip {idx}: {(err or '').strip()[:240]}"}
            seg_paths.append(seg_path)
            timeline.append((cursor, item))
            cursor += float(item["duration"])
            print(f"[PROGRESS] {5 + int(60 * idx / len(valid_clips))}", flush=True)

        list_txt = os.path.join(tmp_dir, "concat.txt")
        with open(list_txt, "w", encoding="utf-8", newline="\n") as f:
            for sp in seg_paths:
                escaped = sp.replace("\\", "/").replace("'", r"'\''")
                f.write(f"file '{escaped}'\n")
        assembled = os.path.join(tmp_dir, "assembled.mkv")
        cc = scene_guard_render._run_ffmpeg(
            [engine_shared.resolve_ffmpeg(), "-nostdin", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", list_txt, "-c", "copy", assembled],
            timeout=600,
        )
        if cc.returncode != 0 or not os.path.isfile(assembled):
            return {"ok": False, "error": f"Concat failed: {(cc.stderr or '').strip()[:240]}"}
        print("[PROGRESS] 78", flush=True)

        ok, err = _master_audio_and_mux(assembled, timeline, max(0.5, cursor), sfx_enabled, music_path, music_volume, final_tmp, out_ext, tmp_dir)
        if not ok:
            return {"ok": False, "error": "Cancelled." if engine_shared.is_cancelled() else f"Audio master failed: {(err or '').strip()[:240]}"}
        os.replace(final_tmp, final_out)
        print("[PROGRESS] 100", flush=True)
        return {"ok": True, "output_file": final_out, "duration": round(cursor, 2), "clip_count": len(valid_clips), "encoder": enc_name}
    finally:
        if os.path.isfile(final_tmp):
            try:
                os.remove(final_tmp)
            except OSError:
                pass
        shutil.rmtree(tmp_dir, ignore_errors=True)
