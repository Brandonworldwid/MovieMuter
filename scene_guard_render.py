"""Smart Segment Re-Encode, Cut/Skip, and EDL/Chapter renderer for Visual Scene Guard."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import threading
from typing import Any

import engine_shared
import scene_guard_subs as subs

_NVENC_CACHE: dict[str, bool] = {}


def _run_ffmpeg(
    cmd: list[str],
    timeout: int = 3600,
    progress_range: tuple[int, int] | None = None,
    seg_dur: float = 0.0,
) -> subprocess.CompletedProcess[str]:
    run_cmd = list(cmd)
    if progress_range is not None and seg_dur > 0.0 and len(run_cmd) >= 2:
        run_cmd = run_cmd[:-1] + ["-progress", "pipe:1", "-nostats", run_cmd[-1]]
    proc = subprocess.Popen(run_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace", creationflags=engine_shared.SUBPROCESS_FLAGS)
    engine_shared.register_active_process(proc)
    err_lines: list[str] = []

    def _drain_err() -> None:
        try:
            for el in proc.stderr or ():
                err_lines.append(el)
                if len(err_lines) > 64:
                    del err_lines[0]
        except OSError:
            pass

    err_t = threading.Thread(target=_drain_err, daemon=True)
    err_t.start()
    last_pct = -1
    p_lo, p_hi = progress_range if progress_range is not None else (0, 0)
    try:
        for line in proc.stdout or ():
            if engine_shared.is_cancelled():
                proc.terminate()
                break
            if progress_range is not None and seg_dur > 0.0 and line.startswith(("out_time_us=", "out_time_ms=")):
                raw_val = line.split("=", 1)[1].strip()
                try:
                    us = int(raw_val)
                except ValueError:
                    continue
                frac = min(1.0, max(0.0, (us / 1_000_000.0) / max(seg_dur, 0.1)))
                pct = p_lo + int(frac * (p_hi - p_lo))
                if pct > last_pct:
                    last_pct = pct
                    print(f"[PROGRESS] {pct}", flush=True)
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)
        return subprocess.CompletedProcess(run_cmd, -1, "", "FFmpeg timed out.")
    finally:
        engine_shared.clear_active_process(proc)
        err_t.join(timeout=2.0)
    return subprocess.CompletedProcess(run_cmd, proc.returncode, "", "".join(err_lines))


def probe_video_stream_info(video_path: str) -> dict[str, Any]:
    """Probe codec, auto-rotated resolution, pix_fmt, duration, and audio presence."""
    cmd = [
        engine_shared.resolve_ffprobe(), "-v", "error",
        "-show_entries", "stream=codec_type,codec_name,width,height,pix_fmt:stream_tags=rotate:stream_side_data=rotation:format=duration",
        "-of", "json", video_path,
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace", timeout=20, creationflags=engine_shared.SUBPROCESS_FLAGS)
    data = json.loads(res.stdout or "{}") if res.returncode == 0 else {}
    v_stream = next((s for s in (data.get("streams") or []) if s.get("codec_type") == "video"), {})
    w = int(v_stream.get("width") or 1280)
    h = int(v_stream.get("height") or 720)
    rot = 0
    tags = v_stream.get("tags") or {}
    if tags.get("rotate") is not None:
        try:
            rot = int(round(float(tags["rotate"])))
        except (TypeError, ValueError):
            rot = 0
    for sd in (v_stream.get("side_data_list") or []):
        if sd.get("rotation") is not None:
            try:
                rot = int(round(float(sd["rotation"])))
            except (TypeError, ValueError):
                pass
    if abs(rot) % 180 == 90:
        w, h = h, w
    has_audio = any(s.get("codec_type") == "audio" for s in (data.get("streams") or []))
    return {
        "codec": str(v_stream.get("codec_name") or "h264").lower(),
        "width": w,
        "height": h,
        "pix_fmt": str(v_stream.get("pix_fmt") or "yuv420p"),
        "duration": float((data.get("format") or {}).get("duration") or 0.0),
        "has_audio": has_audio,
    }


def _nvenc_usable(encoder: str) -> bool:
    if encoder in _NVENC_CACHE:
        return _NVENC_CACHE[encoder]
    cmd = [engine_shared.resolve_ffmpeg(), "-nostdin", "-v", "error", "-f", "lavfi", "-i", "color=black:s=256x256:d=0.1", "-c:v", encoder, "-f", "null", "-"]
    try:
        ok = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15, creationflags=engine_shared.SUBPROCESS_FLAGS).returncode == 0
    except (OSError, subprocess.SubprocessError):
        ok = False
    _NVENC_CACHE[encoder] = ok
    return ok


def choose_video_encoder(source_codec: str) -> tuple[str, list[str]]:
    """Select NVENC H.264/HEVC when usable, else libx264/libx265."""
    is_hevc = source_codec.lower() in ("hevc", "h265")
    nvenc = "hevc_nvenc" if is_hevc else "h264_nvenc"
    if _nvenc_usable(nvenc):
        return nvenc, ["-c:v", nvenc, "-preset", "p4", "-cq", "20", "-pix_fmt", "yuv420p"]
    sw = "libx265" if is_hevc else "libx264"
    return sw, ["-c:v", sw, "-preset", "fast", "-crf", "19", "-pix_fmt", "yuv420p"]


def _pixel_box(box: list[float], w: int, h: int) -> tuple[int, int, int, int]:
    bx = max(0, min(w - 16, int(round(float(box[0]) * w)) & ~1))
    by = max(0, min(h - 16, int(round(float(box[1]) * h)) & ~1))
    bw = max(16, min(w - bx, int(round(float(box[2]) * w)) & ~1))
    bh = max(16, min(h - by, int(round(float(box[3]) * h)) & ~1))
    return bx, by, bw, bh


def _collect_segment_ops(
    seg_start: float, seg_end: float, seg_scenes: list[dict[str, Any]], width: int, height: int,
) -> tuple[list[tuple[int, int, int, int, float, float]], list[tuple[float, float]], list[tuple[float, float]], list[tuple[float, float]]]:
    seg_dur = max(0.05, seg_end - seg_start)
    box_ops: list[tuple[int, int, int, int, float, float]] = []
    full_spans: list[tuple[float, float]] = []
    blk_spans: list[tuple[float, float]] = []
    mute_spans: list[tuple[float, float]] = []
    frame_area = max(float(width * height), 1.0)
    for sc in seg_scenes:
        ls = max(0.0, float(sc["start"]) - seg_start)
        le = min(seg_dur, float(sc["end"]) - seg_start)
        if le <= ls + 0.02:
            continue
        act = sc["action"]
        if act == "box_blur" and sc.get("boxes"):
            bx, by, bw, bh = _pixel_box(sc["boxes"][0], width, height)
            if (bw * bh) / frame_area < 0.65:
                box_ops.append((bx, by, bw, bh, ls, le))
            else:
                full_spans.append((ls, le))
        elif act == "full_blur":
            full_spans.append((ls, le))
        elif act == "blackout":
            blk_spans.append((ls, le))
            if sc.get("mute_audio", True):
                mute_spans.append((ls, le))
    return box_ops, full_spans, blk_spans, mute_spans


def build_visual_filter_for_segment(
    seg_start: float,
    seg_end: float,
    seg_scenes: list[dict[str, Any]],
    width: int,
    height: int,
    in_label: str = "0:v",
    out_label: str = "vout",
) -> tuple[str, str]:
    """Build O(1) shared-blur FFmpeg filtergraph and audio mute chain for a segment."""
    seg_dur = max(0.05, seg_end - seg_start)
    box_ops, full_spans, blk_spans, mute_spans = _collect_segment_ops(seg_start, seg_end, seg_scenes, width, height)
    if not box_ops and not full_spans and not blk_spans:
        a_af = f"volume=enable='{'+'.join(f'between(t,{s:.3f},{e:.3f})' for s, e in mute_spans)}':volume=0" if mute_spans else ""
        return "", a_af

    pfx = in_label.replace(":", "")
    v_parts: list[str] = []
    cur = in_label
    step = 0
    dw, dh = max(6, (width // 32) & ~1), max(6, (height // 32) & ~1)

    if box_ops or full_spans:
        full_covers_all = (not box_ops and len(full_spans) == 1 and full_spans[0][0] <= 0.05 and full_spans[0][1] >= seg_dur - 0.05)
        if full_covers_all:
            nxt = f"{pfx}_v{step}"
            v_parts.append(f"[{cur}]scale={dw}:{dh}:flags=area,scale={width}:{height}:flags=bilinear[{nxt}]")
            cur = nxt
            step += 1
        else:
            n_br = len(box_ops) + (1 if full_spans else 0)
            v_parts.append(f"[{cur}]split=2[{pfx}_base][{pfx}_bsrc]")
            blur_chain = f"[{pfx}_bsrc]scale={dw}:{dh}:flags=area,scale={width}:{height}:flags=bilinear"
            if n_br == 1:
                bl_tags = [f"{pfx}_bl0"]
                v_parts.append(f"{blur_chain}[{bl_tags[0]}]")
            else:
                bl_tags = [f"{pfx}_bl{i}" for i in range(n_br)]
                v_parts.append(f"{blur_chain},split={n_br}" + "".join(f"[{t}]" for t in bl_tags))
            cur = f"{pfx}_base"
            b_idx = 0
            for bx, by, bw, bh, ls, le in box_ops:
                bt = bl_tags[b_idx]
                ct = f"{pfx}_bc{b_idx}"
                nxt = f"{pfx}_v{step}"
                v_parts.append(f"[{bt}]crop={bw}:{bh}:{bx}:{by}[{ct}];[{cur}][{ct}]overlay={bx}:{by}:enable='between(t,{ls:.3f},{le:.3f})'[{nxt}]")
                cur = nxt
                b_idx += 1
                step += 1
            if full_spans:
                expr = "+".join(f"between(t,{ls:.3f},{le:.3f})" for ls, le in full_spans)
                nxt = f"{pfx}_v{step}"
                v_parts.append(f"[{cur}][{bl_tags[b_idx]}]overlay=0:0:enable='{expr}'[{nxt}]")
                cur = nxt
                step += 1

    if blk_spans:
        expr = "+".join(f"between(t,{ls:.3f},{le:.3f})" for ls, le in blk_spans)
        nxt = f"{pfx}_v{step}"
        v_parts.append(f"[{cur}]drawbox=x=0:y=0:w=iw:h=ih:color=black@1:t=fill:enable='{expr}'[{nxt}]")
        cur = nxt

    last_tag = f"[{cur}]"
    v_parts[-1] = v_parts[-1][: -len(last_tag)] + f"[{out_label}]"
    a_af = f"volume=enable='{'+'.join(f'between(t,{s:.3f},{e:.3f})' for s, e in mute_spans)}':volume=0" if mute_spans else ""
    return ";".join(v_parts), a_af


def _rm_quiet(path: str) -> None:
    try:
        if os.path.exists(path):
            os.remove(path)
    except OSError:
        pass


def _export_edl_and_chapters(video_path: str, out_mkv: str, scenes: list[dict[str, Any]], duration: float) -> tuple[bool, str]:
    meta_fd, meta_path = tempfile.mkstemp(prefix="mm_sg_chap_", suffix=".txt")
    tmp_mkv = f"{os.path.splitext(out_mkv)[0]}.tmp.mkv"
    try:
        with os.fdopen(meta_fd, "w", encoding="utf-8") as f:
            f.write(subs.build_ffmetadata_chapters(scenes, duration))
        cmd = [engine_shared.resolve_ffmpeg(), "-nostdin", "-y", "-v", "error", "-i", video_path, "-i", meta_path, "-map", "0", "-map_metadata", "1", "-map_chapters", "1", "-c", "copy", tmp_mkv]
        res = _run_ffmpeg(cmd, progress_range=(12, 96), seg_dur=duration)
        if res.returncode == 0 and os.path.isfile(tmp_mkv):
            os.replace(tmp_mkv, out_mkv)
            return True, ""
        return False, (res.stderr or "Chapter mux failed")[-300:]
    finally:
        _rm_quiet(meta_path)
        _rm_quiet(tmp_mkv)


def _render_single_pass(video_path: str, out_mkv: str, scenes: list[dict[str, Any]], info: dict[str, Any], enc_args: list[str]) -> tuple[bool, str]:
    v_fc, a_af = build_visual_filter_for_segment(0.0, info["duration"], scenes, info["width"], info["height"])
    tmp_mkv = f"{os.path.splitext(out_mkv)[0]}.tmp.mkv"
    cmd = [engine_shared.resolve_ffmpeg(), "-nostdin", "-y", "-v", "error", "-i", video_path]
    if v_fc:
        cmd.extend(["-filter_complex", v_fc, "-map", "[vout]"])
    else:
        cmd.extend(["-map", "0:v:0"])
    if info["has_audio"]:
        cmd.extend(["-map", "0:a:0"])
        cmd.extend(["-af", a_af, "-c:a", "aac", "-b:a", "192k"] if a_af else ["-c:a", "copy"])
    cmd.extend(["-fps_mode", "passthrough"])
    cmd.extend(enc_args + [tmp_mkv])
    res = _run_ffmpeg(cmd, progress_range=(12, 96), seg_dur=info["duration"])
    if res.returncode == 0 and os.path.isfile(tmp_mkv):
        os.replace(tmp_mkv, out_mkv)
        return True, ""
    _rm_quiet(tmp_mkv)
    return False, (res.stderr or "Single-pass render failed")[-300:]


def _render_with_cuts(video_path: str, out_mkv: str, scenes: list[dict[str, Any]], info: dict[str, Any], enc_args: list[str]) -> tuple[bool, list[tuple[float, float]], str]:
    dur = info["duration"]
    cuts = subs.merge_ranges([(sc["start"], sc["end"]) for sc in scenes if sc["action"] == "cut"])
    keeps: list[tuple[float, float]] = []
    cur = 0.0
    for cs, ce in cuts:
        if cs > cur + 0.05:
            keeps.append((cur, cs))
        cur = max(cur, ce)
    if cur < dur - 0.05:
        keeps.append((cur, dur))
    if not keeps:
        return False, cuts, "Cut ranges remove the entire video."

    fc_parts: list[str] = []
    c_inputs: list[str] = []
    for i, (ks, ke) in enumerate(keeps):
        seg_sc = [s for s in scenes if s["action"] != "cut" and s["end"] > ks and s["start"] < ke]
        fc_parts.append(f"[0:v]trim=start={ks:.4f}:end={ke:.4f},setpts=PTS-STARTPTS[kv{i}]")
        v_sub, a_sub = build_visual_filter_for_segment(ks, ke, seg_sc, info["width"], info["height"], in_label=f"kv{i}", out_label=f"kvf{i}")
        if v_sub:
            fc_parts.append(v_sub)
            v_tag = f"[kvf{i}]"
        else:
            v_tag = f"[kv{i}]"
        if info["has_audio"]:
            a_chain = f"[0:a]atrim=start={ks:.4f}:end={ke:.4f},asetpts=PTS-STARTPTS" + (f",{a_sub}" if a_sub else "") + f"[ka{i}]"
            fc_parts.append(a_chain)
            c_inputs.append(f"{v_tag}[ka{i}]")
        else:
            c_inputs.append(v_tag)
    fc_parts.append("".join(c_inputs) + f"concat=n={len(keeps)}:v=1:a={1 if info['has_audio'] else 0}[vout]" + ("[aout]" if info["has_audio"] else ""))

    tmp_mkv = f"{os.path.splitext(out_mkv)[0]}.tmp.mkv"
    cmd = [engine_shared.resolve_ffmpeg(), "-nostdin", "-y", "-v", "error", "-i", video_path, "-filter_complex", ";".join(fc_parts), "-map", "[vout]"]
    cmd.extend(enc_args)
    if info["has_audio"]:
        cmd.extend(["-map", "[aout]", "-c:a", "aac", "-b:a", "192k"])
    cmd.append(tmp_mkv)
    res = _run_ffmpeg(cmd, progress_range=(12, 96), seg_dur=max(0.1, sum(ke - ks for ks, ke in keeps)))
    if res.returncode == 0 and os.path.isfile(tmp_mkv):
        os.replace(tmp_mkv, out_mkv)
        return True, cuts, ""
    if os.path.exists(tmp_mkv):
        os.remove(tmp_mkv)
    return False, cuts, (res.stderr or "Cut render failed")[-300:]


def apply_scene_guard(
    video_path: str,
    scenes: list[dict[str, Any]],
    output_dir: str | None = None,
    export_edl: bool = True,
    shift_subtitles: bool = True,
) -> dict[str, Any]:
    """Apply Scene Guard actions (EDL/chapters, Smart GOP Blur/Blackout, or Cut+SRT shift)."""
    if not os.path.isfile(video_path):
        raise FileNotFoundError(f"Video file not found: {video_path}")
    info = probe_video_stream_info(video_path)
    active = subs.normalize_scene_actions(scenes, duration=info["duration"])
    if not active:
        return {"ok": False, "error": "No active scenes selected to apply."}

    stem = os.path.splitext(os.path.basename(video_path))[0]
    out_dir = output_dir or os.path.dirname(os.path.abspath(video_path))
    os.makedirs(out_dir, exist_ok=True)
    out_mkv = os.path.join(out_dir, f"{stem} [SceneGuard].mkv")
    edl_path = ""
    if export_edl:
        edl_path = subs.export_scene_guard_edl(active, os.path.join(out_dir, f"{stem} [SceneGuard].edl"))

    has_cut = any(s["action"] == "cut" for s in active)
    has_visual = any(s["action"] in ("box_blur", "full_blur", "blackout") for s in active)
    enc_name, enc_args = choose_video_encoder(info["codec"])
    print("[PROGRESS] 10", flush=True)
    srt_result = None
    if has_cut:
        ok, cuts, err = _render_with_cuts(video_path, out_mkv, active, info, enc_args)
        if ok and shift_subtitles:
            sidecar = os.path.splitext(video_path)[0] + ".srt"
            if os.path.isfile(sidecar):
                srt_result = subs.shift_srt_for_cuts(sidecar, os.path.join(out_dir, f"{stem} [SceneGuard].srt"), cuts)
    elif has_visual:
        ok, err = _render_single_pass(video_path, out_mkv, active, info, enc_args)
    else:
        ok, err = _export_edl_and_chapters(video_path, out_mkv, active, info["duration"])
    print("[PROGRESS] 100", flush=True)
    if not ok:
        return {"ok": False, "error": err, "edl_path": edl_path}
    return {
        "ok": True, "output_file": out_mkv, "edl_path": edl_path,
        "shifted_srt": srt_result["path"] if srt_result else "", "encoder": enc_name if (has_cut or has_visual) else "copy",
    }
