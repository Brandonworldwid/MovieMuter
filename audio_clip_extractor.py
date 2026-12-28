"""Single-pass FFmpeg clip window extractor shared by Express Mode and CTC alignment.

Kept as a leaf module (depends only on stdlib, engine_shared, and step1_extract)
so express_mode, step3_mute, and phoneme_aligner avoid circular imports.
"""

import os
import subprocess
import threading
import wave

import engine_shared
import step1_extract


def _normalize_clip_intervals(windows, sr):
    """Convert (ws, we) windows into sorted disjoint frame intervals.

    Returns list of tuples: (f0, f1, orig_start, orig_end).
    """
    raw = []
    for ws, we in windows:
        try:
            s = max(0.0, float(ws))
            e = float(we)
        except (TypeError, ValueError):
            continue
        if e <= s:
            continue
        f0 = max(0, int(round(s * sr)))
        f1 = int(round(e * sr))
        if f1 > f0:
            raw.append((f0, f1, s, e))
    if not raw:
        return []
    raw.sort(key=lambda item: (item[0], item[1]))
    merged = [list(raw[0])]
    for f0, f1, s, e in raw[1:]:
        if f0 <= merged[-1][1]:
            if f1 > merged[-1][1]:
                merged[-1][1] = f1
            if e > merged[-1][3]:
                merged[-1][3] = e
        else:
            merged.append([f0, f1, s, e])
    return [tuple(item) for item in merged]


def _stop_ffmpeg_process(proc):
    """Close stdout and terminate an active FFmpeg streaming process cleanly."""
    try:
        if proc.stdout:
            proc.stdout.close()
    except OSError:
        pass
    if proc.poll() is None:
        try:
            proc.terminate()
            proc.wait(timeout=3)
        except (OSError, subprocess.SubprocessError):
            try:
                proc.kill()
                proc.wait(timeout=2)
            except (OSError, subprocess.SubprocessError):
                pass


def _remove_file_quietly(path):
    """Remove a temporary output file if it exists, ignoring OS cleanup errors."""
    try:
        if path and os.path.exists(path):
            os.remove(path)
    except OSError:
        pass


def _build_clip_ffmpeg_cmd(
    video_path, stream_index, sr, channels,
    stereo_for_demucs, isolate_center, dialogue_boost, audio_start_time,
):
    """Build the single-pass FFmpeg command streaming raw s16le PCM to stdout."""
    # Guard against high-PTS MPEG-TS / Blu-ray streams (e.g. start_time = 36000s)
    use_first_pts_zero = True
    if audio_start_time is not None:
        try:
            st = float(audio_start_time)
            if st >= 30.0 or st < -2.0:
                use_first_pts_zero = False
        except (TypeError, ValueError):
            pass

    af = [
        "aresample=async=1:first_pts=0:max_soft_comp=0" if use_first_pts_zero else "aresample=async=1:max_soft_comp=0",
        f"aresample={sr}",
    ]
    if stereo_for_demucs:
        af.append("aformat=channel_layouts=stereo")
    elif isolate_center:
        af.append("pan=mono|c0=FC")
    else:
        af.append("aformat=channel_layouts=mono")

    if dialogue_boost:
        af.extend(["highpass=f=80", f"lowpass=f={min(7000, int(sr * 0.44))}", "dynaudnorm=f=150:g=15:p=0.9:m=4.0:t=0.02"])

    return [
        engine_shared.resolve_ffmpeg(), "-nostdin", "-y", "-v", "error",
        "-i", video_path, "-map", f"0:a:{int(stream_index)}", "-vn", "-sn", "-dn",
        "-af", ",".join(af), "-f", "s16le", "-acodec", "pcm_s16le",
        "-ar", str(sr), "-ac", str(channels), "pipe:1",
    ]


def _stream_clips_to_wav(proc, output_wav, intervals, sr, channels, gap_frames):
    """Consume raw PCM from proc.stdout and write requested clips to output_wav."""
    frame_bytes = channels * 2
    silence_bytes = b"\x00" * (gap_frames * frame_bytes)
    clip_map = []
    early_stopped = False
    cancelled = False
    out_frames = 0
    cur_frame = 0
    win_idx = 0
    clip_started_out = None
    clip_written = 0
    leftover = b""

    with wave.open(output_wav, "wb") as out_wf:
        out_wf.setnchannels(channels)
        out_wf.setsampwidth(2)
        out_wf.setframerate(sr)

        while True:
            if engine_shared.is_cancelled():
                cancelled = True
                break
            raw = proc.stdout.read(65536)
            if not raw:
                break
            data = leftover + raw if leftover else raw
            usable = (len(data) // frame_bytes) * frame_bytes
            leftover = data[usable:]
            if usable == 0:
                continue

            chunk_frames = usable // frame_bytes
            chunk_pos = 0
            while chunk_pos < chunk_frames and win_idx < len(intervals):
                f0, f1, orig_s, orig_e = intervals[win_idx]
                stream_pos = cur_frame + chunk_pos
                if stream_pos < f0:
                    chunk_pos += min(f0 - stream_pos, chunk_frames - chunk_pos)
                    continue

                if clip_started_out is None:
                    if clip_map and gap_frames > 0:
                        out_wf.writeframesraw(silence_bytes)
                        out_frames += gap_frames
                    clip_started_out = out_frames
                    clip_written = 0

                take = min(f1 - stream_pos, chunk_frames - chunk_pos)
                out_wf.writeframesraw(data[chunk_pos * frame_bytes : (chunk_pos + take) * frame_bytes])
                out_frames += take
                clip_written += take
                chunk_pos += take

                if stream_pos + take >= f1:
                    clip_map.append({
                        "concat_start": round(clip_started_out / float(sr), 4),
                        "concat_end": round((clip_started_out + clip_written) / float(sr), 4),
                        "orig_start": float(orig_s),
                        "orig_end": float(orig_e),
                    })
                    clip_started_out = None
                    clip_written = 0
                    win_idx += 1

            cur_frame += chunk_frames
            if win_idx >= len(intervals):
                early_stopped = True
                break

        if not cancelled and clip_started_out is not None and clip_written > 0:
            _, _, orig_s, _ = intervals[win_idx]
            actual_dur = clip_written / float(sr)
            clip_map.append({
                "concat_start": round(clip_started_out / float(sr), 4),
                "concat_end": round((clip_started_out + clip_written) / float(sr), 4),
                "orig_start": float(orig_s),
                "orig_end": round(orig_s + actual_dur, 4),
            })

    return clip_map, out_frames, early_stopped, cancelled


def extract_express_clips_wav(
    video_path, output_wav, windows, stream_index=0, stereo_for_demucs=False,
    isolate_center=False, dialogue_boost=False, audio_start_time=None,
    gap_sec=0.50, batch_size=45,
):
    """Extract only padded windows into a compact concatenated PCM WAV in one pass.

    Streams raw s16le PCM from a single FFmpeg process, skipping frames outside
    requested windows, inserting exact silence gaps between clips, and stopping
    FFmpeg early once the last window finishes.

    Returns (ok: bool, clip_map: list[dict]) where each clip_map entry has
    concat_start, concat_end, orig_start, orig_end.
    """
    _ = batch_size  # kept for signature compatibility
    if not windows or not video_path or not os.path.exists(video_path):
        return False, []
    if engine_shared.is_cancelled():
        return False, []

    sr = 44100 if stereo_for_demucs else 16000
    channels = 2 if stereo_for_demucs else 1
    gap_frames = int(round(max(0.0, float(gap_sec)) * sr))
    intervals = _normalize_clip_intervals(windows, sr)
    if not intervals:
        return False, []

    cmd = _build_clip_ffmpeg_cmd(
        video_path, stream_index, sr, channels,
        stereo_for_demucs, isolate_center, dialogue_boost, audio_start_time,
    )

    proc = None
    stderr_thread = None
    stderr_tail = []
    stderr_lock = threading.Lock()

    def _drain_stderr(pipe):
        try:
            while True:
                chunk = pipe.read(4096)
                if not chunk:
                    break
                with stderr_lock:
                    stderr_tail.append(chunk)
                    if len(stderr_tail) > 16:
                        del stderr_tail[0]
        except OSError:
            pass

    try:
        out_dir = os.path.dirname(os.path.abspath(output_wav))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)

        proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            creationflags=engine_shared.SUBPROCESS_FLAGS,
        )
        engine_shared.register_active_process(proc)
        stderr_thread = threading.Thread(target=_drain_stderr, args=(proc.stderr,), daemon=True)
        stderr_thread.start()

        clip_map, out_frames, early_stopped, cancelled = _stream_clips_to_wav(
            proc, output_wav, intervals, sr, channels, gap_frames
        )

        if early_stopped or cancelled:
            _stop_ffmpeg_process(proc)
        else:
            try:
                proc.wait(timeout=30)
            except (OSError, subprocess.SubprocessError):
                _stop_ffmpeg_process(proc)

        stderr_thread.join(timeout=2.0)
        with stderr_lock:
            err_msg = b"".join(stderr_tail).decode("utf-8", errors="replace").strip()[-400:]

        if cancelled or engine_shared.is_cancelled():
            _remove_file_quietly(output_wav)
            return False, []

        ok = (
            (early_stopped or proc.returncode == 0)
            and bool(clip_map)
            and out_frames > 0
            and os.path.isfile(output_wav)
            and os.path.getsize(output_wav) > 44
        )
        if not ok:
            _remove_file_quietly(output_wav)
            if isolate_center and not stereo_for_demucs and not engine_shared.is_cancelled():
                print("WARNING: Express center channel extraction failed. Retrying full mix...", flush=True)
                return extract_express_clips_wav(
                    video_path, output_wav, windows,
                    stream_index=stream_index, stereo_for_demucs=False,
                    isolate_center=False, dialogue_boost=dialogue_boost,
                    audio_start_time=audio_start_time, gap_sec=gap_sec, batch_size=batch_size,
                )
            if err_msg:
                print(f"WARNING: Express clip extraction failed: {err_msg}", flush=True)
            return False, []

        if isolate_center and not stereo_for_demucs and step1_extract._wav_is_near_silent(output_wav):
            print("WARNING: Express extracted center channel (FC) is silent. Retrying full mix...", flush=True)
            return extract_express_clips_wav(
                video_path, output_wav, windows,
                stream_index=stream_index, stereo_for_demucs=False,
                isolate_center=False, dialogue_boost=dialogue_boost,
                audio_start_time=audio_start_time, gap_sec=gap_sec, batch_size=batch_size,
            )

        return True, clip_map
    except Exception as exc:
        if proc is not None:
            _stop_ffmpeg_process(proc)
        if stderr_thread is not None:
            stderr_thread.join(timeout=2.0)
        _remove_file_quietly(output_wav)
        print(f"WARNING: Express clip extraction error: {exc}", flush=True)
        return False, []
    finally:
        if proc is not None:
            engine_shared.clear_active_process(proc)
            try:
                if proc.stderr:
                    proc.stderr.close()
            except OSError:
                pass
