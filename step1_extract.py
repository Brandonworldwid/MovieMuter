import subprocess
import wave
import engine_shared


def _wav_is_near_silent(wav_path, peak_threshold=150):
    """Return True if a 16-bit PCM WAV file is essentially digital silence.

    Catches FFmpeg's silent success when pan=mono|c0=FC is run on a 2.1/quad/stereo
    stream that has no FC channel (exits 0 with -91 dBFS silence).
    """
    try:
        import numpy as np
        with wave.open(wav_path, "rb") as wf:
            if wf.getsampwidth() != 2:
                return False
            n_frames = wf.getnframes()
            if n_frames <= 0:
                return True
            sr = wf.getframerate() or 16000
            # Sample up to 10 evenly spaced 3-second windows across the file
            win_frames = min(n_frames, sr * 3)
            n_windows = min(10, max(1, n_frames // max(1, win_frames)))
            step = max(1, (n_frames - win_frames) // max(1, n_windows - 1)) if n_windows > 1 else 0
            max_peak = 0
            for k in range(n_windows):
                wf.setpos(min(k * step, max(0, n_frames - win_frames)))
                raw = wf.readframes(win_frames)
                if not raw:
                    continue
                arr = np.frombuffer(raw, dtype=np.int16)
                if arr.size:
                    pk = int(np.max(np.abs(arr.astype(np.int32))))
                    if pk > max_peak:
                        max_peak = pk
                    if max_peak >= peak_threshold:
                        return False
            return max_peak < peak_threshold
    except Exception:
        return False


def extract_audio(
    video_path,
    audio_output_path,
    stream_index=0,
    isolate_center=False,
    dialogue_boost=False,
    target_sr=16000,
    target_channels=1,
    audio_start_time=None,
):
    print(
        f"Starting extraction from {video_path} "
        f"(stream 0:a:{stream_index}, center_isolated={isolate_center}, dialogue_boost={dialogue_boost})...",
        flush=True,
    )

    if engine_shared.is_cancelled():
        print("INFO: Extraction cancelled before start.", flush=True)
        return False

    try:
        audio_map = f"0:a:{stream_index}"

        # Guard against high-PTS MPEG-TS / Blu-ray streams (e.g. start_time = 36000s):
        # first_pts=0 would pad 10 hours of silence into the WAV!
        use_first_pts_zero = True
        if audio_start_time is not None:
            try:
                st = float(audio_start_time)
                if st >= 30.0 or st < -2.0:
                    use_first_pts_zero = False
            except Exception:
                pass

        if use_first_pts_zero:
            af_filters = ["aresample=async=1:first_pts=0:max_soft_comp=0"]
        else:
            af_filters = ["aresample=async=1:max_soft_comp=0"]

        if isolate_center:
            af_filters.append("pan=mono|c0=FC")
        if dialogue_boost:
            # Trim sub-bass rumble & Nyquist-safe upper band (7kHz for 16kHz SR),
            # then gently boost quiet dialogue without amplifying silence into noise (m=4.0, t=0.02).
            lp_freq = min(7000, int(target_sr * 0.44))
            af_filters.extend([
                "highpass=f=80",
                f"lowpass=f={lp_freq}",
                "dynaudnorm=f=150:g=15:p=0.9:m=4.0:t=0.02",
            ])

        cmd = [
            engine_shared.resolve_ffmpeg(), "-y",
            "-i", video_path,
            "-map", audio_map,
            "-acodec", "pcm_s16le",
            "-ar", str(target_sr),
            "-ac", str(target_channels),
            "-af", ",".join(af_filters),
            audio_output_path,
        ]

        print(f"DEBUG: Running ffmpeg command: {' '.join(cmd)}", flush=True)

        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=engine_shared.SUBPROCESS_FLAGS,
        )
        engine_shared.register_active_process(proc)
        try:
            _, stderr_out = proc.communicate()
        finally:
            engine_shared.clear_active_process(proc)

        if engine_shared.is_cancelled():
            print("INFO: Audio extraction cancelled by user.", flush=True)
            return False

        if proc.returncode != 0 and isolate_center:
            print("WARNING: Center channel isolation failed. Falling back to full mix...", flush=True)
            return extract_audio(
                video_path,
                audio_output_path,
                stream_index=stream_index,
                isolate_center=False,
                dialogue_boost=dialogue_boost,
                target_sr=target_sr,
                target_channels=target_channels,
                audio_start_time=audio_start_time,
            )

        if proc.returncode != 0:
            print(f"ERROR: Audio extraction failed (code {proc.returncode})", flush=True)
            print(f"FFMPEG Error: {(stderr_out or '')[-800:]}", flush=True)
            return False

        # Verify extracted FC track isn't silent (happens on 2.1/quad or L/R-mixed 5.1)
        if isolate_center and _wav_is_near_silent(audio_output_path):
            print(
                "WARNING: Extracted center channel (FC) is silent (no dialogue in FC). "
                "Falling back to full mix...",
                flush=True,
            )
            return extract_audio(
                video_path,
                audio_output_path,
                stream_index=stream_index,
                isolate_center=False,
                dialogue_boost=dialogue_boost,
                target_sr=target_sr,
                target_channels=target_channels,
                audio_start_time=audio_start_time,
            )

        print(f"Success! Clean audio saved to: {audio_output_path}", flush=True)
        return True

    except Exception as e:
        print(f"Error extracting audio: {e}", flush=True)
        return False


if __name__ == "__main__":
    extract_audio("test_movie.mp4", "temp_audio.wav")
