import hashlib
import json
import math
import os
import re
import subprocess
import tempfile

import engine_shared


def format_timestamp(seconds, fmt="srt"):
    """Formats seconds into standard subtitle timestamps with exact integer rounding.
    SRT: HH:MM:SS,mmm
    VTT: HH:MM:SS.mmm
    ASS: H:MM:SS.cc
    """
    if seconds is None or not isinstance(seconds, (int, float)) or not math.isfinite(seconds) or seconds < 0:
        seconds = 0.0

    if fmt == "ass":
        total_cs = max(0, int(round(seconds * 100)))
        total_secs, centis = divmod(total_cs, 100)
        hrs, rem = divmod(total_secs, 3600)
        mins, secs = divmod(rem, 60)
        return f"{hrs:01d}:{mins:02d}:{secs:02d}.{centis:02d}"

    total_ms = max(0, int(round(seconds * 1000)))
    total_secs, millis = divmod(total_ms, 1000)
    hrs, rem = divmod(total_secs, 3600)
    mins, secs = divmod(rem, 60)

    if fmt == "vtt":
        return f"{hrs:02d}:{mins:02d}:{secs:02d}.{millis:03d}"
    return f"{hrs:02d}:{mins:02d}:{secs:02d},{millis:03d}"


_MUSIC_CHARS = ("♪", "♫", "♬", "♩", "🎶", "🎵")
_BRACKET_NOISE_RE = re.compile(
    r"^[\(\[\{\*~][^\)\]\}\*~]*\b("
    r"music|applause|cheering|laughter|laughs?|laughing|groans?|sighs?|gasps?|"
    r"screaming|singing|sound\s+effects?|bell\s+rings?|chimes?|instrumental|"
    r"upbeat\s+music|dramatic\s+music|soft\s+music|background\s+music"
    r")\b[^\(\[\{\*~]*[\)\]\}\*~]$",
    re.IGNORECASE,
)
_BARE_NOISE_RE = re.compile(
    r"^\s*[\(\[\{]?(?:music|applause|cheering|upbeat music|dramatic music|soft music|instrumental|background music)[\)\]\}]?\s*$",
    re.IGNORECASE,
)


def is_music_or_noise(text):
    """Checks if a transcribed segment is purely music notes, background noise, or sound effects.

    Uses word boundaries and single-bracket spans so real dialogue like '(Isabella!)'
    or '[Door slams] Turn down that music! [Sighs]' is never mistakenly deleted.
    """
    if not text:
        return True

    clean = text.strip()
    if not clean:
        return True

    if any(ch in clean for ch in _MUSIC_CHARS):
        cleaned_no_music = re.sub(r"[♪♫♬♩🎶🎵\s]", "", clean)
        starts_or_ends_note = clean.startswith(_MUSIC_CHARS) or clean.endswith(_MUSIC_CHARS)
        if not cleaned_no_music or len(cleaned_no_music) < 8 or starts_or_ends_note:
            return True

    if _BRACKET_NOISE_RE.fullmatch(clean):
        return True

    if _BARE_NOISE_RE.search(clean):
        return True

    if re.fullmatch(r"[\.\,\-\_\!\?\s\(\)\[\]]+", clean):
        return True

    return False


def calculate_reading_time(text, language="en", base_cps=15.0):
    """Calculates estimated comfortable reading duration in seconds."""
    clean_text = re.sub(r"\s+", " ", (text or "").strip())
    if not clean_text:
        return 1.0

    if language in ("ko", "ja", "zh"):
        est_duration = 0.35 + (len(clean_text) / 9.0)
    else:
        est_duration = 0.30 + (len(clean_text) / base_cps)

    return max(1.2, est_duration)


def apply_smart_reading_padding(
    segments,
    min_gap_between_subs=0.08,
    max_end_padding=1.2,
    language="en",
    auto_padding=True,
):
    """Extends subtitle reading duration safely while strictly preventing overlaps."""
    if not segments:
        return []

    # Drop empty cues upfront so lookahead indexing is always accurate
    clean_segs = [
        {"start": float(s["start"]), "end": float(s["end"]), "text": (s.get("text") or "").strip()}
        for s in segments
        if (s.get("text") or "").strip()
    ]
    if not clean_segs:
        return []

    processed = []
    n = len(clean_segs)
    for i, seg in enumerate(clean_segs):
        start = max(0.0, seg["start"])
        end = seg["end"]
        text = seg["text"]

        if end <= start:
            end = start + 0.5

        if auto_padding:
            speech_duration = end - start
            reading_duration_needed = calculate_reading_time(text, language=language)
            needed_pad = reading_duration_needed - speech_duration
            pad_to_add = min(needed_pad, max_end_padding) if needed_pad > 0 else 0.20
            end = end + pad_to_add

        # Strictly clamp against next subtitle start regardless of auto_padding
        if i + 1 < n:
            next_start = max(0.0, clean_segs[i + 1]["start"])
            max_allowed_end = next_start - min_gap_between_subs
            if end > max_allowed_end:
                end = max(start + 0.1, max_allowed_end) if next_start > start + 0.1 else max(start + 0.05, next_start)

        processed.append({
            "id": i + 1,
            "start": start,
            "end": end,
            "text": text,
        })

    return processed


_CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]")


def _is_mostly_cjk(text):
    if not text:
        return False
    cjk_count = len(_CJK_RE.findall(text))
    return cjk_count >= max(2, len(text) * 0.35)


def wrap_subtitle_text(text, max_line_width=42, max_lines=2):
    """Breaks long subtitle text into clean, balanced lines (handles both Latin and CJK)."""
    text = re.sub(r"\s+", " ", (text or "").strip())
    if not text:
        return ""

    # CJK (Japanese/Chinese/Korean without spaces): wrap by characters at ~20 chars/line
    if _is_mostly_cjk(text) and " " not in text:
        cjk_width = min(20, max_line_width)
        if len(text) <= cjk_width:
            return text
        if max_lines == 2 and len(text) <= cjk_width * 2:
            mid = (len(text) + 1) // 2
            return f"{text[:mid]}\n{text[mid:]}"
        lines = [text[i : i + cjk_width] for i in range(0, len(text), cjk_width)]
        if len(lines) > max_lines:
            lines = lines[: max_lines - 1] + ["".join(lines[max_lines - 1 :])]
        return "\n".join(lines)

    if len(text) <= max_line_width:
        return text

    words = text.split(" ")
    if len(words) == 1:
        return text

    # Balanced 2-line split near midpoint when text fits cleanly into 2 lines
    if max_lines == 2 and len(text) <= max_line_width * 2:
        best_split = None
        best_diff = 10**9
        for k in range(1, len(words)):
            l1 = " ".join(words[:k])
            l2 = " ".join(words[k:])
            if len(l1) <= max_line_width and len(l2) <= max_line_width:
                diff = abs(len(l1) - len(l2))
                if diff < best_diff:
                    best_diff = diff
                    best_split = (l1, l2)
        if best_split is not None:
            return f"{best_split[0]}\n{best_split[1]}"

    # Greedy fallback for extra-long lines
    lines = []
    current_line = []
    for word in words:
        test_line = " ".join(current_line + [word])
        if len(test_line) <= max_line_width:
            current_line.append(word)
        else:
            if current_line:
                lines.append(" ".join(current_line))
                current_line = [word]
            else:
                lines.append(word)
                current_line = []
    if current_line:
        lines.append(" ".join(current_line))

    if len(lines) > max_lines:
        # Split all words evenly into max_lines
        mid = len(words) // 2
        return " ".join(words[:mid]) + "\n" + " ".join(words[mid:])

    return "\n".join(lines)


def _escape_vtt(text):
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return text.replace("-->", "--&gt;")


def _escape_ass(text):
    return text.replace("{", "\\{").replace("}", "\\}").replace("\n", "\\N")


def export_to_srt(segments, output_file):
    with open(output_file, "w", encoding="utf-8") as f:
        for idx, seg in enumerate(segments, start=1):
            s_str = format_timestamp(seg["start"], fmt="srt")
            e_str = format_timestamp(seg["end"], fmt="srt")
            text = wrap_subtitle_text(seg["text"])
            f.write(f"{idx}\n{s_str} --> {e_str}\n{text}\n\n")


def export_to_vtt(segments, output_file):
    with open(output_file, "w", encoding="utf-8") as f:
        f.write("WEBVTT\n\n")
        for idx, seg in enumerate(segments, start=1):
            s_str = format_timestamp(seg["start"], fmt="vtt")
            e_str = format_timestamp(seg["end"], fmt="vtt")
            text = _escape_vtt(wrap_subtitle_text(seg["text"]))
            f.write(f"{idx}\n{s_str} --> {e_str}\n{text}\n\n")


def export_to_ass(segments, output_file, title="MovieMuter Subtitles"):
    header = (
        "[Script Info]\n"
        f"Title: {title}\n"
        "ScriptType: v4.00+\n"
        "PlayResX: 1920\n"
        "PlayResY: 1080\n"
        "WrapStyle: 0\n"
        "ScaledBorderAndShadow: yes\n"
        "YCbCr Matrix: None\n\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"
        "Style: Default,Arial,56,&H00FFFFFF,&H000000FF,&H00000000,&H80000000,0,0,0,0,100,100,0,0,1,3,1,2,40,40,48,1\n\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )
    with open(output_file, "w", encoding="utf-8") as f:
        f.write(header)
        for seg in segments:
            s_str = format_timestamp(seg["start"], fmt="ass")
            e_str = format_timestamp(seg["end"], fmt="ass")
            text = _escape_ass(wrap_subtitle_text(seg["text"]))
            f.write(f"Dialogue: 0,{s_str},{e_str},Default,,0,0,0,,{text}\n")


def get_standard_subtitle_filename(video_path, language_code="en", format_ext="srt", custom_output_dir=None):
    """Returns standard Plex/Jellyfin compliant subtitle filename.
    Omits language tag when language_code is 'auto' or blank.
    """
    base_dir = custom_output_dir if custom_output_dir and os.path.isdir(custom_output_dir) else os.path.dirname(video_path)
    base_name, _ = os.path.splitext(os.path.basename(video_path))
    clean_base = re.sub(r"\.(en|ko|ja|es|fr|de|zh|it|pt|ru|hi|ar|auto)$", "", base_name, flags=re.IGNORECASE)
    lang = (language_code or "").strip().lower()
    if lang and lang != "auto":
        sub_filename = f"{clean_base}.{lang}.{format_ext.lower()}"
    else:
        sub_filename = f"{clean_base}.{format_ext.lower()}"
    return os.path.join(base_dir, sub_filename)


def _pick_sub_mux_codec(output_path, subtitle_path):
    out_ext = os.path.splitext(output_path)[1].lower()
    sub_ext = os.path.splitext(subtitle_path)[1].lower()
    if out_ext in (".mp4", ".m4v", ".mov"):
        return "mov_text"
    if out_ext == ".webm":
        return "webvtt"
    if sub_ext in (".ass", ".ssa"):
        return "ass"
    if sub_ext == ".vtt":
        return "webvtt"
    return "subrip"


def embed_subtitles_into_video(video_path, subtitle_path, output_path, language_code="en", title="English"):
    """Soft-embeds subtitle stream into video without re-encoding video or audio.

    Explicitly maps all streams from input 0 plus the new subtitle from input 1
    and tags the newly appended subtitle stream index so existing subtitles and
    secondary audio tracks are never dropped or overwritten.
    """
    media = engine_shared.probe_media(video_path)
    existing_sub_count = len(media.get("subtitle_streams") or [])
    out_ext = os.path.splitext(output_path)[1].lower()
    is_mp4_like = out_ext in (".mp4", ".m4v", ".mov")

    sub_codec = _pick_sub_mux_codec(output_path, subtitle_path)
    iso_lang = engine_shared.to_iso639_2(language_code)

    cmd = [engine_shared.resolve_ffmpeg(), "-y", "-i", video_path, "-i", subtitle_path, "-map", "0:v?", "-map", "0:a?"]
    if not is_mp4_like:
        cmd.extend(["-map", "0:s?", "-map", "0:t?"])
        new_sub_idx = existing_sub_count
    else:
        # Copy only mov_text existing subs into MP4 so incompatible MKV subs don't break mux
        mp4_kept = 0
        for idx, s in enumerate(media.get("subtitle_streams") or []):
            if (s.get("codec_name") or "").lower() == "mov_text":
                cmd.extend(["-map", f"0:s:{idx}"])
                mp4_kept += 1
        new_sub_idx = mp4_kept

    cmd.extend([
        "-map", "1:0",
        "-c", "copy",
        f"-c:s:{new_sub_idx}", sub_codec,
        f"-metadata:s:s:{new_sub_idx}", f"language={iso_lang}",
        f"-metadata:s:s:{new_sub_idx}", f"title={title}",
        output_path,
    ])
    try:
        subprocess.run(
            cmd,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=300,
            creationflags=engine_shared.SUBPROCESS_FLAGS,
        )
        return os.path.exists(output_path) and os.path.getsize(output_path) > 0
    except Exception as e:
        print(f"Error embedding subtitles: {e}")
        return False


# ── Transcription cache ────────────────────────────────────────────────────
def get_subtitle_cache_dir():
    try:
        base = os.path.join(engine_shared.get_appdata_dir(), "subtitle_cache")
    except Exception:
        base = os.path.join(tempfile.gettempdir(), "moviemuter_subtitle_cache")
    try:
        os.makedirs(base, exist_ok=True)
    except Exception:
        base = tempfile.gettempdir()
    return base


def _audio_fingerprint(video_path):
    try:
        st = os.stat(video_path)
        raw = f"{os.path.abspath(video_path)}|{st.st_size}|{st.st_mtime}"
    except Exception:
        raw = os.path.abspath(video_path)
    return hashlib.sha1(raw.encode("utf-8", "ignore")).hexdigest()[:16]


def get_transcription_cache_path(video_path, model_name, language, task, initial_prompt, vad_hash):
    fp = _audio_fingerprint(video_path)
    CACHE_VERSION = "v3"
    key = f"{CACHE_VERSION}|{fp}|{model_name}|{language}|{task}|{initial_prompt or ''}|{vad_hash}"
    h = hashlib.sha1(key.encode("utf-8", "ignore")).hexdigest()[:24]
    return os.path.join(get_subtitle_cache_dir(), f"transc_{h}.json")


def load_cached_transcription(cache_path):
    try:
        if not os.path.exists(cache_path):
            return None
        with open(cache_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict) or "segments" not in data:
            return None
        return data
    except Exception:
        return None


def save_cached_transcription(cache_path, duration, segments, detected_language=None):
    try:
        tmp = cache_path + ".tmp"
        payload = {"duration": duration, "segments": segments}
        if detected_language:
            payload["detected_language"] = detected_language
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f)
        os.replace(tmp, cache_path)
    except Exception:
        pass
