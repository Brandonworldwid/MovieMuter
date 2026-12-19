import json
import os
import re
import subprocess

import engine_shared
import subtitle_generator


# ---------------------------------------------------------------------------
# Default censorship presets (built-in, cannot be deleted by the user)
# ---------------------------------------------------------------------------
DEFAULT_CENSOR_PRESETS = {
    "Profanity (Default)": [
        {"word": "motherfuckers", "replace": "m***erf***ers"},
        {"word": "motherfucker", "replace": "m***erf***er"},
        {"word": "motherfucking", "replace": "m***erf***ing"},
        {"word": "fucking", "replace": "f***ing"},
        {"word": "fuckin", "replace": "f***in"},
        {"word": "fucked", "replace": "f***ed"},
        {"word": "fucker", "replace": "f***er"},
        {"word": "fuckers", "replace": "f***ers"},
        {"word": "fucks", "replace": "f***s"},
        {"word": "fuck", "replace": "f***"},
        {"word": "bullshit", "replace": "b*******"},
        {"word": "shitting", "replace": "s***ting"},
        {"word": "shitty", "replace": "s***ty"},
        {"word": "shits", "replace": "s***s"},
        {"word": "shit", "replace": "s***"},
        {"word": "bitches", "replace": "b**ches"},
        {"word": "bitching", "replace": "b**ching"},
        {"word": "bitch", "replace": "b**ch"},
        {"word": "assholes", "replace": "a******s"},
        {"word": "asshole", "replace": "a******"},
        {"word": "ass", "replace": "a**"},
        {"word": "bastards", "replace": "b*****ds"},
        {"word": "bastard", "replace": "b*****d"},
        {"word": "dicks", "replace": "d**ks"},
        {"word": "dick", "replace": "d**k"},
        {"word": "cocks", "replace": "c**ks"},
        {"word": "cock", "replace": "c**k"},
        {"word": "pissed", "replace": "p**sed"},
        {"word": "pissing", "replace": "p**sing"},
        {"word": "piss", "replace": "p**s"},
        {"word": "cunts", "replace": "c**ts"},
        {"word": "cunt", "replace": "c**t"},
        {"word": "whores", "replace": "w***es"},
        {"word": "whore", "replace": "w***e"},
        {"word": "sluts", "replace": "s**ts"},
        {"word": "slut", "replace": "s**t"},
        {"word": "goddamn", "replace": "g******"},
        {"word": "damned", "replace": "d**ned"},
        {"word": "dammit", "replace": "d**mit"},
        {"word": "damn", "replace": "d**n"},
        {"word": "hell", "replace": "h***"},
    ],
    "Mild (Broadcast TV)": [
        {"word": "fucking", "replace": "f***ing"},
        {"word": "fucked", "replace": "f***ed"},
        {"word": "fuck", "replace": "f***"},
        {"word": "shitty", "replace": "s***ty"},
        {"word": "shit", "replace": "s***"},
        {"word": "bitches", "replace": "b**ches"},
        {"word": "bitch", "replace": "b**ch"},
        {"word": "asshole", "replace": "a******"},
        {"word": "ass", "replace": "a**"},
        {"word": "damned", "replace": "d**ned"},
        {"word": "damn", "replace": "d**n"},
        {"word": "hell", "replace": "h***"},
    ],
}

TEXT_SUBTITLE_CODECS = {
    "subrip", "srt", "ass", "ssa", "webvtt", "mov_text", "text", "utf8", "ttml", "sami",
}
BITMAP_SUBTITLE_CODECS = {
    "hdmv_pgs_subtitle", "dvd_subtitle", "dvb_subtitle", "xsub", "pgssub",
}


def is_text_subtitle_codec(codec_name):
    c = (codec_name or "").strip().lower()
    if c in BITMAP_SUBTITLE_CODECS:
        return False
    return c in TEXT_SUBTITLE_CODECS or not c


# ---------------------------------------------------------------------------
# Censor preset persistence (stored inside settings.json, atomic & non-destructive)
# ---------------------------------------------------------------------------
get_settings_path = engine_shared.get_settings_path


def load_censor_presets():
    path = get_settings_path()
    try:
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                return data.get("censor_presets", {}) or {}
    except Exception:
        pass
    return {}


def save_censor_presets(custom_presets):
    path = get_settings_path()
    data = {}
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            if isinstance(loaded, dict):
                data = loaded
            else:
                return False
        except Exception as e:
            print(f"ERROR: Refusing to overwrite unreadable settings.json: {e}")
            return False
    data["censor_presets"] = custom_presets
    try:
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=4)
        os.replace(tmp, path)
        return True
    except Exception as e:
        print(f"ERROR: Failed to save censor presets: {e}")
        return False


def all_censor_presets():
    merged = {}
    for name, words in DEFAULT_CENSOR_PRESETS.items():
        merged[name] = [dict(w) for w in words]
    for name, words in load_censor_presets().items():
        merged[name] = [dict(w) for w in words]
    return merged


# ---------------------------------------------------------------------------
# Smart censored-form suggester
# ---------------------------------------------------------------------------
_SUFFIXES = [
    "ing", "tion", "ment", "ness", "edly", "ied", "ies",
    "ers", "ed", "er", "es", "ly", "ch", "sh", "ph", "s", "y",
]


def suggest_censor(word):
    w = (word or "").strip()
    if not w:
        return ""
    if len(w) == 1:
        return "*"
    if len(w) == 2:
        return w[0] + "*"
    w_low = w.lower()
    suffix = ""
    for suf in _SUFFIXES:
        if w_low.endswith(suf) and len(suf) < len(w) - 1:
            if suf == "s" and len(w) <= 3:
                continue
            suffix = w[-len(suf):]
            break
    head = w[: -len(suffix)] if suffix else w
    middle = head[1:]
    if not middle:
        return w[0] + "*"
    return w[0] + ("*" * len(middle)) + suffix


# ---------------------------------------------------------------------------
# Core censoring (markup-safe, single-pass, quote/possessive & ALL-CAPS aware)
# ---------------------------------------------------------------------------
_MARKUP_SPLIT_RE = re.compile(r"(<[^>]+>|\{[^}]+\}|\\[Nnh])")


def compile_censor_rules(mappings):
    """Compile a single longest-first alternation regex + lookup dict once per batch."""
    cleaned = {}
    for m in (mappings or []):
        w = (m.get("word") or "").strip()
        if not w:
            continue
        key = w.lower()
        if key not in cleaned:
            cleaned[key] = m.get("replace", "")
    if not cleaned:
        return None, {}
    ordered_words = sorted(cleaned.keys(), key=len, reverse=True)
    # Match whole words cleanly even when wrapped in single quotes ('fuck') or
    # followed by possessive/dropped-g apostrophe (bitch's, fuckin'), while still
    # blocking Scunthorpe mid-word matches (scunthorpe, assignment, don't-style internal).
    alts = "|".join(re.escape(w) for w in ordered_words)
    pattern = re.compile(r"(?<!\w)(?:" + alts + r")(?!\w)", re.IGNORECASE)
    return pattern, cleaned


def _apply_case(matched, repl):
    if not matched or not repl:
        return repl
    if matched.isupper() and len(matched) > 1:
        return repl.upper()
    if matched[0].isupper():
        return repl[0].upper() + repl[1:]
    return repl


def censor_text(text, mappings, preserve_case=True, _compiled=None, allowlist_phrases=None):
    """Applies word->replacement mappings to plain-text spans only (preserving
    HTML/VTT <tags>, ASS {overrides}, and \\N / \\h escapes) in a single pass.
    Optional allowlist_phrases (e.g. 'god bless', 'cockpit') are preserved verbatim.
    Returns (censored_text, replacement_count).
    """
    if not text:
        return text, 0

    if _compiled is not None:
        pattern, lookup = _compiled
    else:
        pattern, lookup = compile_censor_rules(mappings)
    if pattern is None:
        return text, 0

    allow_re = None
    if allowlist_phrases:
        cleaned_al = sorted({str(p).strip() for p in allowlist_phrases if str(p).strip()}, key=len, reverse=True)
        if cleaned_al:
            allow_re = re.compile(r"(?<!\w)(?:" + "|".join(re.escape(p) for p in cleaned_al) + r")(?!\w)", re.IGNORECASE)

    def _repl_fn(match):
        matched = match.group(0)
        repl = lookup.get(matched.lower(), matched)
        return _apply_case(matched, repl) if preserve_case else repl

    parts = _MARKUP_SPLIT_RE.split(text)
    total = 0
    for i in range(0, len(parts), 2):  # even indices = plain text, odd = markup tags
        if parts[i]:
            span = parts[i]
            saved = []
            if allow_re is not None:
                def _protect(m):
                    idx = len(saved)
                    saved.append(m.group(0))
                    return f"\x00MMAL{idx}\x00"
                span = allow_re.sub(_protect, span)
            span, n = pattern.subn(_repl_fn, span)
            if saved:
                for idx, orig in enumerate(saved):
                    span = span.replace(f"\x00MMAL{idx}\x00", orig)
            parts[i] = span
            total += n
    return "".join(parts), total


def censor_segments(segments, mappings, preserve_case=True, allowlist_phrases=None):
    compiled = compile_censor_rules(mappings)
    count = 0
    for seg in segments:
        seg["text"], n = censor_text(
            seg["text"], mappings, preserve_case, _compiled=compiled, allowlist_phrases=allowlist_phrases
        )
        count += n
    return segments, count


def censor_ass_file_in_place(src_path, dst_path, mappings, preserve_case=True):
    """Censors Dialogue: lines in an ASS/SSA file while preserving all headers,
    PlayRes, [V4+ Styles], fonts, layers, and effects verbatim.
    Returns (success, replacement_count, dialogue_count).
    """
    text = _read_text_auto_encoding(src_path)
    compiled = compile_censor_rules(mappings)
    out_lines = []
    in_events = False
    text_field_idx = None
    total_replacements = 0
    dialogue_count = 0

    for raw in text.splitlines(keepends=True):
        stripped = raw.strip()
        low = stripped.lower()
        if stripped.startswith("[") and stripped.endswith("]"):
            in_events = (low == "[events]")
            out_lines.append(raw)
            continue
        if in_events and low.startswith("format:"):
            fields = [f.strip().lower() for f in stripped[len("format:"):].split(",")]
            text_field_idx = fields.index("text") if "text" in fields else len(fields) - 1
            out_lines.append(raw)
            continue
        if in_events and low.startswith("dialogue:") and text_field_idx is not None:
            colon_pos = raw.find(":")
            prefix = raw[: colon_pos + 1]
            rest = raw[colon_pos + 1 :]
            # Preserve exact trailing newline
            nl = "\r\n" if rest.endswith("\r\n") else ("\n" if rest.endswith("\n") else "")
            body = rest[:-len(nl)] if nl else rest
            parts = body.split(",", text_field_idx)
            if len(parts) > text_field_idx:
                dialogue_count += 1
                censored, n = censor_text(parts[text_field_idx], mappings, preserve_case, _compiled=compiled)
                total_replacements += n
                parts[text_field_idx] = censored
                out_lines.append(prefix + ",".join(parts) + nl)
                continue
        out_lines.append(raw)

    with open(dst_path, "w", encoding="utf-8") as f:
        f.write("".join(out_lines))
    return True, total_replacements, dialogue_count


# ---------------------------------------------------------------------------
# Subtitle parsing (handles SRT, VTT with MM:SS.mmm, ASS/SSA, UTF-16/CP1252/BOM)
# ---------------------------------------------------------------------------
def _frac_to_seconds(frac_str):
    """Convert 1-, 2-, or 3-digit fractional seconds accurately ('5' -> 0.5s, '50' -> 0.5s, '005' -> 0.005s)."""
    return int(frac_str.ljust(3, "0")[:3]) / 1000.0


def _ass_to_seconds(value):
    value = (value or "").strip()
    m = re.match(r"(\d+):(\d{1,2}):(\d{1,2})[.\:](\d{1,3})", value)
    if not m:
        return 0.0
    h, mins, secs = int(m.group(1)), int(m.group(2)), int(m.group(3))
    return h * 3600 + mins * 60 + secs + _frac_to_seconds(m.group(4))


# Supports BOTH HH:MM:SS,mmm and VTT short MM:SS.mmm with 1-3 fractional digits
_TS_RE = re.compile(
    r"(?:(\d{1,2}):)?(\d{2}):(\d{2})[,\.](\d{1,3})\s*-->\s*(?:(\d{1,2}):)?(\d{2}):(\d{2})[,\.](\d{1,3})"
)


def _match_to_times(ts):
    h1 = int(ts.group(1)) if ts.group(1) else 0
    m1, s1, f1 = int(ts.group(2)), int(ts.group(3)), _frac_to_seconds(ts.group(4))
    h2 = int(ts.group(5)) if ts.group(5) else 0
    m2, s2, f2 = int(ts.group(6)), int(ts.group(7)), _frac_to_seconds(ts.group(8))
    return (h1 * 3600 + m1 * 60 + s1 + f1), (h2 * 3600 + m2 * 60 + s2 + f2)


def parse_srt(text):
    text = text.replace("\r\n", "\n").replace("\r", "\n").lstrip("\ufeff")
    segments = []
    blocks = re.split(r"\n\s*\n", text.strip())
    for block in blocks:
        lines = [l for l in block.split("\n") if l.strip() != ""]
        ts_idx = None
        for i, l in enumerate(lines):
            if _TS_RE.match(l.strip()):
                ts_idx = i
                break
        if ts_idx is None:
            continue
        ts = _TS_RE.match(lines[ts_idx].strip())
        start, end = _match_to_times(ts)
        seg_text = "\n".join(lines[ts_idx + 1 :]).strip()
        if seg_text:
            segments.append({"start": start, "end": end, "text": seg_text})
    return segments


def parse_vtt(text):
    text = text.replace("\r\n", "\n").replace("\r", "\n").lstrip("\ufeff")
    idx = _TS_RE.search(text)
    if not idx:
        return []
    return parse_srt(text[idx.start() :])


def parse_ass(text):
    text = text.replace("\r\n", "\n").replace("\r", "\n").lstrip("\ufeff")
    segments = []
    in_events = False
    fields = None
    for raw in text.split("\n"):
        line = raw.strip()
        low = line.lower()
        if line.startswith("[") and line.endswith("]"):
            in_events = (low == "[events]")
            continue
        if not in_events:
            continue
        if low.startswith("format:"):
            fields = [f.strip().lower() for f in line[len("format:"):].split(",")]
        elif low.startswith("dialogue:"):
            content = line[len("dialogue:"):].strip()
            if not fields:
                continue
            parts = content.split(",", len(fields) - 1)
            if len(parts) < len(fields):
                continue
            d = {fields[i]: parts[i] for i in range(len(fields))}
            start = _ass_to_seconds(d.get("start", ""))
            end = _ass_to_seconds(d.get("end", ""))
            txt = (d.get("text", "") or "").replace("\\N", "\n").replace("\\n", "\n")
            if txt.strip():
                segments.append({"start": start, "end": end, "text": txt})
    return segments


def _read_text_auto_encoding(path):
    """Read subtitle text detecting UTF-16 BOM, UTF-8 BOM, strict UTF-8, then CP1252/Latin-1."""
    with open(path, "rb") as f:
        raw = f.read()
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16", errors="replace")
    if raw.startswith(b"\xef\xbb\xbf"):
        return raw.decode("utf-8-sig", errors="replace")
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        try:
            return raw.decode("cp1252")
        except UnicodeDecodeError:
            return raw.decode("latin-1", errors="replace")


read_text_auto = _read_text_auto_encoding


def load_subtitle_file(path):
    """Detects format by extension and parses into a list of segments."""
    ext = os.path.splitext(path)[1].lower()
    text = _read_text_auto_encoding(path)
    if ext == ".vtt":
        return parse_vtt(text)
    if ext in (".ass", ".ssa"):
        return parse_ass(text)
    return parse_srt(text)


# ---------------------------------------------------------------------------
# Subtitle writing (preserves original line breaks)
# ---------------------------------------------------------------------------
def write_subtitle_file(segments, path, fmt="srt"):
    fmt = fmt.lower()
    if fmt == "vtt":
        _write_vtt(segments, path)
    elif fmt == "ass":
        _write_ass(segments, path)
    else:
        _write_srt(segments, path)


def censor_subtitle_file(src_path, dst_path, mappings, preserve_case=True, allowlist_phrases=None):
    """Load, censor, and save a subtitle file (.srt, .vtt, .ass, .ssa).
    Returns dict with {'replacements': int, 'segments': int}.
    """
    ext = os.path.splitext(src_path)[1].lower()
    if ext in (".ass", ".ssa"):
        _, count, n_segs = censor_ass_file_in_place(src_path, dst_path, mappings, preserve_case=preserve_case)
        return {"replacements": count, "segments": n_segs}
    segs = load_subtitle_file(src_path)
    segs, count = censor_segments(segs, mappings, preserve_case=preserve_case, allowlist_phrases=allowlist_phrases)
    fmt = "vtt" if ext == ".vtt" else "srt"
    write_subtitle_file(segs, dst_path, fmt=fmt)
    return {"replacements": count, "segments": len(segs)}


def _write_srt(segments, path):
    with open(path, "w", encoding="utf-8") as f:
        for i, seg in enumerate(segments, 1):
            f.write(f"{i}\n")
            f.write(
                f"{subtitle_generator.format_timestamp(seg['start'], 'srt')} --> "
                f"{subtitle_generator.format_timestamp(seg['end'], 'srt')}\n"
            )
            f.write(seg["text"].replace("\r", "") + "\n\n")


def _write_vtt(segments, path):
    with open(path, "w", encoding="utf-8") as f:
        f.write("WEBVTT\n\n")
        for i, seg in enumerate(segments, 1):
            f.write(f"{i}\n")
            f.write(
                f"{subtitle_generator.format_timestamp(seg['start'], 'vtt')} --> "
                f"{subtitle_generator.format_timestamp(seg['end'], 'vtt')}\n"
            )
            f.write(seg["text"].replace("\r", "") + "\n\n")


def _write_ass(segments, path):
    header = (
        "[Script Info]\n"
        "Title: MovieMuter Censored Subtitles\n"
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
    with open(path, "w", encoding="utf-8") as f:
        f.write(header)
        for seg in segments:
            s = subtitle_generator.format_timestamp(seg["start"], "ass")
            e = subtitle_generator.format_timestamp(seg["end"], "ass")
            txt = seg["text"].replace("\n", "\\N")
            f.write(f"Dialogue: 0,{s},{e},Default,,0,0,0,,{txt}\n")


# ---------------------------------------------------------------------------
# Embedded subtitle extraction & muxing
# ---------------------------------------------------------------------------
def find_subtitle_streams(video_path):
    """Returns list of dicts: {index, codec, lang, title, is_text} for subtitle streams."""
    cmd = [
        engine_shared.resolve_ffprobe(), "-v", "error",
        "-select_streams", "s",
        "-show_entries", "stream=index,codec_name:stream_tags=language,title",
        "-of", "json",
        video_path,
    ]
    try:
        res = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
            creationflags=engine_shared.SUBPROCESS_FLAGS,
        )
        if res.returncode != 0:
            return []
        data = json.loads(res.stdout)
        streams = []
        for s in data.get("streams", []):
            tags = s.get("tags", {}) or {}
            codec = (s.get("codec_name") or "").lower()
            streams.append({
                "index": s.get("index"),
                "codec": codec,
                "lang": (tags.get("language") or "und").lower(),
                "title": tags.get("title") or "",
                "is_text": is_text_subtitle_codec(codec),
            })
        return streams
    except Exception:
        return []


def pick_english_stream(streams):
    """Prefer an English text-based subtitle stream; fall back to any text stream before bitmap."""
    if not streams:
        return None
    text_streams = [s for s in streams if s.get("is_text", is_text_subtitle_codec(s.get("codec", "")))]
    pool = text_streams if text_streams else streams
    for s in pool:
        if s["lang"] in ("eng", "en"):
            return s
    return pool[0]


def extract_subtitle_stream(video_path, stream_index, output_srt):
    """Extracts a text subtitle stream to a .srt file."""
    cmd = [
        engine_shared.resolve_ffmpeg(), "-y", "-i", video_path,
        "-map", f"0:{stream_index}",
        "-c:s", "subrip",
        output_srt,
    ]
    try:
        subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
            creationflags=engine_shared.SUBPROCESS_FLAGS,
            check=True,
        )
        return os.path.exists(output_srt) and os.path.getsize(output_srt) > 0
    except Exception:
        return False


def mux_censored_subtitle(video_path, censored_sub, output_path, lang="eng", title="English (Censored)"):
    """Remuxes the video copying video+audio and replacing subtitle tracks with the censored track."""
    sub_codec = subtitle_generator._pick_sub_mux_codec(output_path, censored_sub)
    iso_lang = engine_shared.to_iso639_2(lang)
    cmd = [
        engine_shared.resolve_ffmpeg(), "-y",
        "-i", video_path,
        "-i", censored_sub,
        "-map", "0:v?", "-map", "0:a?", "-map", "1:s?",
        "-c", "copy",
        "-c:s", sub_codec,
        "-metadata:s:s:0", f"language={iso_lang}",
        "-metadata:s:s:0", f"title={title}",
        output_path,
    ]
    try:
        subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=300,
            creationflags=engine_shared.SUBPROCESS_FLAGS,
            check=True,
        )
        return os.path.exists(output_path) and os.path.getsize(output_path) > 0
    except Exception:
        return False
