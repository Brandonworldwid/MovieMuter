import json
import os
import re
import subprocess
import tempfile
from difflib import SequenceMatcher
import engine_shared

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Codecs ffmpeg can re-encode: (encoder, default_bps_or_None, max_bps_or_None).
AUDIO_ENCODER_MAP = {
    "EAC3":    ("eac3",        640_000, 1_536_000),
    "AC3":     ("ac3",         640_000,   640_000),
    "AAC":     ("aac",         320_000,   640_000),
    "MP3":     ("libmp3lame",  320_000,   320_000),
    "OPUS":    ("libopus",     320_000,   510_000),
    "VORBIS":  ("libvorbis",   320_000,   500_000),
    "FLAC":    ("flac",           None,      None),
}


def encode_args_for_track(track):
    """Picks an encoder for the muted track that matches the SOURCE track's
    codec and bitrate, so muting never degrades the audio.

    Returns (encoder_name, bitrate_bps_or_None, warning_or_None).
    """
    codec = str((track or {}).get("codec") or "AAC").upper()
    try:
        orig_br = int((track or {}).get("bit_rate") or 0)
    except Exception:
        orig_br = 0
    channels = int((track or {}).get("channels") or 2)

    if codec.startswith("PCM_") or codec.startswith("PCM "):
        return codec.lower().replace(" ", "_"), None, None

    if codec in AUDIO_ENCODER_MAP:
        enc, default_br, max_br = AUDIO_ENCODER_MAP[codec]
        if default_br is None:
            return enc, None, None
        br = orig_br if orig_br > 0 else default_br
        if max_br:
            br = min(br, max_br)
        return enc, br, None

    # No encoder exists in ffmpeg for this codec (DTS, TrueHD, MPC, ...).
    # Fall back to AAC at a bitrate suited to the channel count, with a warning.
    if orig_br > 0:
        br = min(orig_br, 640_000) if channels > 2 else min(orig_br, 320_000)
    else:
        br = 640_000 if channels > 2 else 320_000
    warn = (
        f"Source codec '{codec}' has no ffmpeg encoder - the muted track "
        f"will be re-encoded as AAC @ {br // 1000} kbps."
    )
    return "aac", br, warn


def clean_word(text):
    if not text:
        return ""
    return re.sub(r"[^\w\s]", "", text).strip().lower()


# ffmpeg channel layouts that contain a true center (FC) dialogue channel, with
# the exact channel-name order ffmpeg's channelsplit/join use for labels.
LAYOUT_CHANNELS_WITH_CENTER = {
    "3.0":           ["FL", "FR", "FC"],
    "3.0(back)":     ["FL", "FR", "FC"],
    "3.1":           ["FL", "FR", "FC", "LFE"],
    "4.0":           ["FL", "FR", "FC", "BC"],
    "4.1":           ["FL", "FR", "FC", "LFE", "BC"],
    "5.0":           ["FL", "FR", "FC", "BL", "BR"],
    "5.0(side)":     ["FL", "FR", "FC", "SL", "SR"],
    "5.1":           ["FL", "FR", "FC", "LFE", "BL", "BR"],
    "5.1(side)":     ["FL", "FR", "FC", "LFE", "SL", "SR"],
    "6.0":           ["FL", "FR", "FC", "BC", "SL", "SR"],
    "6.0(front)":    ["FL", "FR", "FLC", "FRC", "SL", "SR"],  # no FC -> excluded in build_center_labels
    "6.1":           ["FL", "FR", "FC", "LFE", "BC", "SL", "SR"],
    "6.1(back)":     ["FL", "FR", "FC", "LFE", "BC", "BL", "BR"],
    "7.0":           ["FL", "FR", "FC", "BL", "BR", "SL", "SR"],
    "7.0(front)":    ["FL", "FR", "FC", "FLC", "FRC", "SL", "SR"],
    "7.1":           ["FL", "FR", "FC", "LFE", "BL", "BR", "SL", "SR"],
    "7.1(wide)":     ["FL", "FR", "FC", "LFE", "BL", "BR", "FLC", "FRC"],
    "7.1(wide-side)": ["FL", "FR", "FC", "LFE", "FLC", "FRC", "SL", "SR"],
    "5.1.2":         ["FL", "FR", "FC", "LFE", "BL", "BR", "TFL", "TFR"],
    "5.1.4":         ["FL", "FR", "FC", "LFE", "BL", "BR", "TFL", "TFR", "TBL", "TBR"],
    "7.1.2":         ["FL", "FR", "FC", "LFE", "BL", "BR", "SL", "SR", "TFL", "TFR"],
    "7.1.4":         ["FL", "FR", "FC", "LFE", "BL", "BR", "SL", "SR", "TFL", "TFR", "TBL", "TBR"],
}


def build_center_labels(layout):
    """Ordered ffmpeg channel names for layouts with a real center channel,
    or None when the layout isn't in the safe map (caller falls back)."""
    labels = LAYOUT_CHANNELS_WITH_CENTER.get((layout or "").strip())
    if labels and "FC" in labels:
        return labels
    return None


# When a container (e.g. some MKV muxes) reports channels but an empty
# channel_layout, fall back to ffmpeg's standard default order per count.
# 3ch (2.1) and 4ch (quad) intentionally absent — no center channel.
CHANNEL_COUNT_DEFAULT_LAYOUT = {
    5: "5.0",
    6: "5.1",
    7: "6.1",
    8: "7.1",
}


def track_has_center_channel(track):
    """Return True only when the probed track genuinely has an FC center channel."""
    if not track:
        return False
    layout = (track.get("channel_layout") or "").strip()
    channels = int(track.get("channels") or 2)
    if layout:
        return build_center_labels(layout) is not None
    return channels in CHANNEL_COUNT_DEFAULT_LAYOUT


_FILTER_COMPLEX_FLAG_CACHE = {}


def _get_filter_complex_file_flag(ffmpeg_exe):
    """Return '-/filter_complex' for FFmpeg 7.0+ (required on FFmpeg 9.0+ where
    '-filter_complex_script' was removed), or '-filter_complex_script' on older FFmpeg <= 6.x.
    """
    key = os.path.normcase(os.path.abspath(ffmpeg_exe)) if os.path.sep in str(ffmpeg_exe) else str(ffmpeg_exe)
    cached = _FILTER_COMPLEX_FLAG_CACHE.get(key)
    if cached:
        return cached
    flag = "-/filter_complex"
    try:
        res = subprocess.run(
            [ffmpeg_exe, "-version"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=5,
            creationflags=engine_shared.SUBPROCESS_FLAGS,
        )
        m = re.search(r"ffmpeg version\s+(\d+)\.", (res.stdout or ""), re.IGNORECASE)
        if m and int(m.group(1)) < 7:
            flag = "-filter_complex_script"
    except Exception:
        pass
    _FILTER_COMPLEX_FLAG_CACHE[key] = flag
    return flag


def build_filtergraph(
    selected_idx,
    main_silence_chain_list,
    mute_mode,
    raw_mute_windows,
    center_labels=None,
    layout_str="",
    source_label=None,
    out_label="out_a",
    tag="",
    sample_rate=48000,
    channels=2,
    bleep_style="1000hz",
    custom_bleep_wav=None,
):
    """Builds one muting chain for the ffmpeg filtergraph.

    If main_silence_chain_list is empty (e.g. a version track with 0 hits),
    emits `anull` so the track passes through untouched instead of being muted.
    Supports bleep_style='1000hz', 'soft_chime' (528+792 Hz chord), and 'custom_wav'.
    """
    use_center = bool(center_labels) and "FC" in center_labels
    src = source_label if source_label else f"[0:a:{selected_idx}]"
    sr = int(sample_rate) if (sample_rate and int(sample_rate) > 0) else 48000

    # Empty chain = zero mutes for this track -> pass audio through untouched!
    if not main_silence_chain_list and not raw_mute_windows:
        return f"{src}anull[{out_label}]"

    def _bleep_chains():
        main_silence_chain = ",".join(main_silence_chain_list) if main_silence_chain_list else "anull"
        if raw_mute_windows:
            # Chunk beep gate in blocks of 50 so 400+ mutes never overflow ffmpeg's parser.
            # Enable tone during any mute window: mute the sine whenever NOT inside any chunk.
            chunk_size = 50
            chunks = [raw_mute_windows[i : i + chunk_size] for i in range(0, len(raw_mute_windows), chunk_size)]
            if len(chunks) == 1:
                beep_enable_expr = "not(" + "+".join(chunks[0]) + ")"
                beep_activation_chain = f"volume=0:enable='{beep_enable_expr}'"
            else:
                not_terms = ["not(" + "+".join(c) + ")" for c in chunks]
                beep_activation_chain = f"volume=0:enable='{'*'.join(not_terms)}'"
        else:
            beep_activation_chain = "volume=0"
        return main_silence_chain, beep_activation_chain

    def _bleep_source(target_pan):
        style = (bleep_style or "1000hz").strip().lower()
        if style == "custom_wav" and custom_bleep_wav and os.path.isfile(custom_bleep_wav):
            esc = custom_bleep_wav.replace("\\", "/").replace(":", "\\:").replace("'", "\\'")
            return f"amovie='{esc}':loop=0,aresample={sr},{target_pan},volume=0.35"
        if style == "soft_chime":
            # Gentle harmonic chime (528 Hz + 792 Hz fifth) mixed cleanly into target channel layout
            return (
                f"aevalsrc='0.14*sin(2*PI*528*t)+0.07*sin(2*PI*792*t)':s={sr}:c=mono,{target_pan}"
            )
        return f"sine=f=1000:sample_rate={sr},{target_pan}"

    def _center_wrap(fc_inner):
        n = len(center_labels)
        split_labels = "".join(f"[{ch}{tag}]" for ch in center_labels)
        join_labels = "".join(f"[FCM{tag}]" if ch == "FC" else f"[{ch}{tag}]" for ch in center_labels)
        map_str = "|".join(f"{i}.0-{ch}" for i, ch in enumerate(center_labels))
        return (
            f"{src}channelsplit=channel_layout='{layout_str}'{split_labels};"
            f"{fc_inner}"
            f"{join_labels}join=inputs={n}:channel_layout='{layout_str}':map='{map_str}'[{out_label}]"
        )

    if mute_mode == "bleep":
        main_silence_chain, beep_activation_chain = _bleep_chains()
        if use_center:
            beep_src = _bleep_source("pan=mono|c0=c0")
            fc_inner = (
                f"[FC{tag}]{main_silence_chain}[FCm{tag}];"
                f"{beep_src},{beep_activation_chain}[beep_active{tag}];"
                f"[FCm{tag}][beep_active{tag}]amix=inputs=2:duration=first:dropout_transition=0:normalize=0[FCM{tag}];"
            )
            return _center_wrap(fc_inner)
        # Match target channel count/layout for non-center bleep
        if channels == 1:
            pan_expr = "pan=mono|c0=c0"
        elif layout_str and channels > 2:
            # Broadcast mono beep cleanly onto matching layout (FL+FR or FC)
            pan_expr = f"pan={layout_str}|FL=c0|FR=c0"
        else:
            pan_expr = "pan=stereo|c0=c0|c1=c0"
        beep_src = _bleep_source(pan_expr)
        return (
            f"{src}{main_silence_chain}[main_muted{tag}];"
            f"{beep_src},{beep_activation_chain}[beep_active{tag}];"
            f"[main_muted{tag}][beep_active{tag}]amix=inputs=2:duration=first:dropout_transition=0:normalize=0[{out_label}]"
        )

    af_chain = ",".join(main_silence_chain_list) if main_silence_chain_list else "anull"
    if use_center:
        return _center_wrap(f"[FC{tag}]{af_chain}[FCM{tag}];")
    return f"{src}{af_chain}[{out_label}]"


def normalize_custom_mutes(custom_mutes):
    """Normalize custom mute entries from dicts or tuples into sorted (start, end, word) tuples."""
    if not custom_mutes:
        return []
    normalized = []
    for item in custom_mutes:
        try:
            if isinstance(item, dict):
                s = float(item["start"])
                e = float(item["end"])
                w = item.get("word")
                if w is None:
                    w = item.get("phrase")
            elif isinstance(item, (tuple, list)) and len(item) >= 2:
                s = float(item[0])
                e = float(item[1])
                w = item[2] if len(item) >= 3 else "custom"
            else:
                continue
        except (KeyError, TypeError, ValueError):
            continue
        s = max(0.0, s)
        if e <= s:
            continue
        normalized.append((s, e, str(w or "custom")))
    normalized.sort(key=lambda r: (r[0], r[1]))
    return normalized


def merge_mute_regions(mute_regions, gap_tolerance=0.05):
    """Sort and merge overlapping or nearly-adjacent mute regions."""
    if not mute_regions:
        return []
    sorted_regions = sorted(mute_regions, key=lambda r: (r[0], r[1]))
    merged = [list(sorted_regions[0])]
    for start, end, phrase in sorted_regions[1:]:
        prev = merged[-1]
        if start <= prev[1] + gap_tolerance:
            prev[1] = max(prev[1], end)
            if phrase and phrase not in prev[2]:
                prev[2] = f"{prev[2]} + {phrase}"
        else:
            merged.append([start, end, phrase])
    return [(s, e, p) for s, e, p in merged]


def build_silence_chains(mute_regions, fade_duration, mute_mode):
    """Volume/lowpass chains + raw between() windows for a set of mute regions.
    Returns (main_silence_chain_list, raw_mute_windows).

    Fixes:
    - Chunks ducking and muffle expressions (50 regions/chunk) just like silence.
    - Uses strictly disjoint half-open intervals gte(t,a)*lt(t,b) for fade steps
      so consecutive filters never overlap (fixes the 0.6*0.3=0.18 gain dip).
    - Places fade ramps *outside* [start, end] (clamped to half the gap to
      neighboring mutes) so the entire padded word hits 100% silence with no
      initial-consonant bleed.
    """
    mute_regions = merge_mute_regions(mute_regions)
    if not mute_regions:
        return [], []

    no_fade_phrases = {"jesus", "christ", "jesus christ"}

    raw_mute_windows = [
        f"between(t,{round(start, 3)},{round(end, 3)})"
        for start, end, _ in mute_regions
    ]

    chunk_size = 25
    main_silence_chain_list = []

    if mute_mode == "ducking":
        for idx in range(0, len(raw_mute_windows), chunk_size):
            enable_expr = "+".join(raw_mute_windows[idx : idx + chunk_size])
            main_silence_chain_list.append(f"volume=0.12:enable='{enable_expr}'")
    elif mute_mode == "muffle":
        for idx in range(0, len(raw_mute_windows), chunk_size):
            enable_expr = "+".join(raw_mute_windows[idx : idx + chunk_size])
            main_silence_chain_list.append(f"lowpass=f=400:enable='{enable_expr}'")
    else:
        n_reg = len(mute_regions)
        for chunk_start in range(0, n_reg, chunk_size):
            chunk_end = min(chunk_start + chunk_size, n_reg)
            l0 = []
            l03 = []
            l06 = []
            for idx in range(chunk_start, chunk_end):
                start, end, phrase = mute_regions[idx]
                t_s = round(start, 3)
                t_e = round(end, 3)
                l0.append(f"between(t,{t_s},{t_e})")

                phrase_key = str(phrase or "").strip().lower()
                if phrase_key.endswith(" (sub)"):
                    phrase_key = phrase_key[:-6].strip()
                if phrase_key in no_fade_phrases or fade_duration <= 0:
                    continue

                # Compute safe outer fade-in / fade-out durations without encroaching on neighbor mutes.
                # Separate adjacent between() intervals by 1ms so consecutive volume filters NEVER
                # overlap (eliminates 0.6*0.3=0.18 dip) while keeping AST depth low for FFmpeg's parser.
                prev_end = mute_regions[idx - 1][1] if idx > 0 else 0.0
                next_start = mute_regions[idx + 1][0] if idx + 1 < n_reg else None

                avail_in = max(0.0, start - prev_end) * 0.45 if idx > 0 else start
                fade_in = min(fade_duration, avail_in)
                if fade_in >= 0.01:
                    half = fade_in / 2.0
                    a = round(max(0.0, start - fade_in), 3)
                    b = round(max(0.0, start - half), 3)
                    b_end = round(b - 0.001, 3)
                    s_end = round(t_s - 0.001, 3)
                    if b_end > a:
                        l06.append(f"between(t,{a},{b_end})")
                    if s_end > b:
                        l03.append(f"between(t,{b},{s_end})")

                avail_out = max(0.0, next_start - end) * 0.45 if next_start is not None else fade_duration
                fade_out = min(fade_duration, avail_out)
                if fade_out >= 0.01:
                    half = fade_out / 2.0
                    c_start = round(t_e + 0.001, 3)
                    c = round(end + half, 3)
                    d_start = round(c + 0.001, 3)
                    d = round(end + fade_out, 3)
                    if c > c_start:
                        l03.append(f"between(t,{c_start},{c})")
                    if d > d_start:
                        l06.append(f"between(t,{d_start},{d})")

            if l06:
                main_silence_chain_list.append("volume=0.6:enable='" + "+".join(l06) + "'")
            if l03:
                main_silence_chain_list.append("volume=0.3:enable='" + "+".join(l03) + "'")
            if l0:
                main_silence_chain_list.append("volume=0:enable='" + "+".join(l0) + "'")

    return main_silence_chain_list, raw_mute_windows


def word_similarity(a, b):
    """Returns a 0.0-1.0 similarity ratio between two words."""
    return SequenceMatcher(None, a, b).ratio()


def _levenshtein(a, b):
    """Fast small-string Levenshtein edit distance."""
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if la == 0:
        return lb
    if lb == 0:
        return la
    if abs(la - lb) > 3:
        return abs(la - lb)
    prev = list(range(lb + 1))
    for i, ca in enumerate(a, 1):
        curr = [i] + [0] * lb
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[lb]


# Protected innocent English words keyed by canonical root so ALL expanded variants
# of a root (e.g. "christs", "shits", "shitting", "cunting", "cocks", "pissed")
# inherit protection against common English false positives!
SHORT_WORD_PROTECTED_INNOCENTS = {
    "god": {
        "got", "good", "goods", "get", "go", "nod", "rod", "cod", "pod",
        "dog", "mod", "gold", "golds", "godot", "goddess", "going", "gone",
    },
    "shit": {
        "shot", "shots", "shut", "shuts", "shutting", "sit", "sits", "sitting",
        "sheet", "sheets", "shirt", "shirts", "ship", "ships", "shipping",
        "slit", "slits", "spit", "spits", "spitting", "shin", "shins",
        "shift", "shifts", "shifting", "shifted", "short", "shorts", "shout",
    },
    "fuck": {
        "funk", "folk", "folks", "fork", "forks", "luck", "duck", "ducks",
        "suck", "sucks", "tuck", "buck", "bucks", "muck", "puck", "truck",
        "stuck", "pluck", "flick", "flock", "fudge",
    },
    "cunt": {
        "cant", "count", "counts", "counting", "counted", "punt", "hunt",
        "hunts", "hunting", "runt", "cut", "cuts", "cutting", "cunning",
        "curt", "cult", "cults", "crust", "current", "country",
    },
    "hell": {
        "help", "helps", "held", "hall", "halls", "hill", "hills", "tell",
        "well", "bell", "bells", "fell", "sell", "hello", "shell", "shells",
        "yell", "yells", "heel", "heels", "heal", "heals", "helm", "held",
    },
    "damn": {
        "darn", "darned", "dame", "dawn", "dawned", "dome", "dim", "dam",
        "dams", "damp", "dance", "danced", "dances", "dark", "data",
    },
    "cock": {
        "clock", "clocks", "clocked", "clocking", "lock", "locks", "locked",
        "rock", "rocks", "dock", "docks", "sock", "socks", "cocky",
        "cook", "cooks", "cooked", "cooking", "cork", "corks", "coat", "coats",
    },
    "christ": {
        "chris", "christmas", "christian", "christians", "christina",
        "christine", "christopher", "christy", "crystal", "crisis", "critic",
    },
    "jesus": {
        "jess", "jesse", "jessica", "jeans", "jests", "jets",
    },
    "piss": {
        "pass", "passes", "passed", "passing", "past", "kiss", "miss",
        "hiss", "bliss", "miss", "pieces", "piece", "piston", "pistol",
        "pity", "pits", "picks", "pies", "pigs", "pins",
    },
    "ass": {
        "ask", "asks", "asked", "asset", "assets", "ash", "ashes",
        "pass", "mass", "class", "glass", "grass", "brass", "bass",
        "assist", "assign", "assume", "assert", "assess", "as",
    },
    "bitch": {
        "bite", "bites", "biting", "birth", "births", "birch", "batch",
        "butcher", "butchers", "bench", "bunch", "pitch", "ditch", "witch",
        "hitch", "rich", "stitch", "switch", "twitch", "bits", "bit",
    },
    "whore": {
        "wore", "where", "whole", "whose", "shore", "chore", "store",
        "more", "bore", "core", "sore", "tore", "worry", "worse", "worst",
        "worth", "world", "word", "words", "work", "works",
    },
    "dick": {
        "dock", "docks", "duck", "ducks", "deck", "decks", "disk", "disks",
        "dig", "digs", "dim", "din", "dip", "dips", "did", "die", "dies",
        "direct", "dict", "ditch", "dice", "dime", "dine", "dirt",
    },
    "cum": {
        "come", "comes", "coming", "cup", "cups", "cut", "cuts", "cub",
        "cud", "cue", "cues", "curb", "cure", "curl", "custom", "crumb",
    },
    "porn": {
        "born", "corn", "horn", "morn", "morning", "torn", "worn", "port",
        "ports", "pork", "pour", "pours", "pond", "pony", "poor", "poem",
    },
    "slut": {
        "slot", "slots", "slit", "slits", "slur", "slurs", "slug", "slugs",
        "slump", "shut", "shuts", "sled", "slip", "slips", "slow",
    },
    "tit": {
        "tip", "tips", "tin", "tie", "ties", "bit", "fit", "hit", "kit",
        "lit", "pit", "sit", "wit", "title", "titles", "tiny", "time",
    },
    "nut": {
        "not", "net", "new", "now", "cut", "but", "gut", "hut", "put",
        "putting", "rut", "shut", "nutshell", "nothing", "number",
    },
}

# Build reverse lookup from any expanded variant to its root's innocent set
_VARIANT_TO_INNOCENTS = {}
for _root, _inns in SHORT_WORD_PROTECTED_INNOCENTS.items():
    _VARIANT_TO_INNOCENTS[_root] = _inns
    for _inf in engine_shared.COMMON_PROFANITY_INFLECTIONS.get(_root, ()):
        _VARIANT_TO_INNOCENTS.setdefault(_inf, set()).update(_inns)
    if not _root.endswith("s"):
        _VARIANT_TO_INNOCENTS.setdefault(_root + "s", set()).update(_inns)

# Whisper occasionally self-censors profanity with asterisks (e.g. "f***", "s**t", "b****")
_SELF_CENSORED_PATTERNS = [
    (re.compile(r"^f[\*\#\@]{2,}(?:ing|in|ed|er|ers|s)?$", re.IGNORECASE), "fuck"),
    (re.compile(r"^f[\*\#\@]+k(?:ing|in|ed|er|ers|s)?$", re.IGNORECASE), "fuck"),
    (re.compile(r"^s[\*\#\@]{2,}t(?:ty|ting|s)?$", re.IGNORECASE), "shit"),
    (re.compile(r"^s[\*\#\@]{3,}$", re.IGNORECASE), "shit"),
    (re.compile(r"^b[\*\#\@]{3,}(?:es|ing|y)?$", re.IGNORECASE), "bitch"),
    (re.compile(r"^a[\*\#\@]{2}(?:hole|holes)?$", re.IGNORECASE), "ass"),
    (re.compile(r"^c[\*\#\@]{2,}t(?:s)?$", re.IGNORECASE), "cunt"),
    (re.compile(r"^d[\*\#\@]{2,}k(?:s)?$", re.IGNORECASE), "dick"),
    (re.compile(r"^c[\*\#\@]{2,}k(?:s)?$", re.IGNORECASE), "cock"),
]


def _match_self_censored_token(raw_word):
    """If Whisper self-censored a swear word with asterisks (e.g. 'f***'), return its root."""
    w = (raw_word or "").strip().strip(".,!?;:\"'()[]{}")
    if "*" not in w and "#" not in w and "@" not in w:
        return None
    for pat, root in _SELF_CENSORED_PATTERNS:
        if pat.match(w):
            return root
    return None


def phrase_fuzzy_match(transcript_words, target_phrase, threshold=0.82, canon_name=None):
    """Fuzzy-matches transcript words against a target phrase word-by-word.

    Protects innocent English words across both roots and expanded variants,
    enforces the first-letter gate, and requires tight edit distance on longer words.
    """
    if len(transcript_words) != len(target_phrase):
        return False
    canon_inns = SHORT_WORD_PROTECTED_INNOCENTS.get(canon_name) if canon_name else None
    similarities = []
    for t, p in zip(transcript_words, target_phrase):
        if t == p:
            similarities.append(1.0)
            continue

        if not t or not p:
            return False

        # Check innocent whitelist by canonical root AND by expanded target token
        if canon_inns and t in canon_inns:
            return False
        innocents = _VARIANT_TO_INNOCENTS.get(p)
        if innocents and t in innocents:
            return False

        # First-letter gate: blocks morning->porning, putting->nutting, aussies->pussies
        if t[0] != p[0]:
            return False

        ratio = word_similarity(t, p)

        # Tighten edit-distance check on longer words to prevent e.g. christopher~christer
        if len(p) >= 6 and _levenshtein(t, p) > 2:
            return False

        req_threshold = max(threshold, 0.80) if len(p) <= 3 else threshold
        if ratio < req_threshold:
            return False
        similarities.append(ratio)
    return (sum(similarities) / len(similarities)) >= threshold


def _emit_mute_hit(start_time, end_time, display_word, canon_name=None, is_fuzzy=False, raw_matched=None):
    """Print both human-readable log lines and a structured [MUTE_JSON] line for GUI parsing."""
    if is_fuzzy:
        print(f"FUZZY MATCH: '{raw_matched}' ~ '{display_word}' at {start_time}s to {end_time}s", flush=True)
    elif canon_name and display_word != canon_name:
        print(f"FOUND: '{display_word}' (form of '{canon_name}') at {start_time}s to {end_time}s", flush=True)
    else:
        print(f"FOUND: '{display_word}' at {start_time}s to {end_time}s", flush=True)
    payload = json.dumps({
        "word": display_word,
        "start": round(float(start_time), 3),
        "end": round(float(end_time), 3),
    })
    print(f"[MUTE_JSON] {payload}", flush=True)


def _compute_safe_bounds(raw_start, raw_end, phrase_len, start_padding, end_padding, wide_mode):
    """Compute padded mute bounds, anchoring runaway Whisper timestamps backward from raw_end.

    Allows up to 2.2s/word (2.8s in wide mode) so drawn-out shouted profanity is never
    truncated while still catching genuine 4s+ Whisper silence-drag glitches.
    """
    start_time = max(0.0, raw_start - start_padding)
    end_time = raw_end + end_padding
    raw_duration = raw_end - raw_start
    allowed_max_speech = (phrase_len * 2.8) if wide_mode else (phrase_len * 2.2)
    if raw_duration > allowed_max_speech:
        # Whisper frequently drags word.start backward into preceding silence while
        # keeping word.end accurate. Anchor backward from raw_end so the actual spoken
        # word is always muted instead of muting empty silence before it!
        start_time = max(0.0, raw_end - allowed_max_speech - start_padding)
        end_time = raw_end + end_padding
    return start_time, end_time


def _build_protected_allowlist_indices(cleaned_tokens, allowlist_phrases):
    """Return set of token indices covered by any context-aware allowlist phrase
    (e.g. 'god bless', 'thank god', 'hells kitchen', 'cockpit') so innocent uses are skipped.
    """
    if not allowlist_phrases or not cleaned_tokens:
        return set()
    by_len = {}
    for phrase in allowlist_phrases:
        toks = [clean_word(t) for t in str(phrase).split() if clean_word(t)]
        if toks:
            by_len.setdefault(len(toks), set()).add(tuple(toks))
    if not by_len:
        return set()
    protected = set()
    n = len(cleaned_tokens)
    for plen, pset in by_len.items():
        if plen > n:
            continue
        for idx in range(0, n - plen + 1):
            if tuple(cleaned_tokens[idx : idx + plen]) in pset:
                for k in range(idx, idx + plen):
                    protected.add(k)
    return protected


def _pick_text_subtitle_index(subs, lang_code="en"):
    """Pick the best subtitle-relative index (for ffmpeg -map 0:s:<idx>).

    Prefers matching language, non-forced dialogue tracks (skipping [Forced]
    signs-only tracks), non-SDH tracks, then lowest stream order.
    """
    if not subs:
        return None
    text_codecs = {"subrip", "srt", "ass", "ssa", "webvtt", "mov_text", "text", "utf8"}
    pref = (lang_code or "en").strip().lower()
    aliases = {"en": {"en", "eng", "english"}}.get(pref, {pref})

    candidates = []
    for s_i, s in enumerate(subs):
        codec = (s.get("codec_name") or "").strip().lower()
        if codec not in text_codecs:
            continue
        tags = s.get("tags") or {}
        disp = s.get("disposition") or {}
        s_lang = (tags.get("language") or "").strip().lower()
        title_low = (tags.get("title") or "").strip().lower()
        lang_match = 0 if s_lang in aliases else 1
        title_forced = 1 if "forced" in title_low else 0
        disp_forced = 1 if int(disp.get("forced") or 0) else 0
        is_sdh = 1 if ("sdh" in title_low or int(disp.get("hearing_impaired") or 0)) else 0
        candidates.append(((lang_match, title_forced, disp_forced, is_sdh, s_i), s_i))

    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0])
    return candidates[0][1]


def _tokenize_subtitle_text(raw_text, single_exact_keys=None):
    """Tokenize subtitle text cleanly, splitting punctuation-joined words
    ('Oh—Jesus...Christ!', 'fuck/shit', '-Jesus!') while preserving hyphenated
    single-word targets (e.g. 'mother-fucker' -> 'motherfucker').
    """
    txt = re.sub(r"<[^>]+>|\{[^}]+\}", " ", raw_text or "")
    txt = re.sub(r"\\[Nn]", " ", txt)
    txt = re.sub(r"[—–/\\|]+|\.{2,}", " ", txt)
    tokens = []
    for piece in txt.split():
        if "-" in piece:
            joined = clean_word(piece)
            if single_exact_keys and (joined,) in single_exact_keys:
                tokens.append(joined)
                continue
            for sub in piece.split("-"):
                ct = clean_word(sub)
                if ct:
                    tokens.append(ct)
        else:
            ct = clean_word(piece)
            if ct:
                tokens.append(ct)
    return tokens


def _find_subtitle_fallback_mutes(
    original_mp4,
    raw_words,
    existing_mutes,
    start_padding,
    end_padding,
    allowlist_phrases=None,
    lang_code="en",
    pre_probed_subs=None,
):
    """Hybrid Subtitle + Whisper Cross-Check ('Zero-Miss Mode'):
    Extracts embedded text subtitles (or matching sidecar .srt) and scans for target
    profanity cues NOT already covered by a Whisper mute region.
    Returns list of extra (start, end, display_word) tuples.
    """
    if not original_mp4 or not os.path.exists(original_mp4) or not raw_words:
        return []
    try:
        import subtitle_censor
    except Exception:
        return []

    target_mappings = engine_shared.expand_target_phrases(raw_words, preserve_mapping=True)
    if not target_mappings:
        return []
    exact_by_len = {}
    token_to_canon = {}
    for phrase, canon in target_mappings:
        key = tuple(phrase)
        exact_by_len.setdefault(len(phrase), {})[key] = canon
        token_to_canon[" ".join(phrase)] = canon
        token_to_canon[clean_word(canon)] = canon
    sorted_lens = sorted(exact_by_len.keys(), reverse=True)
    single_exact_keys = exact_by_len.get(1, {})

    def _clean_mute_canon(label):
        s = str(label or "").strip().lower()
        if s.endswith(" (sub)"):
            s = s[:-6].strip()
        cs = clean_word(s)
        return token_to_canon.get(cs, cs)

    def _same_target(c1, c2):
        if not c1 or not c2:
            return False
        if c1 == c2:
            return True
        s1 = set(c1.split())
        s2 = set(c2.split())
        return bool(s1 and s2 and (s1.issubset(s2) or s2.issubset(s1)))

    # Locate sidecar .srt first, else extract matching embedded text subtitle
    sub_tmp_dir = tempfile.mkdtemp(prefix="mm_subcheck_")
    sub_path = None
    try:
        stem, _ = os.path.splitext(original_mp4)
        for cand in (f"{stem}.srt", f"{stem}.en.srt", f"{stem}.eng.srt"):
            if os.path.isfile(cand):
                sub_path = cand
                break

        if not sub_path:
            subs = (
                pre_probed_subs
                if pre_probed_subs is not None
                else (engine_shared.probe_media(original_mp4).get("subtitle_streams") or [])
            )
            chosen_idx = _pick_text_subtitle_index(subs, lang_code=lang_code)
            if chosen_idx is not None:
                extracted = os.path.join(sub_tmp_dir, "embedded.srt")
                res = subprocess.run(
                    [
                        engine_shared.resolve_ffmpeg(), "-y", "-v", "error",
                        "-i", original_mp4,
                        "-map", f"0:s:{chosen_idx}",
                        "-vn", "-an", "-dn",
                        "-c:s", "srt", extracted,
                    ],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    timeout=120,
                    creationflags=engine_shared.SUBPROCESS_FLAGS,
                )
                if res.returncode == 0 and os.path.isfile(extracted) and os.path.getsize(extracted) > 10:
                    sub_path = extracted

        if not sub_path:
            return []

        raw_txt = subtitle_censor.read_text_auto(sub_path)
        segs = subtitle_censor.parse_srt(raw_txt)
        if not segs:
            return []

        norm_existing = normalize_custom_mutes(existing_mutes)
        extras = []
        for seg in segs:
            toks = _tokenize_subtitle_text(seg.get("text") or "", single_exact_keys=single_exact_keys)
            if not toks:
                continue
            prot = _build_protected_allowlist_indices(toks, allowlist_phrases)
            c_start = float(seg.get("start", 0.0))
            c_end = float(seg.get("end", c_start + 1.0))
            c_dur = max(0.3, c_end - c_start)
            n_t = len(toks)
            i = 0
            while i < n_t:
                if i in prot:
                    i += 1
                    continue
                hit = None
                for plen in sorted_lens:
                    if i + plen <= n_t and not any(k in prot for k in range(i, i + plen)):
                        key = tuple(toks[i : i + plen])
                        if key in exact_by_len[plen]:
                            hit = (" ".join(key), plen, exact_by_len[plen][key])
                            break
                if hit:
                    phrase_disp, plen, hit_canon = hit
                    # Proportional word window inside the subtitle cue
                    est_s = c_start + (i / float(n_t)) * c_dur
                    est_e = c_start + ((i + plen) / float(n_t)) * c_dur
                    est_s = max(0.0, est_s - max(0.25, start_padding))
                    est_e = est_e + max(0.30, end_padding)
                    mid = 0.5 * (est_s + est_e)
                    covered_existing = any(
                        (ms <= mid <= me)
                        or (_same_target(hit_canon, _clean_mute_canon(mp)) and abs(0.5 * (ms + me) - mid) <= 3.0)
                        for ms, me, mp in norm_existing
                    )
                    covered_extras = any(
                        _same_target(hit_canon, _clean_mute_canon(mp))
                        and not (float(me) < est_s or float(ms) > est_e)
                        for ms, me, mp in extras
                    )
                    if not covered_existing and not covered_extras:
                        disp = f"{phrase_disp} (sub)"
                        extras.append((round(est_s, 3), round(est_e, 3), disp))
                        print(f"SUBTITLE CROSS-CHECK HIT: '{phrase_disp}' at {est_s:.2f}s to {est_e:.2f}s", flush=True)
                        _emit_mute_hit(est_s, est_e, disp)
                    i += plen
                else:
                    i += 1
        return extras
    except Exception as e:
        print(f"DEBUG: Subtitle cross-check skipped ({e})", flush=True)
        return []
    finally:
        import shutil
        shutil.rmtree(sub_tmp_dir, ignore_errors=True)


def _auto_censor_subtitles_for_output(
    original_mp4, final_output, raw_words, lang_code="en", allowlist_phrases=None, pre_probed_subs=None
):
    """1-Click Synced Subtitle Censoring: builds censor rules from the active mute word list,
    censors matching embedded text subtitle track (returning temp .srt path to mux) and any
    sidecar .srt next to original_mp4 (writing censored sidecar next to final_output).
    Honors allowlist_phrases so 'God bless' / 'cockpit' are never masked in subtitles.
    """
    if not raw_words or not original_mp4 or not os.path.exists(original_mp4):
        return None, None
    try:
        import subtitle_censor
    except Exception:
        return None, None

    # Build clean asterisk-masking rules from the active word list
    rules = []
    seen = set()
    for w in raw_words:
        wl = str(w or "").strip()
        if not wl or wl.lower() in seen:
            continue
        seen.add(wl.lower())
        if len(wl) <= 2:
            rep = "*" * len(wl)
        elif " " in wl:
            rep = " ".join((p[0] + "*" * max(1, len(p) - 1)) if p else "" for p in wl.split())
        else:
            rep = wl[0] + "*" * max(2, len(wl) - 2) + (wl[-1] if len(wl) >= 4 else "")
        rules.append({"word": wl, "replace": rep})
    if not rules:
        return None, None

    # 1. Censor sidecar .srt if present next to original movie
    try:
        stem, _ = os.path.splitext(original_mp4)
        out_stem, _ = os.path.splitext(final_output)
        for suffix in (".srt", ".en.srt", ".eng.srt"):
            sc = stem + suffix
            if os.path.isfile(sc):
                out_sc = out_stem + suffix
                subtitle_censor.censor_subtitle_file(
                    sc, out_sc, rules, allowlist_phrases=allowlist_phrases
                )
                print(f"INFO: Synced censored sidecar subtitle saved: {out_sc}", flush=True)
                break
    except Exception as e:
        print(f"DEBUG: Sidecar subtitle censor skipped: {e}", flush=True)

    # 2. Extract & censor matching embedded text subtitle stream
    try:
        subs = (
            pre_probed_subs
            if pre_probed_subs is not None
            else (engine_shared.probe_media(original_mp4).get("subtitle_streams") or [])
        )
        chosen_idx = _pick_text_subtitle_index(subs, lang_code=lang_code)
        if chosen_idx is None:
            return None, None

        sub_dir = tempfile.mkdtemp(prefix="mm_subcensor_")
        raw_srt = os.path.join(sub_dir, "raw.srt")
        clean_srt = os.path.join(sub_dir, "clean.srt")
        res = subprocess.run(
            [
                engine_shared.resolve_ffmpeg(), "-y", "-v", "error",
                "-i", original_mp4,
                "-map", f"0:s:{chosen_idx}",
                "-vn", "-an", "-dn",
                "-c:s", "srt", raw_srt,
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=120,
            creationflags=engine_shared.SUBPROCESS_FLAGS,
        )
        if res.returncode == 0 and os.path.isfile(raw_srt) and os.path.getsize(raw_srt) > 10:
            stats = subtitle_censor.censor_subtitle_file(
                raw_srt, clean_srt, rules, allowlist_phrases=allowlist_phrases
            )
            print(
                f"INFO: Synced embedded subtitle track {chosen_idx + 1} censored "
                f"({stats.get('replacements', 0)} word(s) masked).",
                flush=True,
            )
            return clean_srt, (chosen_idx, sub_dir)
        import shutil
        shutil.rmtree(sub_dir, ignore_errors=True)
    except Exception as e:
        print(f"DEBUG: Embedded subtitle auto-censor skipped: {e}", flush=True)
    return None, None


def hunt_target_words(
    words_data,
    raw_words,
    start_padding,
    end_padding,
    fuzzy_matching=True,
    fuzzy_threshold=0.82,
    wide_mode=False,
    allowlist_phrases=None,
    emit_logs=True,
):
    """Scan a word timeline for exact + fuzzy hits of a word list.
    Returns mute_regions [(start, end, display_text), ...].

    Optimized: pre-cleans timeline tokens once and uses O(1) dict lookup for Pass 1
    and first-letter bucketing for Pass 2 (>100x faster on feature-length movies).
    Also detects hyphenated compounds ('fucking-hell'), self-censored tokens ('f***'),
    and skips spans protected by context-aware allowlist phrases ('god bless', 'thank god').
    """
    target_mappings = engine_shared.expand_target_phrases(raw_words, preserve_mapping=True)
    if not target_mappings or not words_data:
        return []

    # Build O(1) exact lookup grouped by phrase length (longest first)
    exact_by_len = {}
    fuzzy_by_len_char = {}
    target_roots = set()
    for phrase, canon_name in target_mappings:
        plen = len(phrase)
        key = tuple(phrase)
        exact_by_len.setdefault(plen, {})[key] = canon_name
        target_roots.add(canon_name)
        if phrase and phrase[0]:
            fuzzy_by_len_char.setdefault((plen, phrase[0][0]), []).append((phrase, canon_name))
    sorted_lengths = sorted(exact_by_len.keys(), reverse=True)

    # Pre-clean all timeline words once (eliminates millions of redundant regex calls)
    n_words = len(words_data)
    cleaned = [clean_word(w.get("word", "")) for w in words_data]
    protected_indices = _build_protected_allowlist_indices(cleaned, allowlist_phrases)

    mute_regions = []
    i = 0
    while i < n_words:
        if i in protected_indices:
            i += 1
            continue
        match_found = False

        # --- Pass 1: Exact O(1) n-gram match (longest phrase first) ---
        for plen in sorted_lengths:
            if i + plen <= n_words and not any(k in protected_indices for k in range(i, i + plen)):
                seq_key = tuple(cleaned[i : i + plen])
                canon_name = exact_by_len[plen].get(seq_key)
                if canon_name is not None:
                    s_t, e_t = _compute_safe_bounds(
                        words_data[i]["start"],
                        words_data[i + plen - 1]["end"],
                        plen,
                        start_padding,
                        end_padding,
                        wide_mode,
                    )
                    matched_display = " ".join(seq_key)
                    mute_regions.append((s_t, e_t, matched_display))
                    if emit_logs:
                        _emit_mute_hit(s_t, e_t, matched_display, canon_name=canon_name)
                    i += plen
                    match_found = True
                    break

        # --- Pass 1b: Hyphenated compound / self-censored token ('fucking-hell', 'f***') ---
        if not match_found:
            raw_tok = words_data[i].get("word", "") or ""
            # Check self-censored asterisk profanity
            censored_root = _match_self_censored_token(raw_tok)
            if censored_root and censored_root in target_roots:
                s_t, e_t = _compute_safe_bounds(
                    words_data[i]["start"], words_data[i]["end"], 1, start_padding, end_padding, wide_mode
                )
                mute_regions.append((s_t, e_t, censored_root))
                if emit_logs:
                    _emit_mute_hit(s_t, e_t, censored_root, canon_name=censored_root)
                i += 1
                match_found = True
            elif "-" in raw_tok or "/" in raw_tok:
                sub_parts = [clean_word(p) for p in re.split(r"[-/]+", raw_tok) if clean_word(p)]
                single_exact = exact_by_len.get(1, {})
                for sp in sub_parts:
                    canon_name = single_exact.get((sp,))
                    if canon_name is not None:
                        s_t, e_t = _compute_safe_bounds(
                            words_data[i]["start"], words_data[i]["end"], 1, start_padding, end_padding, wide_mode
                        )
                        mute_regions.append((s_t, e_t, sp))
                        if emit_logs:
                            _emit_mute_hit(s_t, e_t, sp, canon_name=canon_name)
                        i += 1
                        match_found = True
                        break

        # --- Pass 2: Fuzzy phonetic match (first-letter bucketed) ---
        if not match_found and fuzzy_matching:
            first_tok = cleaned[i]
            if first_tok:
                first_ch = first_tok[0]
                for plen in sorted_lengths:
                    if i + plen > n_words:
                        continue
                    candidates = fuzzy_by_len_char.get((plen, first_ch))
                    if not candidates:
                        continue
                    sequence = cleaned[i : i + plen]
                    if not any(sequence):
                        continue
                    for phrase, canon_name in candidates:
                        if sequence == phrase:
                            continue
                        if phrase_fuzzy_match(sequence, phrase, fuzzy_threshold, canon_name=canon_name):
                            s_t, e_t = _compute_safe_bounds(
                                words_data[i]["start"],
                                words_data[i + plen - 1]["end"],
                                plen,
                                start_padding,
                                end_padding,
                                wide_mode,
                            )
                            matched_display = " ".join(sequence)
                            target_display = " ".join(phrase)
                            mute_regions.append((s_t, e_t, target_display))
                            if emit_logs:
                                _emit_mute_hit(
                                    s_t, e_t, target_display,
                                    canon_name=canon_name, is_fuzzy=True, raw_matched=matched_display,
                                )
                            i += plen
                            match_found = True
                            break
                    if match_found:
                        break

        if not match_found:
            i += 1

    return mute_regions


def normalize_mute_mode_and_bleep(mute_mode, bleep_style="1000hz", use_bleep=False):
    """Map UI censor mode aliases ('soft_chime', 'custom_wav') onto FFmpeg/worker modes."""
    m = (mute_mode or "silence").strip().lower()
    bs = (bleep_style or "1000hz").strip().lower()
    if m == "soft_chime":
        return "bleep", "soft_chime"
    if m == "custom_wav":
        return "bleep", "custom_wav"
    if use_bleep and m == "silence":
        return "bleep", bs
    return m, bs


def apply_censor(
    original_mp4,
    json_path,
    final_output,
    total_duration=0,
    wide_mode=False,
    custom_words=None,
    custom_mutes=None,
    audio_track_index=0,
    version_tracks=None,
    pre_probed_tracks=None,
    pre_probed_media=None,
    progress_range=(75, 99),
    edition=None,
):
    words_data = []
    if custom_mutes is None:
        print("Loading timestamp timeline...", flush=True)
        if not os.path.exists(json_path):
            print(f"ERROR: Transcription timeline file not found at: {json_path}", flush=True)
            return False
        try:
            with open(json_path, "r", encoding="utf-8") as f:
                raw = json.load(f)
            words_data = raw.get("words", []) if isinstance(raw, dict) else raw
        except Exception as e:
            print(f"ERROR: Failed to load timeline JSON: {e}", flush=True)
            return False

    try:
        settings_path = engine_shared.get_settings_path()
        with open(settings_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
    except Exception:
        cfg = {}

    start_padding = cfg.get("start_padding", 0.15)
    end_padding = cfg.get("end_padding", 0.3)
    fade_duration = cfg.get("fade_duration", 0.15)
    fuzzy_matching = cfg.get("fuzzy_matching", True)
    fuzzy_threshold = cfg.get("fuzzy_threshold", 0.82)
    use_nvenc = cfg.get("use_nvenc", False)
    use_bleep = cfg.get("use_bleep", False)
    mute_mode = (cfg.get("mute_mode") or "silence").strip().lower()
    bleep_style = (cfg.get("bleep_style") or "1000hz").strip().lower()
    custom_bleep_wav = (cfg.get("custom_bleep_wav") or "").strip()
    keep_other_audio_tracks = cfg.get("keep_other_audio_tracks", True)
    keep_original_selected_track = cfg.get("keep_original_selected_track", False)
    keep_subtitles = cfg.get("keep_subtitles", True)
    allowlist_enabled = bool(cfg.get("allowlist_enabled", True))
    allowlist_phrases = (
        cfg.get("allowlist_phrases", engine_shared.DEFAULT_ALLOWLIST_PHRASES)
        if allowlist_enabled
        else None
    )
    hybrid_sub_check = bool(cfg.get("hybrid_subtitle_crosscheck", False))
    auto_censor_subs = bool(cfg.get("auto_censor_subtitles", False))
    export_edl_report = bool(cfg.get("export_edl_report", False))
    surgical_phoneme_dip = bool(cfg.get("surgical_phoneme_dip", False))
    phoneme_dip_style = (cfg.get("phoneme_dip_style") or "phoneme_core").strip().lower()
    lang_pref = (cfg.get("language") or "en").strip().lower()

    if wide_mode:
        start_padding += 0.25
        end_padding += 0.20

    mute_regions = []
    version_plans = None
    active_raw_words_for_subs = []

    # Cache subtitle stream metadata once (avoids 3-5 redundant ffprobe calls per movie)
    _cached_sub_streams = None

    def _get_sub_streams():
        nonlocal _cached_sub_streams
        if _cached_sub_streams is None:
            if isinstance(pre_probed_media, dict) and "subtitle_streams" in pre_probed_media:
                _cached_sub_streams = pre_probed_media.get("subtitle_streams") or []
            else:
                _cached_sub_streams = engine_shared.probe_media(original_mp4).get("subtitle_streams") or []
        return _cached_sub_streams

    print("[MUTES_RESET]", flush=True)
    if custom_mutes is not None:
        norm_mutes = normalize_custom_mutes(custom_mutes)
        if wide_mode:
            mute_regions = [
                (max(0.0, s - 0.25), e + 0.20, w)
                for s, e, w in norm_mutes
            ]
        else:
            mute_regions = norm_mutes
        active_raw_words_for_subs = list(custom_words or cfg.get("filter_words", []))
        print(f"Using {len(mute_regions)} custom/edited mutes directly.", flush=True)
        for start_time, end_time, matched_display in mute_regions:
            _emit_mute_hit(start_time, end_time, matched_display)
    else:
        raw_words = []
        if custom_words and len(custom_words) > 0:
            raw_words = custom_words
        else:
            try:
                settings_path = engine_shared.get_settings_path()
                with open(settings_path, "r", encoding="utf-8") as f:
                    config = json.load(f)
                    raw_words = config.get("filter_words", [])
            except FileNotFoundError:
                print("Could not find settings.json! Muting aborted.", flush=True)
                return False
        active_raw_words_for_subs = list(raw_words)

        if version_tracks:
            version_plans = []
            for v in version_tracks:
                v_name = (v.get("name") or "Version").strip() or "Version"
                v_words = v.get("words") or []
                if not v_words:
                    print(f"VERSION TRACK '{v_name}': no words, skipping.", flush=True)
                    continue
                print(f"VERSION TRACK '{v_name}': hunting {len(v_words)} words...", flush=True)
                regions = hunt_target_words(
                    words_data, v_words, start_padding, end_padding,
                    fuzzy_matching, fuzzy_threshold, wide_mode,
                    allowlist_phrases=allowlist_phrases,
                )
                if hybrid_sub_check:
                    extra_sub = _find_subtitle_fallback_mutes(
                        original_mp4, v_words, regions, start_padding, end_padding,
                        allowlist_phrases=allowlist_phrases, lang_code=lang_pref,
                        pre_probed_subs=_get_sub_streams(),
                    )
                    if extra_sub:
                        regions.extend(extra_sub)
                print(f"VERSION TRACK '{v_name}': {len(regions)} mutes", flush=True)
                version_plans.append({"name": v_name, "regions": regions})
            if not version_plans:
                version_plans = None

        if version_plans is not None:
            mute_regions = [r for v in version_plans for r in v["regions"]]
        else:
            print("Hunting down target phrases...", flush=True)
            mute_regions = hunt_target_words(
                words_data, raw_words, start_padding, end_padding,
                fuzzy_matching, fuzzy_threshold, wide_mode,
                allowlist_phrases=allowlist_phrases,
            )
            if hybrid_sub_check:
                extra_sub = _find_subtitle_fallback_mutes(
                    original_mp4, raw_words, mute_regions, start_padding, end_padding,
                    allowlist_phrases=allowlist_phrases, lang_code=lang_pref,
                    pre_probed_subs=_get_sub_streams(),
                )
                if extra_sub:
                    mute_regions.extend(extra_sub)

    print(f"Applying {len(mute_regions)} censor mutes directly to the video...", flush=True)

    out_ext = os.path.splitext(final_output)[1].lower()
    is_mp4_like = out_ext in (".mp4", ".m4v", ".mov")

    if not mute_regions:
        print("No targets found! Copying original video...", flush=True)
        copy_cmd = [engine_shared.resolve_ffmpeg(), "-y", "-i", original_mp4, "-map", "0:v?", "-map", "0:a?"]
        if not is_mp4_like:
            copy_cmd.extend(["-map", "0:s?", "-map", "0:t?"])
        copy_cmd.extend(["-c", "copy", final_output])
        res = subprocess.run(
            copy_cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=600,
            creationflags=engine_shared.SUBPROCESS_FLAGS,
        )
        return res.returncode == 0

    mute_mode, bleep_style = normalize_mute_mode_and_bleep(
        mute_mode, bleep_style, use_bleep=use_bleep
    )

    # Optional 1-click synced subtitle censoring (prepared once and shared by AI & FFmpeg paths)
    censored_srt_path = None
    censored_sub_meta = None
    if auto_censor_subs and keep_subtitles and active_raw_words_for_subs:
        censored_srt_path, censored_sub_meta = _auto_censor_subtitles_for_output(
            original_mp4,
            final_output,
            active_raw_words_for_subs,
            lang_code=lang_pref,
            allowlist_phrases=allowlist_phrases,
            pre_probed_subs=_get_sub_streams(),
        )

    effective_fade = fade_duration
    if surgical_phoneme_dip and custom_mutes is None and not wide_mode and mute_regions:
        import phoneme_aligner
        if pre_probed_tracks is None:
            pre_probed_tracks = engine_shared.probe_audio_tracks(original_mp4)
        _t_idx = max(0, min(int(audio_track_index), len(pre_probed_tracks) - 1)) if pre_probed_tracks else 0
        _t_info = pre_probed_tracks[_t_idx] if pre_probed_tracks else {}
        _iso_c = track_has_center_channel(_t_info) and not bool(cfg.get("vocal_only_mute", False))
        _any_aligned = 0
        if version_plans is not None:
            for _vplan in version_plans:
                _refined, _st = phoneme_aligner.refine_mute_regions_with_ctc(
                    original_mp4, words_data, _vplan["regions"],
                    stream_index=_t_idx, total_duration=total_duration,
                    style=phoneme_dip_style, audio_start_time=_t_info.get("start_time"),
                    isolate_center=_iso_c,
                )
                _vplan["regions"] = _refined
                _any_aligned += int(_st.get("aligned", 0))
            if _any_aligned > 0:
                mute_regions = [r for _vp in version_plans for r in _vp["regions"]]
        else:
            _refined, _st = phoneme_aligner.refine_mute_regions_with_ctc(
                original_mp4, words_data, mute_regions,
                stream_index=_t_idx, total_duration=total_duration,
                style=phoneme_dip_style, audio_start_time=_t_info.get("start_time"),
                isolate_center=_iso_c,
            )
            _any_aligned = int(_st.get("aligned", 0))
            if _any_aligned > 0:
                mute_regions = _refined
        if _any_aligned > 0:
            effective_fade = min(float(fade_duration), 0.030)
            print("[MUTES_RESET]", flush=True)
            for _rs, _re, _rw in mute_regions:
                _emit_mute_hit(_rs, _re, _rw)

    if version_plans is not None:
        chain_plans = []
        for c_idx, v in enumerate(version_plans):
            chains, raw_windows = build_silence_chains(v["regions"], effective_fade, mute_mode)
            chain_plans.append({
                "out_label": f"out_a{c_idx}",
                "chains": chains,
                "raw_windows": raw_windows,
                "regions": merge_mute_regions(v["regions"]),
                "title": v["name"],
            })
    else:
        chains, raw_windows = build_silence_chains(mute_regions, effective_fade, mute_mode)
        chain_plans = [{
            "out_label": "out_a",
            "chains": chains,
            "raw_windows": raw_windows,
            "regions": merge_mute_regions(mute_regions),
            "title": None,
        }]
    version_mode = version_plans is not None
    n_chains = len(chain_plans)

    # Multi-track audio detection
    all_audio_tracks = pre_probed_tracks if pre_probed_tracks is not None else engine_shared.probe_audio_tracks(original_mp4)
    total_audio_tracks = len(all_audio_tracks) if all_audio_tracks else 1
    selected_idx = max(0, min(int(audio_track_index), total_audio_tracks - 1)) if total_audio_tracks > 0 else 0
    selected_track = all_audio_tracks[selected_idx] if all_audio_tracks and selected_idx < len(all_audio_tracks) else {}

    sel_enc, sel_br, sel_warn = encode_args_for_track(selected_track)
    # MP4 container rejects raw PCM audio -> encode as AAC
    if is_mp4_like and sel_enc.startswith("pcm_"):
        sel_enc = "aac"
        sel_br = 640_000 if int(selected_track.get("channels") or 2) > 2 else 320_000
    if sel_warn:
        print(f"WARNING: {sel_warn}", flush=True)
    src_desc = selected_track.get("codec", "?")
    if selected_track.get("bit_rate"):
        src_desc += f" {selected_track['bit_rate'] // 1000}kbps"
    if selected_track.get("channel_layout"):
        src_desc += f" {selected_track['channel_layout']}"
    br_desc = f" @ {sel_br // 1000} kbps" if sel_br else ""
    print(
        f"INFO: Muting audio track {selected_idx + 1}/{total_audio_tracks} "
        f"(source: {src_desc}) -> re-encoding with '{sel_enc}'{br_desc}",
        flush=True,
    )

    center_only = bool(cfg.get("center_only_mute", False))
    vocal_only_mute = bool(cfg.get("vocal_only_mute", False))
    layout_str = (selected_track.get("channel_layout") or "").strip()
    sel_channels = int(selected_track.get("channels") or 2)
    sel_sr = int(selected_track.get("sample_rate") or 48000)
    if (center_only or vocal_only_mute) and not layout_str and sel_channels >= 3:
        layout_str = CHANNEL_COUNT_DEFAULT_LAYOUT.get(sel_channels, "")

    p_lo, p_hi = progress_range

    # ── AI Surgical Vocal/Dialogue Mute path (single-pass for 1 or N version tracks!) ──
    if vocal_only_mute:
        import vocal_separator
        if vocal_separator.is_available():
            req_sep_eng = (cfg.get("vocal_separator_engine") or "htdemucs").strip().lower()
            _res_eid, sep_eng_name, _, _, _ = vocal_separator.resolve_separator_engine(
                req_sep_eng, for_extraction=False
            )
            print(
                f"INFO: {sep_eng_name} AI Vocal-Only Mute active ({sel_channels}ch {layout_str or 'default'} "
                f"@ {sel_sr} Hz, mode={mute_mode}) - vocals & L/R reverb stripped during profanity; music & FX preserved.",
                flush=True,
            )
            ai_temp_dir = tempfile.mkdtemp(prefix="mm_ai_mute_")
            try:
                ai_ext = ".m4a" if (is_mp4_like and sel_enc == "aac") else ".mka"
                ai_prog_end = p_lo + int((p_hi - p_lo) * 0.78)
                ai_track_files = [None] * len(chain_plans)
                active_specs = []

                for c_idx, plan in enumerate(chain_plans):
                    if not plan["regions"]:
                        continue
                    out_track_path = os.path.join(ai_temp_dir, f"muted_track_{c_idx}{ai_ext}")
                    ai_track_files[c_idx] = out_track_path
                    active_specs.append({
                        "output_audio": out_track_path,
                        "mute_regions": plan["regions"],
                    })

                ai_ok = True
                if active_specs and not engine_shared.is_cancelled():
                    ai_ok = vocal_separator.mute_vocals_tracks_multi(
                        input_media=original_mp4,
                        stream_index=selected_idx,
                        output_tracks=active_specs,
                        channels=sel_channels,
                        sample_rate=sel_sr,
                        channel_layout=layout_str,
                        encoder=sel_enc,
                        bitrate=sel_br,
                        fade_duration=effective_fade,
                        mute_mode=mute_mode,
                        bleep_style=bleep_style,
                        custom_bleep_wav=custom_bleep_wav,
                        audio_start_time=selected_track.get("start_time"),
                        total_duration=total_duration,
                        progress_range=(p_lo, ai_prog_end),
                        engine=req_sep_eng,
                    )
                elif engine_shared.is_cancelled():
                    ai_ok = False

                if ai_ok and not engine_shared.is_cancelled():
                    lang_sel_ai = (selected_track.get("lang_code") or "").strip()
                    if lang_sel_ai == "und":
                        lang_sel_ai = ""

                    remux_cmd = [engine_shared.resolve_ffmpeg(), "-y"]
                    if use_nvenc:
                        remux_cmd.extend(["-hwaccel", "cuda", "-hwaccel_output_format", "cuda"])
                    remux_cmd.extend(["-i", original_mp4])

                    plan_input_idx = {}
                    next_in = 1
                    for c_idx, path_i in enumerate(ai_track_files):
                        if path_i:
                            remux_cmd.extend(["-i", path_i])
                            plan_input_idx[c_idx] = next_in
                            next_in += 1

                    censored_sub_input_idx = None
                    if censored_srt_path and os.path.isfile(censored_srt_path):
                        remux_cmd.extend(["-i", censored_srt_path])
                        censored_sub_input_idx = next_in
                        next_in += 1

                    remux_cmd.extend(["-map", "0:v:0?", "-map_metadata", "0", "-map_chapters", "0"])
                    codec_args_ai = []
                    out_a_idx = 0

                    for t_i in range(total_audio_tracks):
                        if t_i == selected_idx:
                            if version_mode:
                                for c_idx, plan in enumerate(chain_plans):
                                    if c_idx in plan_input_idx:
                                        remux_cmd.extend(["-map", f"{plan_input_idx[c_idx]}:a:0"])
                                    else:
                                        remux_cmd.extend(["-map", f"0:a:{selected_idx}"])
                                    codec_args_ai.extend([f"-c:a:{out_a_idx}", "copy"])
                                    if lang_sel_ai:
                                        codec_args_ai.extend([f"-metadata:s:a:{out_a_idx}", f"language={lang_sel_ai}"])
                                    if plan.get("title"):
                                        codec_args_ai.extend([f"-metadata:s:a:{out_a_idx}", f"title={plan['title']}"])
                                    is_def = bool(selected_track.get("is_default")) and c_idx == 0 and not keep_original_selected_track
                                    codec_args_ai.extend([f"-disposition:a:{out_a_idx}", "default" if is_def else "0"])
                                    out_a_idx += 1
                            else:
                                if 0 in plan_input_idx:
                                    remux_cmd.extend(["-map", f"{plan_input_idx[0]}:a:0"])
                                else:
                                    remux_cmd.extend(["-map", f"0:a:{selected_idx}"])
                                codec_args_ai.extend([f"-c:a:{out_a_idx}", "copy"])
                                if lang_sel_ai:
                                    codec_args_ai.extend([f"-metadata:s:a:{out_a_idx}", f"language={lang_sel_ai}"])
                                orig_title = (selected_track.get("title") or "").strip()
                                if orig_title:
                                    codec_args_ai.extend([f"-metadata:s:a:{out_a_idx}", f"title={orig_title}"])
                                codec_args_ai.extend([
                                    f"-disposition:a:{out_a_idx}",
                                    "default" if bool(selected_track.get("is_default")) else "0",
                                ])
                                out_a_idx += 1

                            if version_mode and keep_original_selected_track:
                                remux_cmd.extend(["-map", f"0:a:{selected_idx}"])
                                codec_args_ai.extend([f"-c:a:{out_a_idx}", "copy"])
                                out_a_idx += 1
                        elif keep_other_audio_tracks:
                            remux_cmd.extend(["-map", f"0:a:{t_i}"])
                            codec_args_ai.extend([f"-c:a:{out_a_idx}", "copy"])
                            out_a_idx += 1

                    if not is_mp4_like:
                        remux_cmd.extend(["-map", "0:t?"])
                        codec_args_ai.extend(["-c:t", "copy"])

                    if keep_subtitles:
                        if censored_sub_input_idx is not None and censored_sub_meta is not None:
                            replaced_s_idx = censored_sub_meta[0]
                            sub_streams = _get_sub_streams()
                            out_s_idx = 0
                            for s_idx, s in enumerate(sub_streams):
                                sc = (s.get("codec_name") or "").lower()
                                if s_idx == replaced_s_idx:
                                    remux_cmd.extend(["-map", f"{censored_sub_input_idx}:s:0"])
                                    codec_args_ai.extend([f"-c:s:{out_s_idx}", "mov_text" if is_mp4_like else "srt"])
                                    s_lang = ((s.get("tags") or {}).get("language") or lang_pref or "eng")
                                    codec_args_ai.extend([f"-metadata:s:s:{out_s_idx}", f"language={s_lang}"])
                                    codec_args_ai.extend([f"-metadata:s:s:{out_s_idx}", "title=Clean Subtitles"])
                                    out_s_idx += 1
                                elif not is_mp4_like:
                                    remux_cmd.extend(["-map", f"0:s:{s_idx}"])
                                    codec_args_ai.extend([f"-c:s:{out_s_idx}", "copy"])
                                    out_s_idx += 1
                                elif sc == "mov_text":
                                    remux_cmd.extend(["-map", f"0:s:{s_idx}"])
                                    codec_args_ai.extend([f"-c:s:{out_s_idx}", "copy"])
                                    out_s_idx += 1
                                elif sc in ("subrip", "srt", "ass", "ssa", "webvtt", "text"):
                                    remux_cmd.extend(["-map", f"0:s:{s_idx}"])
                                    codec_args_ai.extend([f"-c:s:{out_s_idx}", "mov_text"])
                                    out_s_idx += 1
                        elif not is_mp4_like:
                            remux_cmd.extend(["-map", "0:s?", "-c:s", "copy"])
                        else:
                            sub_streams = _get_sub_streams()
                            out_s_idx = 0
                            for s_idx, s in enumerate(sub_streams):
                                sc = (s.get("codec_name") or "").lower()
                                if sc == "mov_text":
                                    remux_cmd.extend(["-map", f"0:s:{s_idx}"])
                                    codec_args_ai.extend([f"-c:s:{out_s_idx}", "copy"])
                                    out_s_idx += 1
                                elif sc in ("subrip", "srt", "ass", "ssa", "webvtt", "text"):
                                    remux_cmd.extend(["-map", f"0:s:{s_idx}"])
                                    codec_args_ai.extend([f"-c:s:{out_s_idx}", "mov_text"])
                                    out_s_idx += 1

                    if use_nvenc:
                        remux_cmd.extend(["-c:v", "hevc_nvenc", "-cq", "28", "-preset", "p6", "-tune", "hq"])
                    else:
                        remux_cmd.extend(["-c:v", "copy"])

                    remux_cmd.extend(codec_args_ai)
                    remux_cmd.extend(["-progress", "pipe:1", "-nostats", final_output])

                    print(f"Remuxing {sep_eng_name} vocal-muted audio into final output...", flush=True)
                    proc_mux = subprocess.Popen(
                        remux_cmd,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                        creationflags=engine_shared.SUBPROCESS_FLAGS,
                    )
                    engine_shared.register_active_process(proc_mux)
                    try:
                        for line in proc_mux.stdout:
                            if "out_time_us=" in line:
                                try:
                                    val = line.split("=", 1)[1].strip()
                                    if val != "N/A":
                                        seconds = max(0.0, int(val) / 1_000_000.0)
                                        print(f"[OUT_TIME] {seconds:.3f}", flush=True)
                                        if total_duration > 0:
                                            frac = max(0.0, min(1.0, seconds / total_duration))
                                            prog = ai_prog_end + int(frac * (p_hi - ai_prog_end))
                                            print(f"[PROGRESS] {max(ai_prog_end, min(p_hi, prog))}", flush=True)
                                except Exception:
                                    pass
                            elif "total_size=" in line:
                                try:
                                    val = line.split("=", 1)[1].strip()
                                    if val != "N/A":
                                        size_mb = round(int(val) / (1024 * 1024), 2)
                                        print(f"[CURRENT_SIZE] {size_mb}", flush=True)
                                except Exception:
                                    pass
                            elif line.strip():
                                print(line.strip(), flush=True)
                        proc_mux.wait()
                    finally:
                        engine_shared.clear_active_process(proc_mux)

                    if engine_shared.is_cancelled():
                        try:
                            if os.path.exists(final_output):
                                os.remove(final_output)
                        except Exception:
                            pass
                        return False

                    if proc_mux.returncode == 0:
                        if export_edl_report:
                            _wc = {}
                            for _, _, _p in mute_regions:
                                _k = str(_p or "").strip().lower()
                                if _k:
                                    _wc[_k] = _wc.get(_k, 0) + 1
                            edl_p, rep_p = engine_shared.export_edl_and_report(
                                final_output, mute_regions, word_counts=_wc, edition=edition
                            )
                            if edl_p:
                                print(f"INFO: Exported EDL & Clean Report: {edl_p}", flush=True)
                        if censored_sub_meta and os.path.isdir(censored_sub_meta[1]):
                            import shutil
                            shutil.rmtree(censored_sub_meta[1], ignore_errors=True)
                        print(f"Success! Your final Plex-ready file is saved ({sep_eng_name} Vocal-Only Mute).", flush=True)
                        return True
                    print(
                        f"WARNING: {sep_eng_name} remux exited with code {proc_mux.returncode} - falling back to standard FFmpeg mute.",
                        flush=True,
                    )
                elif engine_shared.is_cancelled():
                    return False
                else:
                    print(f"WARNING: {sep_eng_name} vocal muting failed - falling back to standard FFmpeg mute.", flush=True)
            finally:
                import shutil
                shutil.rmtree(ai_temp_dir, ignore_errors=True)
                # NOTE: Keep censored_sub_meta alive if falling back to standard FFmpeg mute below!
        else:
            print("WARNING: HTDemucs Vocal-Only Mute requested but HTDemucs runtime not found - using standard FFmpeg mute.", flush=True)

    center_labels = None
    if center_only and sel_channels >= 3:
        center_labels = build_center_labels(layout_str)
        if center_labels:
            print(
                f"INFO: Center-only mute active (layout '{layout_str}') - only the FC "
                f"dialogue channel is silenced; music/effects channels keep playing.",
                flush=True,
            )
        else:
            print(
                f"INFO: Layout '{layout_str or 'unknown'}' is not in the center-mute "
                f"map - muting the full track instead.",
                flush=True,
            )

    lang_sel = (selected_track.get("lang_code") or "").strip()
    if lang_sel == "und":
        lang_sel = ""

    audio_specs = []
    for t_i in range(total_audio_tracks):
        if t_i == selected_idx:
            if version_mode:
                for c_idx, plan in enumerate(chain_plans):
                    audio_specs.append({
                        "kind": "filtered",
                        "out_label": plan["out_label"],
                        "enc": sel_enc,
                        "br": sel_br,
                        "lang": lang_sel,
                        "title": plan["title"],
                        "default": bool(selected_track.get("is_default")) and c_idx == 0 and not keep_original_selected_track,
                    })
            else:
                audio_specs.append({
                    "kind": "filtered",
                    "out_label": "out_a",
                    "enc": sel_enc,
                    "br": sel_br,
                    "lang": lang_sel,
                    "title": (selected_track.get("title") or "").strip(),
                    "default": bool(selected_track.get("is_default")),
                })
            if keep_original_selected_track:
                audio_specs.append({
                    "kind": "copy",
                    "src": f"0:a:{selected_idx}",
                    "clear_default": not version_mode,
                })
        elif keep_other_audio_tracks:
            audio_specs.append({"kind": "copy", "src": f"0:a:{t_i}", "clear_default": False})

    def _build_graph(with_center):
        labels = center_labels if with_center else None
        if version_mode:
            parts = []
            if n_chains > 1:
                split_labels = "".join(f"[s{i}]" for i in range(n_chains))
                parts.append(f"[0:a:{selected_idx}]asplit={n_chains}{split_labels}")
            for i, plan in enumerate(chain_plans):
                src = f"[s{i}]" if n_chains > 1 else None
                parts.append(build_filtergraph(
                    selected_idx, plan["chains"], mute_mode, plan["raw_windows"],
                    center_labels=labels, layout_str=layout_str,
                    source_label=src, out_label=plan["out_label"], tag=str(i),
                    sample_rate=sel_sr, channels=sel_channels,
                    bleep_style=bleep_style, custom_bleep_wav=custom_bleep_wav,
                ))
            return ";".join(parts)
        return build_filtergraph(
            selected_idx, chain_plans[0]["chains"], mute_mode, chain_plans[0]["raw_windows"],
            center_labels=labels, layout_str=layout_str,
            sample_rate=sel_sr, channels=sel_channels,
            bleep_style=bleep_style, custom_bleep_wav=custom_bleep_wav,
        )

    def _run_with_graph(graph, hw_decode=True):
        # Write filtergraph to system temp dir (never read-only Program Files!)
        fd, filter_script_path = tempfile.mkstemp(prefix="mm_filter_", suffix=".txt")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(graph)

            ffmpeg_exe = engine_shared.resolve_ffmpeg()
            fc_file_flag = _get_filter_complex_file_flag(ffmpeg_exe)
            command = [ffmpeg_exe, "-y"]
            if use_nvenc and hw_decode:
                command.extend(["-hwaccel", "cuda", "-hwaccel_output_format", "cuda"])

            command.extend(["-i", original_mp4])
            has_censored_sub = bool(censored_srt_path and os.path.isfile(censored_srt_path) and censored_sub_meta)
            if has_censored_sub:
                command.extend(["-i", censored_srt_path])

            command.extend([
                fc_file_flag, filter_script_path,
                "-map", "0:v:0?",
                "-map_metadata", "0",
                "-map_chapters", "0",
            ])

            codec_args = []
            for o_i, spec in enumerate(audio_specs):
                if spec["kind"] == "filtered":
                    command.extend(["-map", f"[{spec['out_label']}]"])
                    codec_args.extend([f"-c:a:{o_i}", spec["enc"]])
                    if spec.get("br"):
                        codec_args.extend([f"-b:a:{o_i}", str(spec["br"])])
                    # Fix libopus surround crash on 5.1(side) / >2ch
                    if spec["enc"] == "libopus" and sel_channels > 2:
                        codec_args.extend([f"-mapping_family:a:{o_i}", "1"])

                    lang = (spec.get("lang") or "").strip()
                    if lang and lang != "und":
                        codec_args.extend([f"-metadata:s:a:{o_i}", f"language={lang}"])
                    title = (spec.get("title") or "").strip()
                    if title:
                        codec_args.extend([f"-metadata:s:a:{o_i}", f"title={title}"])
                    codec_args.extend([f"-disposition:a:{o_i}", "default" if spec.get("default") else "0"])
                else:
                    command.extend(["-map", spec["src"]])
                    codec_args.extend([f"-c:a:{o_i}", "copy"])
                    if spec.get("clear_default"):
                        codec_args.extend([f"-disposition:a:{o_i}", "0"])

            # Embedded fonts/attachments (MKV only — MP4 rejects attachment streams)
            if not is_mp4_like:
                command.extend(["-map", "0:t?"])
                codec_args.extend(["-c:t", "copy"])

            # Subtitle tracks pass through (with 1-click auto-censored replacement + indexed MP4 codecs!)
            if keep_subtitles:
                if has_censored_sub:
                    replaced_s_idx = censored_sub_meta[0]
                    sub_streams = _get_sub_streams()
                    out_s_idx = 0
                    for s_idx, s in enumerate(sub_streams):
                        sc = (s.get("codec_name") or "").lower()
                        if s_idx == replaced_s_idx:
                            command.extend(["-map", "1:s:0"])
                            codec_args.extend([f"-c:s:{out_s_idx}", "mov_text" if is_mp4_like else "srt"])
                            s_lang = ((s.get("tags") or {}).get("language") or lang_pref or "eng")
                            codec_args.extend([f"-metadata:s:s:{out_s_idx}", f"language={s_lang}"])
                            codec_args.extend([f"-metadata:s:s:{out_s_idx}", "title=Clean Subtitles"])
                            out_s_idx += 1
                        elif not is_mp4_like:
                            command.extend(["-map", f"0:s:{s_idx}"])
                            codec_args.extend([f"-c:s:{out_s_idx}", "copy"])
                            out_s_idx += 1
                        elif sc == "mov_text":
                            command.extend(["-map", f"0:s:{s_idx}"])
                            codec_args.extend([f"-c:s:{out_s_idx}", "copy"])
                            out_s_idx += 1
                        elif sc in ("subrip", "srt", "ass", "ssa", "webvtt", "text"):
                            command.extend(["-map", f"0:s:{s_idx}"])
                            codec_args.extend([f"-c:s:{out_s_idx}", "mov_text"])
                            out_s_idx += 1
                elif not is_mp4_like:
                    command.extend(["-map", "0:s?", "-c:s", "copy"])
                else:
                    # Only copy mov_text subtitles into MP4; convert text subs with per-stream -c:s:{i}
                    sub_streams = _get_sub_streams()
                    out_s_idx = 0
                    for s_idx, s in enumerate(sub_streams):
                        sc = (s.get("codec_name") or "").lower()
                        if sc == "mov_text":
                            command.extend(["-map", f"0:s:{s_idx}"])
                            codec_args.extend([f"-c:s:{out_s_idx}", "copy"])
                            out_s_idx += 1
                        elif sc in ("subrip", "srt", "ass", "ssa", "webvtt", "text"):
                            command.extend(["-map", f"0:s:{s_idx}"])
                            codec_args.extend([f"-c:s:{out_s_idx}", "mov_text"])
                            out_s_idx += 1

            print(
                f"DEBUG: Running ffmpeg command: {' '.join(command[:6])}... "
                f"({len(audio_specs)} audio track(s) -> output)",
                flush=True,
            )

            if use_nvenc:
                command.extend(["-c:v", "hevc_nvenc", "-cq", "28", "-preset", "p6", "-tune", "hq"])
            else:
                command.extend(["-c:v", "copy"])

            command.extend(codec_args)
            command.extend(["-progress", "pipe:1", "-nostats", final_output])

            process = subprocess.Popen(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                creationflags=engine_shared.SUBPROCESS_FLAGS,
            )
            engine_shared.register_active_process(process)

            try:
                for line in process.stdout:
                    if "out_time_us=" in line:
                        try:
                            val = line.split("=", 1)[1].strip()
                            if val != "N/A":
                                micros = int(val)
                                seconds = max(0.0, micros / 1_000_000.0)
                                print(f"[OUT_TIME] {seconds:.3f}", flush=True)
                                if total_duration > 0:
                                    frac = max(0.0, min(1.0, seconds / total_duration))
                                    prog = p_lo + int(frac * (p_hi - p_lo))
                                    prog = max(p_lo, min(p_hi, prog))
                                    print(f"[PROGRESS] {prog}", flush=True)
                        except Exception:
                            pass
                    elif "total_size=" in line:
                        try:
                            val = line.split("=", 1)[1].strip()
                            if val != "N/A":
                                size_bytes = int(val)
                                size_mb = round(size_bytes / (1024 * 1024), 2)
                                print(f"[CURRENT_SIZE] {size_mb}", flush=True)
                        except Exception:
                            pass
                    else:
                        if line.strip():
                            print(line.strip(), flush=True)

                process.wait()
            finally:
                engine_shared.clear_active_process(process)

            return process.returncode
        finally:
            try:
                if os.path.exists(filter_script_path):
                    os.remove(filter_script_path)
            except Exception:
                pass

    try:
        filtergraph = _build_graph(with_center=True)
        rc = _run_with_graph(filtergraph, hw_decode=True)

        # If NVENC hardware decode failed (e.g. 10-bit H.264 / VC-1), retry with software decode -> NVENC
        if rc != 0 and use_nvenc and not engine_shared.is_cancelled():
            print("WARNING: NVENC hardware decode failed - retrying with software decode -> NVENC...", flush=True)
            rc = _run_with_graph(filtergraph, hw_decode=False)

        if rc != 0 and center_labels and not engine_shared.is_cancelled():
            print(
                "WARNING: Center-only mute pass failed - retrying with full-track mute so the movie still gets cleaned.",
                flush=True,
            )
            filtergraph = _build_graph(with_center=False)
            rc = _run_with_graph(filtergraph, hw_decode=False)

        if engine_shared.is_cancelled():
            print("INFO: Muting cancelled by user.", flush=True)
            try:
                if os.path.exists(final_output):
                    os.remove(final_output)
            except Exception:
                pass
            return False

        if rc != 0:
            print(f"ERROR: ffmpeg failed with exit code {rc}", flush=True)
            return False

        if export_edl_report:
            _wc = {}
            for _, _, _p in mute_regions:
                _k = str(_p or "").strip().lower()
                if _k:
                    _wc[_k] = _wc.get(_k, 0) + 1
            edl_p, _ = engine_shared.export_edl_and_report(
                final_output, mute_regions, word_counts=_wc, edition=edition
            )
            if edl_p:
                print(f"INFO: Exported EDL & Clean Report: {edl_p}", flush=True)

        print("Success! Your final Plex-ready file is saved.", flush=True)
        return True
    finally:
        if censored_sub_meta and os.path.isdir(censored_sub_meta[1]):
            import shutil
            shutil.rmtree(censored_sub_meta[1], ignore_errors=True)


if __name__ == "__main__":
    apply_censor("test_movie.mp4", "temp_timestamps.json", "final_clean_movie.mp4")
