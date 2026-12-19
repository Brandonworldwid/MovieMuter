"""Feature tests: multi version-audio tracks, keep flags, audio backup."""
import atexit, json, os, shutil, subprocess, sys, tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import engine_shared
from step3_mute import apply_censor, build_filtergraph, build_silence_chains, hunt_target_words

TMP = tempfile.mkdtemp(prefix="mm_vertrack_")
atexit.register(lambda: shutil.rmtree(TMP, ignore_errors=True))
PASS = 0
FAIL = 0


def check(name, cond):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"PASS: {name}")
    else:
        FAIL += 1
        print(f"FAIL: {name}")


def run(cmd):
    return subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          text=True, creationflags=0x08000000)


def probe(path):
    r = run(["ffprobe", "-v", "error", "-show_entries",
             "stream=index,codec_type,codec_name:stream_tags=language,title:stream_disposition=default",
             "-of", "json", path])
    try:
        return json.loads(r.stdout).get("streams", [])
    except Exception:
        return []


# ---- isolated settings so the user's real config is untouched ----
test_settings = os.path.join(TMP, "settings.json")
with open(test_settings, "w") as f:
    json.dump({
        "start_padding": 0.1, "end_padding": 0.1, "fade_duration": 0.1,
        "fuzzy_matching": False, "fuzzy_threshold": 0.82,
        "use_nvenc": False, "use_bleep": False, "mute_mode": "silence",
        "keep_other_audio_tracks": True, "keep_original_selected_track": False,
        "keep_subtitles": True, "center_only_mute": True,
        "filter_words": ["fuck", "shit"],
    }, f)
engine_shared.get_settings_path = lambda: test_settings


def set_cfg(**kw):
    with open(test_settings, "r") as f:
        cfg = json.load(f)
    cfg.update(kw)
    with open(test_settings, "w") as f:
        json.dump(cfg, f)


# ---- fixture: 3s video, 2 audio tracks (aac eng "English", mp3 spa), 1 srt ----
src = os.path.join(TMP, "src.mkv")
sub = os.path.join(TMP, "sub.srt")
with open(sub, "w") as f:
    f.write("1\n00:00:00,500 --> 00:00:01,500\nhello world\n\n")
r = run(["ffmpeg", "-y", "-f", "lavfi", "-i", "color=c=blue:s=320x240:d=3",
         "-f", "lavfi", "-i", "sine=f=440:duration=3",
         "-f", "lavfi", "-i", "sine=f=880:duration=3",
         "-i", sub,
         "-map", "0:v", "-map", "1:a", "-map", "2:a", "-map", "3:s",
         "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
         "-c:a:0", "aac", "-b:a:0", "96k",
         "-metadata:s:a:0", "language=eng", "-metadata:s:a:0", "title=English",
         "-c:a:1", "libmp3lame", "-b:a:1", "128k",
         "-metadata:s:a:1", "language=spa", "-metadata:s:a:1", "title=Espanol",
         "-c:s", "srt", src])
check("fixture built", r.returncode == 0 and os.path.exists(src))
src_streams = probe(src)
check("fixture has 2 audio + 1 sub", sum(s["codec_type"] == "audio" for s in src_streams) == 2
      and sum(s["codec_type"] == "subtitle" for s in src_streams) == 1)

# ---- timeline JSON for version-track hunts ----
words_json = os.path.join(TMP, "words.json")
with open(words_json, "w") as f:
    json.dump({"words": [{"word": "fuck", "start": 1.0, "end": 1.4},
                         {"word": "shit", "start": 2.0, "end": 2.4}],
               "whisper_model": "test", "extraction": "full"}, f)


def audio_streams(path):
    return [s for s in probe(path) if s["codec_type"] == "audio"]


def tag(stream, key):
    return (stream.get("tags") or {}).get(key, "")


# ---- test 1: single-track mode keeps other track + subs ----
out1 = os.path.join(TMP, "out1.mkv")
set_cfg(keep_other_audio_tracks=True, keep_subtitles=True, keep_original_selected_track=False)
ok = apply_censor(src, words_json, out1, 3.0, False, None, [(1.0, 1.4, "fuck")], audio_track_index=0)
st1 = probe(out1)
a1 = audio_streams(out1)
check("single mode returns True", ok is True)
check("single mode: 2 audio out", len(a1) == 2)
check("single mode: track0 aac (re-enc)", a1 and a1[0].get("codec_name") == "aac")
check("single mode: track1 mp3 copy", len(a1) == 2 and a1[1].get("codec_name") == "mp3")
check("single mode: title preserved", a1 and tag(a1[0], "title") == "English")
check("single mode: subs kept", any(s["codec_type"] == "subtitle" for s in st1))

# ---- test 2: keep_other_audio_tracks False -> only 1 track ----
out2 = os.path.join(TMP, "out2.mkv")
set_cfg(keep_other_audio_tracks=False)
ok = apply_censor(src, words_json, out2, 3.0, False, None, [(1.0, 1.4, "fuck")], audio_track_index=0)
check("keep_other off: 1 audio out", ok is True and len(audio_streams(out2)) == 1)

# ---- test 3: keep_subtitles False -> no subs ----
out3 = os.path.join(TMP, "out3.mkv")
set_cfg(keep_other_audio_tracks=True, keep_subtitles=False)
ok = apply_censor(src, words_json, out3, 3.0, False, None, [(1.0, 1.4, "fuck")], audio_track_index=0)
check("keep_subs off: no subtitle out",
      ok is True and not any(s["codec_type"] == "subtitle" for s in probe(out3)))
set_cfg(keep_subtitles=True)

# ---- test 4: version mode -> titled tracks at selected position + other track copied ----
out4 = os.path.join(TMP, "out4.mkv")
vt = [{"name": "Clean", "words": ["fuck"]},
      {"name": "DreamClean", "words": ["fuck", "shit"]}]
ok = apply_censor(src, words_json, out4, 3.0, False, None, None, audio_track_index=0, version_tracks=vt)
a4 = audio_streams(out4)
check("version mode returns True", ok is True)
check("version mode: 3 audio out (2 versions + other copy)", len(a4) == 3)
check("version mode: titles Clean + DreamClean",
      len(a4) == 3 and tag(a4[0], "title") == "Clean" and tag(a4[1], "title") == "DreamClean")
check("version mode: versions both aac", len(a4) == 3 and a4[0].get("codec_name") == "aac" and a4[1].get("codec_name") == "aac")
check("version mode: track2 is mp3 copy of other", len(a4) == 3 and a4[2].get("codec_name") == "mp3")
check("version mode: lang eng on versions", len(a4) == 3
      and tag(a4[0], "language") == "eng" and tag(a4[1], "language") == "eng")
check("version mode: subs kept", any(s["codec_type"] == "subtitle" for s in probe(out4)))

# ---- test 5: version mode + keep_original_selected_track -> 4 tracks ----
out5 = os.path.join(TMP, "out5.mkv")
set_cfg(keep_original_selected_track=True)
ok = apply_censor(src, words_json, out5, 3.0, False, None, None, audio_track_index=0, version_tracks=vt)
a5 = audio_streams(out5)
check("version + orig copy: 4 audio out", ok is True and len(a5) == 4)
check("version + orig copy: track2 aac copy of original selected",
      len(a5) == 4 and a5[2].get("codec_name") == "aac")
check("version + orig copy: track3 mp3 other",
      len(a5) == 4 and a5[3].get("codec_name") == "mp3")
set_cfg(keep_original_selected_track=False)

# ---- test 6: version mode + keep_other off -> still 2 version tracks, no extras ----
out6 = os.path.join(TMP, "out6.mkv")
set_cfg(keep_other_audio_tracks=False)
ok = apply_censor(src, words_json, out6, 3.0, False, None, None, audio_track_index=0, version_tracks=vt)
check("version mode keep_other off: exactly 2 audio",
      ok is True and len(audio_streams(out6)) == 2)
set_cfg(keep_other_audio_tracks=True)

# ---- test 7: audio backup + skip-if-exists ----
bdir = os.path.join(TMP, "backups")
b1 = engine_shared.backup_audio_track(src, 0, bdir, "testmovie")
check("backup creates file", b1 is not None and os.path.exists(b1) and os.path.getsize(b1) > 1024)
check("backup name pattern", b1 is not None and os.path.basename(b1) == "testmovie_track0.m4a")
mtime1 = os.path.getmtime(b1)
b2 = engine_shared.backup_audio_track(src, 0, bdir, "testmovie")
check("backup skip-if-exists returns same path", b2 == b1)
check("backup skip-if-exists keeps file", os.path.getmtime(b1) == mtime1)
b3 = engine_shared.backup_audio_track(src, 1, bdir, "testmovie")
check("backup track1 mp3 ext", b3 is not None and os.path.basename(b3) == "testmovie_track1.mp3")

# ---- test 8: multi-chain graph has unique labels ----
chains, windows = build_silence_chains([(1.0, 1.4, "fuck")], 0.1, "silence")
g = ";".join([
    "[0:a:0]asplit=2[s0][s1];" + build_filtergraph(0, chains, "silence", windows, source_label="[s0]", out_label="out_a0", tag="0"),
    build_filtergraph(0, chains, "silence", windows, source_label="[s1]", out_label="out_a1", tag="1"),
])
check("multi-chain: asplit present", "asplit=2[s0][s1]" in g)
check("multi-chain: both outputs labeled", "[out_a0]" in g and "[out_a1]" in g)
check("multi-chain: tags prevent collisions", "volume=0" in g and "between(t," in g and "[FC1]" not in g)

# ---- test 9: hunt_target_words exact + word list isolation ----
regions = hunt_target_words(
    [{"word": "fuck", "start": 1.0, "end": 1.4}, {"word": "shit", "start": 2.0, "end": 2.4}],
    ["fuck"], 0.1, 0.1, fuzzy_matching=False, fuzzy_threshold=0.82, wide_mode=False)
check("hunt exact: 1 region", len(regions) == 1)
check("hunt exact: padded times", regions and abs(regions[0][0] - 0.9) < 0.001 and abs(regions[0][1] - 1.5) < 0.001)
regions2 = hunt_target_words(
    [{"word": "fuck", "start": 1.0, "end": 1.4}, {"word": "shit", "start": 2.0, "end": 2.4}],
    ["shit"], 0.1, 0.1, fuzzy_matching=False, fuzzy_threshold=0.82, wide_mode=False)
check("hunt isolation: other list finds only shit", len(regions2) == 1 and regions2[0][2] == "shit")

# ---- test 10: empty version track chain passes audio through untouched (anull) ----
chains_e, windows_e = build_silence_chains([], 0.1, "silence")
ge = build_filtergraph(0, chains_e, "silence", windows_e, source_label="[s0]", out_label="out_a0", tag="0")
check("empty chain uses anull passthrough", "[s0]anull[out_a0]" in ge)

print(f"\nRESULT: {PASS} passed, {FAIL} failed")
sys.exit(1 if FAIL else 0)
