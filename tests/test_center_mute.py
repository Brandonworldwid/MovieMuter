"""Full verification suite for center-only muting (step3_mute.build_filtergraph + apply_censor)."""
import os, sys, re, json, subprocess, shutil, io, contextlib, tempfile

T = os.environ.get("MM_CENTER_FIXTURE_DIR") or os.path.join(tempfile.gettempdir(), "moviemuter_center_fixtures")
os.makedirs(T, exist_ok=True)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CREATE = 0x08000000 if sys.platform == "win32" else 0

import step3_mute
import engine_shared

results = []
def check(name, cond, detail=""):
    results.append("%s: %s %s" % ("PASS" if cond else "FAIL", name, detail))
    print(("%s: %s %s" % ("PASS" if cond else "FAIL", name, detail)).encode("ascii", "replace").decode(), flush=True)

# ---- temp settings so the user's real settings are never touched ----
TMP_SETTINGS = os.path.join(T, "cm_settings.json")
def write_cfg(**over):
    cfg = {
        "filter_words": ["fuck"],
        "start_padding": 0.1, "end_padding": 0.15, "fade_duration": 0.05,
        "fuzzy_matching": True, "fuzzy_threshold": 0.82,
        "use_nvenc": False, "use_bleep": False, "mute_mode": "silence",
        "center_only_mute": True,
    }
    cfg.update(over)
    with open(TMP_SETTINGS, "w") as f:
        json.dump(cfg, f)

engine_shared.get_settings_path = lambda: TMP_SETTINGS
step3_mute.engine_shared.get_settings_path = lambda: TMP_SETTINGS

def mean_db(path, ch, t0, dur, trk=0):
    # NOTE: do NOT use '-ss' output seek here — it re-bases timestamps before
    # the filters, so enable='between(t,...)' windows would be missed. atrim
    # inside the chain sees the original timeline.
    af = f"pan=mono|c0=c{ch},atrim=start={t0}:end={t0 + dur},asetpts=PTS-STARTPTS,volumedetect"
    cmd = ["ffmpeg", "-hide_banner", "-v", "info", "-i", path, "-map", f"0:a:{trk}",
           "-af", af, "-f", "null", "-"]
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                       text=True, creationflags=CREATE)
    m = re.search(r"mean_volume: (-?[\d\.]+|-inf) dB", r.stderr)
    if not m:
        return None
    v = m.group(1)
    return -120.0 if v == "-inf" else float(v)

def run_censor(src, out, mutes, expect_ok=True):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        ok = step3_mute.apply_censor(src, "cm_unused.json", out, total_duration=40,
                                     custom_mutes=mutes)
    text = buf.getvalue()
    if expect_ok:
        check("censor_ok_%s" % os.path.basename(out), ok is True)
        if ok is not True:
            for ln in text.splitlines()[-15:]:
                print(ln.encode("ascii", "replace").decode())
    return ok, text

SRC51 = os.path.join(T, "cm_51.mkv")
SRC51S = os.path.join(T, "cm_51side.mkv")
SRCST = os.path.join(T, "cm_stereo.mkv")
SRC2 = os.path.join(T, "cm_2trk.mkv")
MUTES = [(5.0, 6.0, "test"), (15.0, 16.0, "test"), (25.0, 26.5, "test")]

# Build fixtures on first run (or after a temp cleanup)
if not all(os.path.exists(p) for p in (SRC51, SRC51S, SRCST, SRC2)):
    _builder = os.path.join(os.path.dirname(os.path.abspath(__file__)), "make_center_fixtures.py")
    print("Fixtures missing - running make_center_fixtures.py ...", flush=True)
    _r = subprocess.run([sys.executable, _builder])
    if _r.returncode != 0:
        print("FAIL: fixture build failed")
        sys.exit(1)

# ---------- 0. graph string sanity (no ffmpeg) ----------
g = step3_mute.build_filtergraph(0, ["volume=0:enable='between(t,1,2)'"], "silence",
                                 ["between(t,1,2)"], center_labels=None, layout_str="")
check("graph_full_plain", g == "[0:a:0]volume=0:enable='between(t,1,2)'[out_a]", g)
g = step3_mute.build_filtergraph(1, ["volume=0:enable='between(t,1,2)'"], "silence",
                                 ["between(t,1,2)"],
                                 center_labels=["FL", "FR", "FC", "LFE", "BL", "BR"],
                                 layout_str="5.1")
check("graph_center_has_split_join",
      "channelsplit=channel_layout='5.1'" in g and "join=inputs=6" in g
      and "map='0.0-FL|1.0-FR|2.0-FC|3.0-LFE|4.0-BL|5.0-BR'" in g and "[out_a]" in g, g)
check("graph_center_mutes_fc_only", "[FC]volume=0:enable='between(t,1,2)'[FCM];" in g, g)
gb = step3_mute.build_filtergraph(0, ["volume=0:enable='between(t,1,2)'"], "bleep",
                                  ["between(t,1,2)"],
                                  center_labels=["FL", "FR", "FC", "LFE", "SL", "SR"],
                                  layout_str="5.1(side)")
check("graph_center_bleep_mono_beep", "pan=mono|c0=c0" in gb and "join=inputs=6" in gb
      and "channel_layout='5.1(side)'" in gb, gb)
check("center_labels_map",
      step3_mute.build_center_labels("5.1") == ["FL", "FR", "FC", "LFE", "BL", "BR"]
      and step3_mute.build_center_labels("stereo") is None
      and step3_mute.build_center_labels("") is None
      and step3_mute.build_center_labels("7.1") is not None)

# ---------- 1. 5.1 center ON: FC silent in window, others untouched ----------
write_cfg(center_only_mute=True)
out = os.path.join(T, "cm_out_51c.mkv")
ok, txt = run_censor(SRC51, out, MUTES)
check("51c_log_center_msg", "Center-only mute active" in txt)
in_fc = mean_db(SRC51, 2, 5.2, 0.6)
out_fc = mean_db(out, 2, 5.2, 0.6)
check("51c_fc_muted", out_fc is not None and out_fc <= -55, "in=%.1f out=%.1f" % (in_fc, out_fc))
for ch, nm in [(0, "FL"), (1, "FR"), (3, "LFE"), (4, "BL"), (5, "BR")]:
    a, b = mean_db(SRC51, ch, 5.2, 0.6), mean_db(out, ch, 5.2, 0.6)
    check("51c_%s_alive_in_window" % nm, a is not None and b is not None and abs(a - b) <= 1.5,
          "in=%.1f out=%.1f" % (a, b))
a, b = mean_db(SRC51, 2, 10.0, 1.0), mean_db(out, 2, 10.0, 1.0)
check("51c_fc_alive_outside", a is not None and b is not None and abs(a - b) <= 1.5,
      "in=%.1f out=%.1f" % (a, b))
a, b = mean_db(SRC51, 2, 25.2, 1.1), mean_db(out, 2, 25.2, 1.1)
check("51c_fc_muted_region3", b is not None and b <= -55, "out=%.1f" % b)

# ---------- 2. 5.1 center OFF: all channels muted ----------
write_cfg(center_only_mute=False)
out = os.path.join(T, "cm_out_51full.mkv")
ok, txt = run_censor(SRC51, out, MUTES)
check("51full_no_center_msg", "Center-only mute active" not in txt)
for ch, nm in [(0, "FL"), (2, "FC"), (5, "BR")]:
    b = mean_db(out, ch, 5.2, 0.6)
    check("51full_%s_muted" % nm, b is not None and b <= -55, "out=%.1f" % b)

# ---------- 3. 5.1(side) center ON ----------
write_cfg(center_only_mute=True)
out = os.path.join(T, "cm_out_51side.mkv")
ok, txt = run_censor(SRC51S, out, MUTES)
# MKV may round-trip the side layout label; either the explicit or the
# count-inferred layout message is fine as long as center mute engaged.
check("51side_center_msg", "Center-only mute active" in txt)
b = mean_db(out, 2, 5.2, 0.6)
check("51side_fc_muted", b is not None and b <= -55, "out=%.1f" % b)
for ch, nm in [(0, "FL"), (4, "SL"), (5, "SR")]:
    a, b2 = mean_db(SRC51S, ch, 5.2, 0.6), mean_db(out, ch, 5.2, 0.6)
    check("51side_%s_alive" % nm, a is not None and b2 is not None and abs(a - b2) <= 1.5,
          "in=%.1f out=%.1f" % (a, b2))

# ---------- 4. stereo: center ON is a no-op -> full mute ----------
out = os.path.join(T, "cm_out_st.mkv")
ok, txt = run_censor(SRCST, out, MUTES)
check("stereo_no_center_msg", "Center-only mute active" not in txt)
for ch, nm in [(0, "FL"), (1, "FR")]:
    b = mean_db(out, ch, 5.2, 0.6)
    check("stereo_%s_muted" % nm, b is not None and b <= -55, "out=%.1f" % b)
b = mean_db(out, 0, 10.0, 1.0)
a = mean_db(SRCST, 0, 10.0, 1.0)
check("stereo_alive_outside", b is not None and abs(a - b) <= 1.5, "in=%.1f out=%.1f" % (a, b))

# ---------- 5. two-track: track0 center-muted, track1 untouched copy, lang kept ----------
out = os.path.join(T, "cm_out_2trk.mkv")
ok, txt = run_censor(SRC2, out, MUTES)
b = mean_db(out, 2, 5.2, 0.6, trk=0)
check("2trk_t0_fc_muted", b is not None and b <= -55, "out=%.1f" % b)
a, b = mean_db(SRC2, 0, 5.2, 0.6, trk=1), mean_db(out, 0, 5.2, 0.6, trk=1)
check("2trk_t1_fl_unchanged", a is not None and b is not None and abs(a - b) <= 0.5,
      "in=%.1f out=%.1f" % (a, b))
def md5_of(path, trk):
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-map", f"0:a:{trk}",
                        "-c", "copy", "-f", "md5", "-"],
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                       creationflags=CREATE)
    return r.stdout.strip()
check("2trk_t1_bitstream_identical", md5_of(SRC2, 1) == md5_of(out, 1) and md5_of(out, 1) != "",
      md5_of(out, 1))
rp = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream_tags=language",
                     "-select_streams", "a", "-of", "json", out],
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                    creationflags=CREATE)
langs = [s.get("tags", {}).get("language", "") for s in json.loads(rp.stdout).get("streams", [])]
check("2trk_langs_preserved", langs == ["eng", "spa"], str(langs))

# ---------- 6. bleep on center ----------
write_cfg(use_bleep=True, mute_mode="bleep", center_only_mute=True)
out = os.path.join(T, "cm_out_bleep.mkv")
ok, txt = run_censor(SRC51, out, MUTES)
b = mean_db(out, 2, 5.3, 0.4)
check("bleep_fc_beep_present", b is not None and b >= -25, "out=%.1f" % b)
a, b = mean_db(SRC51, 0, 5.2, 0.6), mean_db(out, 0, 5.2, 0.6)
check("bleep_fl_unchanged", a is not None and b is not None and abs(a - b) <= 1.5,
      "in=%.1f out=%.1f" % (a, b))
a, b = mean_db(SRC51, 2, 10.0, 1.0), mean_db(out, 2, 10.0, 1.0)
check("bleep_fc_outside_original", a is not None and b is not None and abs(a - b) <= 1.5,
      "in=%.1f out=%.1f" % (a, b))

# ---------- 7. ducking on center ----------
write_cfg(use_bleep=False, mute_mode="ducking", center_only_mute=True)
out = os.path.join(T, "cm_out_duck.mkv")
ok, txt = run_censor(SRC51, out, MUTES)
a, b = mean_db(SRC51, 2, 5.2, 0.6), mean_db(out, 2, 5.2, 0.6)
# ducking = volume 0.12 -> about -18.4 dB vs input
check("duck_fc_dropped_18db", a is not None and b is not None and abs((a - b) - 18.4) <= 2.5,
      "in=%.1f out=%.1f delta=%.1f" % (a, b, (a - b) if a and b else -99))
a, b = mean_db(SRC51, 1, 5.2, 0.6), mean_db(out, 1, 5.2, 0.6)
check("duck_fr_unchanged", a is not None and b is not None and abs(a - b) <= 1.5,
      "in=%.1f out=%.1f" % (a, b))

# ---------- 8. muffle on center ----------
write_cfg(mute_mode="muffle", center_only_mute=True)
out = os.path.join(T, "cm_out_muffle.mkv")
ok, txt = run_censor(SRC51, out, MUTES)
a, b = mean_db(SRC51, 2, 5.2, 0.6), mean_db(out, 2, 5.2, 0.6)
check("muffle_fc_changed", a is not None and b is not None and abs(a - b) > 1.0,
      "in=%.1f out=%.1f" % (a, b))
a, b = mean_db(SRC51, 4, 5.2, 0.6), mean_db(out, 4, 5.2, 0.6)
check("muffle_bl_unchanged", a is not None and b is not None and abs(a - b) <= 1.5,
      "in=%.1f out=%.1f" % (a, b))

# ---------- 9. fallback: first (center) pass fails -> full-mute retry succeeds ----------
write_cfg(mute_mode="silence", center_only_mute=True)
real_build = step3_mute.build_filtergraph
_build_calls = {"n": 0}
def _broken_first(*a, **k):
    _build_calls["n"] += 1
    if _build_calls["n"] == 1 and k.get("center_labels"):
        return "[0:a:0]definitely_not_a_filter[out_a]"  # force ffmpeg failure
    return real_build(*a, **k)
step3_mute.build_filtergraph = _broken_first
try:
    out = os.path.join(T, "cm_out_fallback.mkv")
    ok, txt = run_censor(SRC51, out, MUTES)
    check("fallback_retry_msg", "retrying with full-track mute" in txt)
    check("fallback_build_twice", _build_calls["n"] == 2, "calls=%d" % _build_calls["n"])
    b = mean_db(out, 2, 5.2, 0.6)
    check("fallback_fc_muted", b is not None and b <= -55, "out=%.1f" % b)
    a, b2 = mean_db(SRC51, 0, 5.2, 0.6), mean_db(out, 0, 5.2, 0.6)
    check("fallback_fl_muted_too", b2 is not None and b2 <= -55, "out=%.1f" % b2)
finally:
    step3_mute.build_filtergraph = real_build

# ---------- 10. chunking: 55 regions with center mute ----------
regions = [(round(0.5 + i * 0.7, 3), round(0.9 + i * 0.7, 3), "w") for i in range(55)]
out = os.path.join(T, "cm_out_chunk.mkv")
ok, txt = run_censor(SRC51, out, regions)
b = mean_db(out, 2, 0.55, 0.3)
check("chunk_r0_muted", b is not None and b <= -55, "out=%.1f" % b)
b = mean_db(out, 2, 19.45, 0.3)
check("chunk_r27_muted", b is not None and b <= -55, "out=%.1f" % b)
b = mean_db(out, 2, 38.35, 0.3)
check("chunk_r54_muted", b is not None and b <= -55, "out=%.1f" % b)
a, b = mean_db(SRC51, 0, 0.95, 0.2), mean_db(out, 0, 0.95, 0.2)
check("chunk_fl_gap_alive", a is not None and b is not None and abs(a - b) <= 1.5,
      "in=%.1f out=%.1f" % (a, b))

# ---------- 11. no-regions path untouched (copy) ----------
out = os.path.join(T, "cm_out_empty.mkv")
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    ok = step3_mute.apply_censor(SRC51, "cm_unused.json", out, total_duration=40, custom_mutes=[])
check("empty_mutes_copies", ok is True)

fails = [r for r in results if r.startswith("FAIL")]
print("\n%d/%d PASSED" % (len(results) - len(fails), len(results)))
sys.exit(1 if fails else 0)
