import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from engine_shared import expand_target_phrases
from step3_mute import phrase_fuzzy_match, hunt_target_words

PASS = 0
FAIL = 0


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print("PASS: " + name)
    else:
        FAIL += 1
        print("FAIL: " + name + (" " + str(detail) if detail else ""))


def expanded_set(words):
    return {" ".join(t) for t in expand_target_phrases(words)}


# --- Layer 1: first-letter gate ---
check("morn_vs_porn_blocked", not phrase_fuzzy_match(["morning"], ["porn"]))
check("putting_vs_nutting_blocked", not phrase_fuzzy_match(["putting"], ["nutting"]))
check("aussies_vs_pussies_blocked", not phrase_fuzzy_match(["aussies"], ["pussy"]))
check("lock_vs_cock_blocked", not phrase_fuzzy_match(["lock"], ["cock"]))

# --- Layer 2: extended innocents ---
check("clock_vs_cock_blocked", not phrase_fuzzy_match(["clock"], ["cock"]))
check("cut_vs_cunt_blocked", not phrase_fuzzy_match(["cut"], ["cunt"]))
check("gold_vs_god_blocked", not phrase_fuzzy_match(["gold"], ["god"]))
check("got_vs_god_blocked", not phrase_fuzzy_match(["got"], ["god"]))
check("chris_vs_christ_blocked", not phrase_fuzzy_match(["chris"], ["christ"]))
check("hello_vs_hell_blocked", not phrase_fuzzy_match(["hello"], ["hell"]))
check("shell_vs_hell_blocked", not phrase_fuzzy_match(["shell"], ["hell"]))
check("cocky_vs_cock_blocked", not phrase_fuzzy_match(["cocky"], ["cock"]))
check("jesus_chris_phrase_blocked",
      not phrase_fuzzy_match(["jesus", "chris"], ["jesus", "christ"]))

# --- Layer 3: expansion hygiene ---
ex_god = expanded_set(["god"])
check("god_no_goding", "goding" not in ex_god)
check("god_has_gods", "gods" in ex_god)

ex_porn = expanded_set(["porn"])
check("porn_no_porning", "porning" not in ex_porn)

ex_comes = expanded_set(["comes"])
check("comes_no_comesing", "comesing" not in ex_comes)

ex_shit = expanded_set(["shit"])
check("shit_has_shits", "shits" in ex_shit)
check("shit_has_shitting", "shitting" in ex_shit)

ex_cum = expanded_set(["cum"])
check("cum_has_cumming", "cumming" in ex_cum)
check("cum_has_cums", "cums" in ex_cum)

ex_cock = expanded_set(["cock"])
check("cock_has_cocksucker", "cocksucker" in ex_cock)
check("cock_has_cocking", "cocking" in ex_cock)

ex_prick = expanded_set(["prick"])
check("prick5_has_pricking", "pricking" in ex_prick)

# --- Still catches real variants (no over-blocking) ---
check("fck_still_matches_fuck", phrase_fuzzy_match(["fck"], ["fuck"]))
check("fuk_still_matches_fuck", phrase_fuzzy_match(["fuk"], ["fuck"]))
check("sheit_still_matches_shit", phrase_fuzzy_match(["sheit"], ["shit"]))
check("damnd_still_matches_damn", phrase_fuzzy_match(["damnd"], ["damn"]))
check("cocks_still_matches_cock", phrase_fuzzy_match(["cocks"], ["cock"]))
ex_fuck = expanded_set(["fuck"])
check("exact_fuckin_in_expansion", "fuckin" in ex_fuck)
check("exact_pussies_in_expansion", "pussies" in expanded_set(["pussy"]))
check("exact_cumming_in_expansion", "cumming" in expanded_set(["cum"]))

# --- hunt_target_words end-to-end (exact catches run through expansion) ---
words = [{"word": "we", "start": 0.0, "end": 0.2},
         {"word": "went", "start": 0.2, "end": 0.4},
         {"word": "clock", "start": 0.4, "end": 0.6},
         {"word": "tower", "start": 0.6, "end": 0.8}]
r = hunt_target_words(words, ["cock"], 0.05, 0.05)
check("hunt_clock_no_hit", len(r) == 0, detail=r)

words2 = [{"word": "fck", "start": 0.0, "end": 0.2},
          {"word": "man", "start": 0.2, "end": 0.4}]
r2 = hunt_target_words(words2, ["fuck"], 0.05, 0.05)
check("hunt_fck_hits", len(r2) == 1, detail=r2)

words3 = [{"word": "gold", "start": 0.0, "end": 0.2},
          {"word": "rushed", "start": 0.2, "end": 0.4}]
r3 = hunt_target_words(words3, ["god"], 0.05, 0.05)
check("hunt_gold_no_hit", len(r3) == 0, detail=r3)

words4 = [{"word": "morning", "start": 0.0, "end": 0.2}]
r4 = hunt_target_words(words4, ["porn"], 0.05, 0.05)
check("hunt_morning_no_hit", len(r4) == 0, detail=r4)

words5 = [{"word": "clock", "start": 0.0, "end": 0.2},
          {"word": "tower", "start": 0.2, "end": 0.4}]
r5 = hunt_target_words(words5, ["cock"], 0.05, 0.05, wide_mode=True)
check("hunt_wide_clock_no_hit", len(r5) == 0, detail=r5)

print("RESULT: PASS=%d FAIL=%d" % (PASS, FAIL))
sys.exit(1 if FAIL else 0)
