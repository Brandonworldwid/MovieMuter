"""Unit and optional CUDA integration tests for Surgical Phoneme Dip."""

from __future__ import annotations

import importlib.util
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import model_manager  # noqa: E402
import phoneme_aligner as pa  # noqa: E402


def _make_char_spans(word: str, start: float, char_dur: float = 0.08, score: float = 0.92):
    spans = []
    t = start
    for ch in word:
        spans.append({"char": ch, "start": round(t, 4), "end": round(t + char_dur, 4), "score": score})
        t += char_dur
    return spans


def test_normalize_for_mms():
    assert pa.normalize_for_mms("Fuck!") == "fuck"
    assert pa.normalize_for_mms("'don't'") == "don't"
    assert pa.normalize_for_mms("café") == "cafe"
    assert pa.normalize_for_mms("12345") == ""
    assert pa.normalize_for_mms("") == ""
    assert pa.normalize_dip_style("tight_word") == "tight_word"
    assert pa.normalize_dip_style("TIGHT_WORD") == "tight_word"
    assert pa.normalize_dip_style("unknown") == "phoneme_core"
    assert pa.normalize_dip_style(None) == "phoneme_core"


def test_phoneme_core_keeps_brief_onset_on_standalone_root():
    chars = _make_char_spans("fuck", start=10.0, char_dur=0.08)
    # f: 10.00..10.08 (25% <= 45%), uck: 10.08..10.32 (0.24s >= 0.06s)
    span = pa.select_phoneme_dip_span("fuck", chars, style="phoneme_core")
    assert span == (10.065, 10.345), f"unexpected span: {span}"


def test_phoneme_core_dips_root_only_in_compounds_and_suffixes():
    # "fucking": root 'fuck' is r_lo=0, keeps brief 'f' onset and drops '-ing'
    fucking = _make_char_spans("fucking", start=2.0, char_dur=0.08)
    span_f = pa.select_phoneme_dip_span("fucking", fucking, style="phoneme_core")
    assert span_f == (2.065, 2.345), f"unexpected fucking span: {span_f}"

    # "motherfucker": r_lo=6, dips entire 'fuck' root (2.48..2.80), leaves 'mother-' and '-er'
    mf = _make_char_spans("motherfucker", start=2.0, char_dur=0.08)
    span_mf = pa.select_phoneme_dip_span("motherfucker", mf, style="phoneme_core")
    assert span_mf == (2.46, 2.83), f"unexpected motherfucker span: {span_mf}"

    # "bullshit": r_lo=4, dips entire 'shit' root (5.32..5.64), leaves 'bull-'
    bs = _make_char_spans("bullshit", start=5.0, char_dur=0.08)
    span_bs = pa.select_phoneme_dip_span("bullshit", bs, style="phoneme_core")
    assert span_bs == (5.3, 5.67), f"unexpected bullshit span: {span_bs}"


def test_sacred_and_short_words_always_snap_full_word():
    for word in ("god", "jesus", "christ", "goddamn", "ass"):
        chars = _make_char_spans(word, start=1.0, char_dur=0.08)
        span = pa.select_phoneme_dip_span(word, chars, style="phoneme_core")
        expected_end = round(1.0 + len(word) * 0.08 + 0.035, 3)
        assert span == (0.975, expected_end), f"{word} leaked partial span: {span}"


def test_long_onset_and_min_width_guards():
    # Onset 'f' takes 0.20s out of 0.38s (52.6% > 45%) -> dip full root 'fuck'
    chars = [
        {"char": "f", "start": 3.00, "end": 3.20, "score": 0.9},
        {"char": "u", "start": 3.20, "end": 3.26, "score": 0.9},
        {"char": "c", "start": 3.26, "end": 3.32, "score": 0.9},
        {"char": "k", "start": 3.32, "end": 3.38, "score": 0.9},
    ]
    assert pa.select_phoneme_dip_span("fuck", chars, style="phoneme_core") == (2.98, 3.41)

    # Very tight word clamped by neighbors still maintains >= 0.060s width
    tiny = _make_char_spans("ass", start=4.0, char_dur=0.01)
    s, e = pa.select_phoneme_dip_span(
        "ass", tiny, style="tight_word", prev_word_end=3.995, next_word_start=4.035
    )
    assert round(e - s, 3) >= 0.060


def test_low_confidence_and_empty_spans_return_none():
    assert pa.select_phoneme_dip_span("fuck", []) is None
    assert pa.select_phoneme_dip_span("fuck", _make_char_spans("fuck", 1.0, score=0.10)) is None
    collapsed = _make_char_spans("fuck", 1.0, char_dur=0.002)
    assert pa.select_phoneme_dip_span("fuck", collapsed) is None


def test_tight_word_clamps_to_neighbor_boundaries():
    chars = _make_char_spans("damn", start=10.0, char_dur=0.08)
    # Without neighbors: (9.975, 10.355)
    assert pa.select_phoneme_dip_span("damn", chars, style="tight_word") == (9.975, 10.355)
    # Neighbor ends at 9.99 (clamp start to 10.00), next starts at 10.34 (clamp end to 10.33)
    clamped = pa.select_phoneme_dip_span(
        "damn", chars, style="tight_word", prev_word_end=9.99, next_word_start=10.34
    )
    assert clamped == (10.0, 10.33), f"unexpected clamped span: {clamped}"


def test_select_phrase_dip_span_and_all_word_confidence_rule():
    word_results = [
        {"word": "oh", "chars": _make_char_spans("oh", 0.5, 0.08)},
        {"word": "jesus", "chars": _make_char_spans("jesus", 0.7, 0.08)},
        {"word": "christ", "chars": _make_char_spans("christ", 1.12, 0.08)},
        {"word": "run", "chars": _make_char_spans("run", 1.65, 0.08)},
    ]
    span = pa.select_phrase_dip_span(word_results, [1, 2], style="phoneme_core")
    assert span == (0.675, 1.635), f"unexpected phrase span: {span}"

    # If second target word drops below confidence, whole phrase returns None for safe fallback
    word_results[2]["chars"] = _make_char_spans("christ", 1.12, 0.08, score=0.05)
    assert pa.select_phrase_dip_span(word_results, [1, 2], style="phoneme_core") is None
    assert pa.select_phrase_dip_span([], [0]) is None
    assert pa.select_phrase_dip_span(word_results, [99]) is None


def test_build_alignment_tasks_whisper_and_subtitle_fallback():
    words = [
        {"word": "No,", "start": 0.1, "end": 0.3},
        {"word": "don't", "start": 0.35, "end": 0.6},
        {"word": "fucking", "start": 0.62, "end": 1.10},
        {"word": "move", "start": 1.15, "end": 1.45},
    ]
    regions = [
        (0.47, 1.40, "fucking"),
        (10.0, 11.8, "jesus (sub)"),
        (15.0, 16.0, "fuck + shit"),
    ]
    tasks = pa.build_alignment_tasks(words, regions, total_duration=12.5, context_words=1, pad_sec=0.5)
    assert len(tasks) == 2

    t0 = tasks[0]
    assert t0["region_index"] == 0
    assert t0["transcript_words"] == ["don't", "fucking", "move"]
    assert t0["target_indices"] == [1]
    assert t0["use_wildcards"] is True

    t1 = tasks[1]
    assert t1["region_index"] == 1
    assert t1["transcript_words"] == ["jesus"]
    assert t1["target_indices"] == [0]
    assert t1["clip_start"] == 9.5 and t1["clip_end"] == 12.3


def test_merge_refined_regions_validates_and_tracks_savings():
    originals = [
        (10.0, 10.9, "fucking"),
        (20.0, 20.8, "shit"),
        (30.0, 30.8, "damn"),
        (40.0, 40.8, "hell"),
    ]
    refined = {
        0: (10.22, 10.48),  # valid: saves 640 ms
        1: (20.30, 20.32),  # invalid: too short (0.02s < 0.06s)
        2: (50.00, 50.30),  # invalid: does not overlap original window
        # 3 missing -> fallback
    }
    updated, stats = pa.merge_refined_regions(originals, refined)
    assert updated[0] == (10.22, 10.48, "fucking")
    assert updated[1] == originals[1]
    assert updated[2] == originals[2]
    assert updated[3] == originals[3]
    assert stats == {"total": 4, "aligned": 1, "fallback": 3, "avg_saved_ms": 640.0}


def test_model_catalog_contains_mms_fa_aligner():
    spec = model_manager.get_model_spec("mms_fa_aligner")
    assert spec is not None
    assert spec["kind"] == "aligner"
    assert spec["repo_id"] == pa.MMS_REPO_ID
    assert spec["marker"] == "model.safetensors"


def test_worker_remap_and_align_with_torch():
    if importlib.util.find_spec("torch") is None or importlib.util.find_spec("torchaudio") is None:
        print("SKIP: worker_remap_and_align_with_torch (torch/torchaudio not installed in venv)")
        return

    import torch
    import torchaudio
    from torchaudio.pipelines._wav2vec2 import utils as w2v_utils
    import phoneme_aligner_worker as worker

    bundle = torchaudio.pipelines.MMS_FA
    base = w2v_utils._get_model(bundle._model_type, bundle._params)
    # Build synthetic HF state dict with exact inverse keys + 31-row lm_head
    hf_sd = {}
    for k, v in base.state_dict().items():
        if k == "aux.weight":
            full = torch.zeros((31, v.shape[1]), dtype=v.dtype)
            full[list(worker._MMS_AUX_INDICES)] = v
            hf_sd["lm_head.weight"] = full
        elif k == "aux.bias":
            full = torch.zeros((31,), dtype=v.dtype)
            full[list(worker._MMS_AUX_INDICES)] = v
            hf_sd["lm_head.bias"] = full
        elif k.startswith("feature_extractor."):
            hf_sd["wav2vec2." + k] = v.clone()
        elif k.startswith("encoder.feature_projection."):
            hf_sd["wav2vec2." + k.replace("encoder.", "", 1)] = v.clone()
        elif k.startswith("encoder.transformer."):
            hf_sd["wav2vec2.encoder." + k.replace("encoder.transformer.", "", 1)] = v.clone()
        else:
            hf_sd[k] = v.clone()

    remapped = worker.remap_hf_mms_state_dict(hf_sd)
    assert len(remapped) == 423
    base.load_state_dict(remapped, strict=True)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = w2v_utils._extend_model(
        base, normalize_waveform=True, apply_log_softmax=True, append_star=True
    ).to(dev).train(False)
    wav = torch.randn(24000, dtype=torch.float32)
    out = worker.align_clip_waveform(
        model, wav, ["this", "fucking", "movie"], bundle.get_dict(), dev, clip_start_sec=5.0
    )
    assert len(out) == 3
    assert out[1]["word"] == "fucking"
    assert len(out[1]["chars"]) == 7
    assert 5.0 <= out[0]["chars"][0]["start"] <= out[2]["chars"][-1]["end"] <= 6.51


def main() -> int:
    tests = [
        test_normalize_for_mms,
        test_phoneme_core_keeps_brief_onset_on_standalone_root,
        test_phoneme_core_dips_root_only_in_compounds_and_suffixes,
        test_sacred_and_short_words_always_snap_full_word,
        test_long_onset_and_min_width_guards,
        test_low_confidence_and_empty_spans_return_none,
        test_tight_word_clamps_to_neighbor_boundaries,
        test_select_phrase_dip_span_and_all_word_confidence_rule,
        test_build_alignment_tasks_whisper_and_subtitle_fallback,
        test_merge_refined_regions_validates_and_tracks_savings,
        test_model_catalog_contains_mms_fa_aligner,
        test_worker_remap_and_align_with_torch,
    ]
    for fn in tests:
        fn()
        print(f"PASS: {fn.__name__}")
    print(f"\nSUMMARY: {len(tests)} passed, 0 failed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
