"""Tests for multi-engine Cinema DnR & RoFormer separation support."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import wave

_ISO_APPDATA = tempfile.mkdtemp(prefix="mm_sep_test_")
_ISO_CACHE = tempfile.mkdtemp(prefix="mm_sep_cache_")
os.environ["LOCALAPPDATA"] = _ISO_APPDATA

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import backend.schemas as schemas  # noqa: E402
import engine_shared  # noqa: E402
import model_manager  # noqa: E402
import vocal_separator  # noqa: E402

PASS = 0
FAIL = 0


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"PASS: {name}")
    else:
        FAIL += 1
        print(f"FAIL: {name}" + (f" ({detail})" if detail else ""))


def _write_settings(cfg):
    p = engine_shared.get_settings_path()
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(cfg, f)


def _touch_bytes(path, payload):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(payload)


def _run_pytorch_forward_checks(py_exe):
    code = r"""
import sys, numpy as np, torch
sys.path.insert(0, sys.argv[1])
from sep_models.dbs_tiger_dnr import DBSTIGER, DBSTigerDnRSeparator
from sep_models.bandit_dnr import BanditDnR, BanditDnRSeparator
from sep_models.roformer import BSRoformer, MelBandRoformer, RoFormerSeparator

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
rng = np.random.default_rng(7)
x_chunk = rng.standard_normal((2, 16384)).astype(np.float32) * 0.1
z_chunk = np.zeros((2, 16384), dtype=np.float32)

tiger = DBSTIGER(
    out_channels=12, in_channels=24, num_blocks=1, upsampling_depth=2, win=512, stride=128,
    region_configs=[
        dict(start=0, end=128, max_chunks=8, target_ratio=16.0, use_energy=True),
        dict(start=128, end=257, max_chunks=8, target_ratio=16.125, use_energy=False),
    ],
)
out_t = DBSTigerDnRSeparator(tiger, dev).separate_batch([x_chunk, z_chunk])
assert len(out_t) == 2 and out_t[0][0].shape == (2, 16384) and np.isfinite(out_t[0][0]).all() and np.all(out_t[1][0] == 0)

bandit = BanditDnR(n_bands=8, n_sqm_modules=1, emb_dim=16, rnn_dim=16, mlp_dim=32, n_fft=512, win_length=512, hop_length=128)
out_b = BanditDnRSeparator(bandit, dev).separate_batch([x_chunk, z_chunk])
assert len(out_b) == 2 and out_b[0][0].shape == (2, 16384) and np.isfinite(out_b[0][0]).all() and np.all(out_b[1][0] == 0)

bs = BSRoformer(
    dim=32, depth=1, stereo=True, time_transformer_depth=1, freq_transformer_depth=1,
    freqs_per_bands=(64, 64, 64, 65), dim_head=16, heads=2,
    stft_n_fft=512, stft_win_length=512, stft_hop_length=128,
    mask_estimator_depth=1, mlp_expansion_factor=2,
)
out_bs = RoFormerSeparator(bs, dev, "bs_roformer", "BS-RoFormer Vocals", segment_samples=16384).separate_batch([x_chunk, z_chunk], use_fp16=True)
assert len(out_bs) == 2 and out_bs[0][0].shape == (2, 16384) and np.isfinite(out_bs[0][0]).all() and np.all(out_bs[1][0] == 0)

mel = MelBandRoformer(
    dim=32, depth=1, stereo=True, time_transformer_depth=1, freq_transformer_depth=1,
    num_bands=8, dim_head=16, heads=2,
    stft_n_fft=512, stft_win_length=512, stft_hop_length=128,
    mask_estimator_depth=1, mlp_expansion_factor=2,
)
out_mel = RoFormerSeparator(mel, dev, "mel_band_roformer", "Mel-Band RoFormer Vocals", segment_samples=16384).separate_batch([x_chunk, z_chunk], use_fp16=True)
assert len(out_mel) == 2 and out_mel[0][0].shape == (2, 16384) and np.isfinite(out_mel[0][0]).all() and np.all(out_mel[1][0] == 0)
print(f"OK:{dev}")
"""
    res = subprocess.run(
        [py_exe, "-P", "-c", code, ROOT],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=vocal_separator._clean_subprocess_env(),
        timeout=90,
        creationflags=engine_shared.SUBPROCESS_FLAGS,
    )
    ok = res.returncode == 0 and "OK:" in (res.stdout or "")
    detail = (res.stdout + "\n" + res.stderr).strip()[-400:]
    check("sep_models synthetic forward-pass (DBS-TIGER, Bandit-64, BS-RoFormer, Mel-Band RoFormer)", ok, detail)


def _run_live_gpu_dbs_tiger(py_exe):
    live_cache = tempfile.mkdtemp(prefix="mm_tiger_live_")
    live_work = tempfile.mkdtemp(prefix="mm_tiger_work_")
    try:
        rc = model_manager.download_model_worker("dbs_tiger_dnr", cache_dir=live_cache)
        check("live download JusperLee/DBS-TIGER-DnR (3.9 MB)", rc == 0, f"rc={rc}")
        if rc != 0:
            return

        _write_settings({"htdemucs_cache_dir": live_cache, "model_cache_dir": live_cache, "vocal_separator_engine": "dbs_tiger_dnr"})
        vocal_separator.clear_status_cache()
        eng_id, disp, mp, cp, note = vocal_separator.resolve_separator_engine("dbs_tiger_dnr", for_extraction=True)
        check(
            "live resolve_separator_engine finds downloaded DBS-TIGER",
            eng_id == "dbs_tiger_dnr" and bool(mp) and os.path.isfile(mp) and bool(cp) and os.path.isfile(cp) and not note,
            f"eng={eng_id}, mp={mp}, cp={cp}, note={note}",
        )

        # Build 6s 48kHz stereo test MKV
        ffmpeg = engine_shared.resolve_ffmpeg()
        mkv = os.path.join(live_work, "tiger_test.mkv")
        subprocess.run(
            [
                ffmpeg, "-y", "-loglevel", "error",
                "-f", "lavfi", "-i", "sine=f=300:d=6",
                "-f", "lavfi", "-i", "anoisesrc=d=6:c=pink:a=0.05",
                "-filter_complex", "[0:a][1:a]amix=inputs=2:duration=shortest,pan=stereo|c0=c0|c1=c0",
                "-c:a", "pcm_s16le", "-ar", "48000", mkv,
            ],
            check=True,
            creationflags=engine_shared.SUBPROCESS_FLAGS,
        )

        worker_path = vocal_separator._get_worker_script_path()
        ext_wav = os.path.join(live_work, "tiger_vocals_16k.wav")
        cfg_ext = os.path.join(live_work, "cfg_ext.json")
        with open(cfg_ext, "w", encoding="utf-8") as f:
            json.dump({
                "mode": "extract_vocals_stream",
                "separator_engine": "dbs_tiger_dnr",
                "input_media": mkv,
                "stream_index": 0,
                "output_wav": ext_wav,
                "target_sr": 16000,
                "total_duration": 6.0,
                "model_path": mp,
                "config_path": cp,
                "cache_dir": live_cache,
                "ffmpeg_path": ffmpeg,
            }, f)

        t0 = time.perf_counter()
        res_ext = subprocess.run(
            [py_exe, "-P", worker_path, cfg_ext],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
            env=vocal_separator._clean_subprocess_env(), timeout=120, creationflags=engine_shared.SUBPROCESS_FLAGS,
        )
        dt_ext = time.perf_counter() - t0
        ext_ok = res_ext.returncode == 0 and os.path.isfile(ext_wav) and os.path.getsize(ext_wav) > 1000
        if ext_ok:
            with wave.open(ext_wav, "rb") as wf:
                ext_dur = wf.getnframes() / float(wf.getframerate())
            ext_ok = abs(ext_dur - 6.0) < 0.25
        else:
            ext_dur = 0.0
        check(
            f"live RTX 3060 DBS-TIGER extract_vocals_stream ({6.0 / max(dt_ext, 1e-3):.2f}x RT, {dt_ext:.2f}s)",
            ext_ok,
            (res_ext.stdout or "")[-500:],
        )

        # Also run mute_vocals end-to-end (6s window with mute region 2.0-2.6s)
        muted_mka = os.path.join(live_work, "tiger_muted.mka")
        cfg_mute = os.path.join(live_work, "cfg_mute.json")
        with open(cfg_mute, "w", encoding="utf-8") as f:
            json.dump({
                "mode": "mute_vocals",
                "separator_engine": "dbs_tiger_dnr",
                "input_media": mkv,
                "stream_index": 0,
                "output_tracks": [{"output_audio": muted_mka, "mute_regions": [[2.0, 2.6, "test"]]}],
                "channels": 2,
                "sample_rate": 48000,
                "channel_layout": "stereo",
                "encoder": "aac",
                "bitrate": 192000,
                "fade_duration": 0.05,
                "mute_mode": "silence",
                "total_duration": 6.0,
                "model_path": mp,
                "config_path": cp,
                "cache_dir": live_cache,
                "ffmpeg_path": ffmpeg,
            }, f)
        t1 = time.perf_counter()
        res_mute = subprocess.run(
            [py_exe, "-P", worker_path, cfg_mute],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
            env=vocal_separator._clean_subprocess_env(), timeout=120, creationflags=engine_shared.SUBPROCESS_FLAGS,
        )
        dt_mute = time.perf_counter() - t1
        mute_ok = res_mute.returncode == 0 and os.path.isfile(muted_mka) and os.path.getsize(muted_mka) > 2048
        check(
            f"live RTX 3060 DBS-TIGER mute_vocals ({6.0 / max(dt_mute, 1e-3):.2f}x RT, {dt_mute:.2f}s)",
            mute_ok,
            (res_mute.stdout or "")[-500:],
        )
    finally:
        shutil.rmtree(live_cache, ignore_errors=True)
        shutil.rmtree(live_work, ignore_errors=True)


def main():
    live_gpu = "--live-gpu" in sys.argv
    old_hf = os.environ.get("HUGGINGFACE_HUB_CACHE")
    old_dirs_fn = vocal_separator.get_htdemucs_cache_search_dirs
    os.environ["HUGGINGFACE_HUB_CACHE"] = _ISO_CACHE
    vocal_separator.get_htdemucs_cache_search_dirs = lambda: [_ISO_CACHE]
    try:
        # 1. Default setting
        check(
            "DEFAULT_SETTINGS sets vocal_separator_engine=htdemucs",
            schemas.DEFAULT_SETTINGS.get("vocal_separator_engine") == "htdemucs",
            str(schemas.DEFAULT_SETTINGS.get("vocal_separator_engine")),
        )

        # 2. Catalog metadata completeness (benchmark, recommended_for, pros, cons)
        _write_settings({"htdemucs_cache_dir": _ISO_CACHE, "model_cache_dir": _ISO_CACHE})
        cat = model_manager.list_model_catalog()
        by_id = {m["id"]: m for m in cat["models"]}
        required_ids = {
            "bandit_dnr", "dbs_tiger_dnr", "bs_roformer", "mel_band_roformer",
            "htdemucs", "htdemucs_ft",
            "large-v3", "large-v3-turbo", "distil-large-v3", "medium.en", "small.en", "base.en",
            "nudenet_320n", "nudenet_640m", "vit_violence_int8",
        }
        check(
            "MODEL_CATALOG contains all 15 curated models",
            required_ids.issubset(set(by_id.keys())),
            str(sorted(required_ids - set(by_id.keys()))),
        )
        missing_meta = [
            mid for mid in required_ids
            if not (by_id[mid].get("benchmark") and by_id[mid].get("recommended_for") and by_id[mid].get("pros") and by_id[mid].get("cons"))
        ]
        check(
            "every curated model exposes benchmark, recommended_for, pros, and cons",
            not missing_meta,
            str(missing_meta),
        )

        # 3. resolve_separator_engine fallback when uncached
        eid, disp, _mp, _cp, note = vocal_separator.resolve_separator_engine("bandit_dnr")
        check(
            "resolve_separator_engine falls back cleanly to htdemucs when uncached",
            eid == "htdemucs" and "falling back to HTDemucs" in note and "HTDemucs" in disp,
            f"eid={eid}, disp={disp}, note={note}",
        )

        # 4. Populate fake cached checkpoints for all 4 new engines & shared-repo partial delete
        rev = "rev123"
        b_dir = os.path.join(_ISO_CACHE, "models--kwatcharasupat--bandit-ojsp2023-musical64", "snapshots", rev)
        _touch_bytes(os.path.join(b_dir, "model.safetensors"), b"B" * 2048)
        _touch_bytes(os.path.join(b_dir, "config.json"), b"{}")

        t_dir = os.path.join(_ISO_CACHE, "models--JusperLee--DBS-TIGER-DnR", "snapshots", rev)
        _touch_bytes(os.path.join(t_dir, "model.safetensors"), b"T" * 1024)
        _touch_bytes(os.path.join(t_dir, "config.json"), b"{}")

        rof_repo = os.path.join(_ISO_CACHE, "models--AEmotionStudio--roformer-models")
        bs_dir = os.path.join(rof_repo, "snapshots", rev, "bs_roformer", "vocals_viperx")
        mel_dir = os.path.join(rof_repo, "snapshots", rev, "mel_band_roformer", "vocals_viperx")
        _touch_bytes(os.path.join(bs_dir, "model.safetensors"), b"S" * (1024 * 1024))
        _touch_bytes(os.path.join(bs_dir, "config.yaml"), b"audio: {}\n")
        _touch_bytes(os.path.join(mel_dir, "model.safetensors"), b"M" * (2 * 1024 * 1024))
        _touch_bytes(os.path.join(mel_dir, "config.yaml"), b"audio: {}\n")

        engs = vocal_separator.find_separator_models()
        check(
            "find_separator_models detects all 4 newly cached engines",
            all(engs[k]["available"] for k in ("bandit_dnr", "dbs_tiger_dnr", "bs_roformer", "mel_band_roformer")),
            str(engs),
        )
        r_id, _, r_mp, r_cp, r_note = vocal_separator.resolve_separator_engine("bs_roformer")
        check(
            "resolve_separator_engine selects cached bs_roformer with config.yaml",
            r_id == "bs_roformer" and r_mp.endswith("model.safetensors") and r_cp.endswith("config.yaml") and not r_note,
            f"r_id={r_id}, mp={r_mp}, cp={r_cp}, note={r_note}",
        )

        # Shared repo size accounting should separate bs_roformer (1 MB) and mel_band_roformer (2 MB)
        cat2 = model_manager.list_model_catalog()
        by_id2 = {m["id"]: m for m in cat2["models"]}
        check(
            "shared repo reports per-model sizes accurately (1 MB vs 2 MB)",
            by_id2["bs_roformer"]["installed"]
            and by_id2["mel_band_roformer"]["installed"]
            and abs(by_id2["bs_roformer"]["size_mb"] - 1.0) < 0.05
            and abs(by_id2["mel_band_roformer"]["size_mb"] - 2.0) < 0.05,
            f"bs={by_id2['bs_roformer']['size_mb']}, mel={by_id2['mel_band_roformer']['size_mb']}",
        )

        # Partial delete bs_roformer leaves mel_band_roformer intact
        del1 = model_manager.delete_cached_model(model_id="bs_roformer")
        cat3 = model_manager.list_model_catalog()
        by_id3 = {m["id"]: m for m in cat3["models"]}
        check(
            "deleting bs_roformer leaves mel_band_roformer intact in shared repo",
            bool(del1["deleted"]) and not by_id3["bs_roformer"]["installed"] and by_id3["mel_band_roformer"]["installed"] and os.path.isdir(rof_repo),
            f"del1={del1}, bs={by_id3['bs_roformer']['installed']}, mel={by_id3['mel_band_roformer']['installed']}",
        )

        # Deleting mel_band_roformer now removes the entire shared repo dir
        del2 = model_manager.delete_cached_model(model_id="mel_band_roformer")
        check(
            "deleting last shared-repo model removes repo directory cleanly",
            bool(del2["deleted"]) and not os.path.exists(rof_repo),
            f"del2={del2}, exists={os.path.exists(rof_repo)}",
        )

        # 5. PyTorch forward-pass check via current Python or discovered AI runtime
        import importlib.util
        py_torch = None
        if importlib.util.find_spec("torch") is not None:
            py_torch = sys.executable
        else:
            st = vocal_separator.get_status(force_refresh=True)
            if st.get("available") and st.get("python_path"):
                py_torch = st["python_path"]

        if py_torch:
            _run_pytorch_forward_checks(py_torch)
            if live_gpu:
                _run_live_gpu_dbs_tiger(py_torch)
        else:
            print("SKIP: PyTorch runtime not available; skipping sep_models forward-pass checks.")

        print(f"\nSUMMARY: {PASS} passed, {FAIL} failed")
        if FAIL:
            sys.exit(1)
    finally:
        vocal_separator.get_htdemucs_cache_search_dirs = old_dirs_fn
        if old_hf is None:
            os.environ.pop("HUGGINGFACE_HUB_CACHE", None)
        else:
            os.environ["HUGGINGFACE_HUB_CACHE"] = old_hf
        shutil.rmtree(_ISO_APPDATA, ignore_errors=True)
        shutil.rmtree(_ISO_CACHE, ignore_errors=True)


if __name__ == "__main__":
    main()
