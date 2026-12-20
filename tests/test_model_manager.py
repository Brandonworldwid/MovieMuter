"""Unit tests for model_manager.py (catalog, safe deletion, hardware tuning)."""

import os
import shutil
import stat
import sys
import tempfile

_ISO_APPDATA = tempfile.mkdtemp(prefix="mm_model_mgr_test_")
os.environ["LOCALAPPDATA"] = _ISO_APPDATA

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import engine_shared  # noqa: E402
import model_manager  # noqa: E402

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


def _make_fake_repo(cache_dir, folder_name, marker_name, size_bytes=2048, readonly=False):
    snap = os.path.join(cache_dir, folder_name, "snapshots", "deadbeef")
    os.makedirs(snap, exist_ok=True)
    fp = os.path.join(snap, marker_name)
    with open(fp, "wb") as f:
        f.write(b"\x01" * size_bytes)
    if readonly:
        os.chmod(fp, stat.S_IREAD)
    return os.path.join(cache_dir, folder_name)


def main():
    work = tempfile.mkdtemp(prefix="mm_mm_work_")
    fake_hub = os.path.join(work, "hf_hub")
    os.makedirs(fake_hub, exist_ok=True)
    outside_dir = os.path.join(work, "not_cache", "models--Systran--faster-whisper-tiny")
    os.makedirs(outside_dir, exist_ok=True)
    non_model_dir = os.path.join(fake_hub, "random_folder")
    os.makedirs(non_model_dir, exist_ok=True)

    prev_cache = os.environ.get("HUGGINGFACE_HUB_CACHE")
    os.environ["HUGGINGFACE_HUB_CACHE"] = fake_hub
    try:
        # 1. distil-large-v3 repo resolution (uncached -> HF repo, cached -> snapshot)
        check(
            "resolve_whisper_model_path maps uncached distil-large-v3 to HF repo",
            engine_shared.resolve_whisper_model_path("distil-large-v3") == "Systran/faster-distil-whisper-large-v3",
        )

        # 2. Populate synthetic cached models (Whisper + HTDemucs + unlisted extra)
        _make_fake_repo(fake_hub, "models--Systran--faster-distil-whisper-large-v3", "model.bin", readonly=True)
        _make_fake_repo(fake_hub, "models--deepdml--faster-whisper-large-v3-turbo-ct2", "model.bin")
        _make_fake_repo(fake_hub, "models--adefossez--HTDemucs", "955717e8.safetensors")
        _make_fake_repo(fake_hub, "models--CustomOrg--faster-whisper-custom-test", "model.bin")

        resolved_distil = engine_shared.resolve_whisper_model_path("distil-large-v3")
        check(
            "resolve_whisper_model_path finds cached distil-large-v3 snapshot",
            os.path.isdir(resolved_distil) and os.path.isfile(os.path.join(resolved_distil, "model.bin")),
            str(resolved_distil),
        )

        cat = model_manager.list_model_catalog()
        by_id = {m["id"]: m for m in cat["models"]}
        check(
            "list_model_catalog detects installed distil-large-v3, turbo, and htdemucs",
            by_id["distil-large-v3"]["installed"]
            and by_id["large-v3-turbo"]["installed"]
            and by_id["htdemucs"]["installed"]
            and not by_id["base.en"]["installed"],
            str([(k, v["installed"]) for k, v in by_id.items()]),
        )
        check(
            "list_model_catalog lists unlisted extra whisper repos",
            any(x["id"] == "CustomOrg/faster-whisper-custom-test" for x in cat["extra_models"]),
            str(cat["extra_models"]),
        )

        # 3. Safe deletion (handles read-only file + rejects unsafe targets)
        del_res = model_manager.delete_cached_model(model_id="distil-large-v3")
        check(
            "delete_cached_model removes read-only cached model cleanly",
            len(del_res["deleted"]) == 1
            and not os.path.exists(os.path.join(fake_hub, "models--Systran--faster-distil-whisper-large-v3")),
            str(del_res),
        )

        for label, bad_path in (
            ("outside_cache_root", outside_dir),
            ("cache_root_itself", fake_hub),
            ("non_model_folder", non_model_dir),
        ):
            raised = False
            try:
                model_manager.delete_cached_model(path=bad_path)
            except ValueError:
                raised = True
            check(f"delete_cached_model rejects {label}", raised, f"path={bad_path}")

        # 4. recommend_settings_from_hardware across all 4 tiers
        r_ultra = model_manager.recommend_settings_from_hardware({
            "gpu_name": "RTX 4090", "vram_total_gb": 24.0, "cuda_installed": True,
            "ct2_cuda_count": 1, "ct2_cuda_types": ["float16", "int8_float16"],
            "htdemucs_available": True, "cpu_cores": 16, "ram_total_gb": 64.0,
        })
        check("recommend ultra tier", r_ultra["tier"] == "ultra" and r_ultra["recommended"]["whisper_model"] == "large-v3" and r_ultra["batch_size"] == 16, str(r_ultra))

        r_high = model_manager.recommend_settings_from_hardware({
            "gpu_name": "RTX 3060 Ti", "vram_total_gb": 8.0, "cuda_installed": True,
            "ct2_cuda_count": 1, "ct2_cuda_types": ["float16"],
            "htdemucs_available": True, "cpu_cores": 12, "ram_total_gb": 32.0,
        })
        check("recommend high tier", r_high["tier"] == "high" and r_high["recommended"]["whisper_model"] == "large-v3-turbo" and r_high["batch_size"] == 8, str(r_high))

        r_bal = model_manager.recommend_settings_from_hardware({
            "gpu_name": "GTX 1650", "vram_total_gb": 4.0, "cuda_installed": True,
            "ct2_cuda_count": 1, "ct2_cuda_types": ["int8_float16"],
            "htdemucs_available": False, "cpu_cores": 6, "ram_total_gb": 16.0,
        })
        check("recommend balanced tier", r_bal["tier"] == "balanced" and r_bal["recommended"]["subtitle_express_mode"] is True and r_bal["recommended"]["whisper_model"] == "small.en", str(r_bal))

        r_cpu = model_manager.recommend_settings_from_hardware({
            "gpu_name": "", "vram_total_gb": 0.0, "cuda_installed": False,
            "ct2_cuda_count": 0, "ct2_cuda_types": [],
            "htdemucs_available": False, "cpu_cores": 8, "ram_total_gb": 16.0,
        })
        check("recommend cpu_express tier", r_cpu["tier"] == "cpu_express" and r_cpu["recommended"]["whisper_model"] == "small.en" and r_cpu["recommended"]["subtitle_express_mode"] is True, str(r_cpu))

        # 5. detect_hardware_specs returns valid keys
        hw = model_manager.detect_hardware_specs()
        check(
            "detect_hardware_specs returns valid CPU/RAM/GPU dict",
            isinstance(hw.get("cpu_cores"), int) and hw["cpu_cores"] >= 1 and "vram_total_gb" in hw and "ram_total_gb" in hw,
            str(hw),
        )

        print(f"\nSUMMARY: {PASS} passed, {FAIL} failed")
        if FAIL:
            sys.exit(1)
    finally:
        if prev_cache is None:
            os.environ.pop("HUGGINGFACE_HUB_CACHE", None)
        else:
            os.environ["HUGGINGFACE_HUB_CACHE"] = prev_cache
        shutil.rmtree(work, ignore_errors=True)
        shutil.rmtree(_ISO_APPDATA, ignore_errors=True)


if __name__ == "__main__":
    main()
