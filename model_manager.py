"""Interactive Model & Cache Manager + 15-Second Auto-Tune Hardware Benchmark.

Manages curated Whisper (CTranslate2) and HTDemucs (.safetensors) models across
configured HuggingFace Hub cache directories, supports hf_xet-accelerated downloads
with live MB/s progress (executed inside transcribe_worker so frozen builds stay
compact), validates cache-root boundaries before deleting any model folder, and
runs a short local GPU/CPU benchmark to recommend optimal MovieMuter settings.
"""

import ctypes
import fnmatch
import glob
import importlib.util
import json
import os
import platform
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import time
import wave

import cuda_manager
import engine_shared
import vocal_separator

MODEL_CATALOG = [
    {
        "id": "bandit_dnr",
        "kind": "cinema_dnr",
        "engine_id": "bandit_dnr",
        "name": "Cinema DnR — Bandit-64",
        "repo_id": "kwatcharasupat/bandit-ojsp2023-musical64",
        "allow_patterns": ["model.safetensors", "config.json"],
        "marker": "model.safetensors",
        "est_size_mb": 142,
        "benchmark": "64-band DnR (Speech/FX/Music) · 142 MB",
        "recommended_for": "Best overall Movies & TV Shows",
        "description": "3-stem cinematic separator trained on film mixes (Dialogue, Music, SFX)",
        "pros": [
            "Trained directly on film/TV mixes; protects explosions & gunfire",
            "Separates spoken dialogue from sung background music",
        ],
        "cons": [
            "Heavier than HTDemucs on full-movie extraction",
        ],
    },
    {
        "id": "dbs_tiger_dnr",
        "kind": "cinema_dnr",
        "engine_id": "dbs_tiger_dnr",
        "name": "Cinema DnR — DBS-TIGER",
        "repo_id": "JusperLee/DBS-TIGER-DnR",
        "allow_patterns": ["model.safetensors", "config.json"],
        "marker": "model.safetensors",
        "est_size_mb": 4,
        "benchmark": "15.90 dB Speech SI-SDR · 3.9 MB",
        "recommended_for": "Fastest Cinema Filtering / Express Mode / CPU",
        "description": "Ultra-light 1.0M-param Dynamic Band Splitting 3-stem cinema model",
        "pros": [
            "Tiny 3.9 MB download with 15.90 dB dialogue isolation on DnR v2",
            "Fast on older GPUs, laptops, and CPUs",
        ],
        "cons": [
            "Slightly lower music/SFX fidelity than Bandit-64 on dense scores",
        ],
    },
    {
        "id": "bs_roformer",
        "kind": "music_vocal",
        "engine_id": "bs_roformer",
        "name": "BS-RoFormer Vocals (viperx)",
        "repo_id": "AEmotionStudio/roformer-models",
        "allow_patterns": [
            "bs_roformer/vocals_viperx/model.safetensors",
            "bs_roformer/vocals_viperx/config.yaml",
        ],
        "marker": "bs_roformer/vocals_viperx/model.safetensors",
        "est_size_mb": 610,
        "benchmark": "12.97 dB Vocal SDR · 610 MB",
        "recommended_for": "Music/Song Muting, Musicals & Hardest Bleed",
        "description": "Top-tier band-split RoPE transformer for pure vocal isolation",
        "pros": [
            "Highest raw vocal isolation (+3.8 dB SDR over HTDemucs)",
            "Strips faint reverb echoes even over loud tracks",
        ],
        "cons": [
            "610 MB download and heavier GPU compute",
            "Treats sung lyrics the same as spoken dialogue",
        ],
    },
    {
        "id": "mel_band_roformer",
        "kind": "music_vocal",
        "engine_id": "mel_band_roformer",
        "name": "Mel-Band RoFormer Vocals (viperx)",
        "repo_id": "AEmotionStudio/roformer-models",
        "allow_patterns": [
            "mel_band_roformer/vocals_viperx/model.safetensors",
            "mel_band_roformer/vocals_viperx/config.yaml",
        ],
        "marker": "mel_band_roformer/vocals_viperx/model.safetensors",
        "est_size_mb": 961,
        "benchmark": "11.43 dB Vocal SDR · 961 MB",
        "recommended_for": "Smooth Backing Music & Soundtrack Preservation",
        "description": "Perceptual mel-band transformer with smooth instrumental bed",
        "pros": [
            "Lowest-artifact music bed after removing vocals",
            "Strong vocal separation on dense pop/rock/film scores",
        ],
        "cons": [
            "Largest download (961 MB) and highest VRAM usage",
            "Treats sung lyrics the same as spoken dialogue",
        ],
    },
    {
        "id": "htdemucs",
        "kind": "htdemucs",
        "engine_id": "htdemucs",
        "name": "HTDemucs (4-Stem)",
        "repo_id": "adefossez/HTDemucs",
        "allow_patterns": ["955717e8.safetensors"],
        "marker": "955717e8.safetensors",
        "est_size_mb": 84,
        "benchmark": "~9.0 dB Vocal SDR · 84 MB",
        "recommended_for": "Fast All-Rounder & Default Built-In Engine",
        "description": "4-stem model for fast surgical vocal-only muting",
        "pros": [
            "Compact 84 MB and ~73x real-time on RTX 3060",
            "Reliable baseline for both music and movies",
        ],
        "cons": [
            "Trained on music rather than film SFX (explosions can bleed slightly)",
        ],
    },
    {
        "id": "htdemucs_ft",
        "kind": "htdemucs",
        "engine_id": "htdemucs",
        "name": "HTDemucs-ft (Vocals Specialist)",
        "repo_id": "adefossez/HTDemucs-ft",
        "allow_patterns": ["04573f0d.safetensors"],
        "marker": "04573f0d.safetensors",
        "est_size_mb": 84,
        "benchmark": "Fine-tuned Vocals · 84 MB",
        "recommended_for": "Step 1 HTDemucs Vocal Extraction",
        "description": "Fine-tuned vocals specialist paired with HTDemucs in Step 1",
        "pros": [
            "Sharper vocal extraction for Whisper transcription",
            "Auto-selected whenever HTDemucs is active in Step 1",
        ],
        "cons": [
            "Used for vocal extraction only (paired with base 4-stem for muting)",
        ],
    },
    {
        "id": "large-v3",
        "kind": "whisper",
        "name": "Whisper large-v3",
        "repo_id": "Systran/faster-whisper-large-v3",
        "marker": "model.bin",
        "est_size_mb": 3090,
        "benchmark": "Best accuracy · ~4–5 min / 2h RTX",
        "recommended_for": "Maximum Accuracy & Sniper Stage 2 Verification",
        "description": "Highest accuracy for noisy, accented, or whispered dialogue",
        "pros": [
            "Tightest profanity recall and word timestamps across all languages",
            "Ideal Stage 2 refiner in Turbo + large-v3 Sniper Mode",
        ],
        "cons": [
            "Largest Whisper download (~3.1 GB) and slowest full-movie pass",
        ],
    },
    {
        "id": "large-v3-turbo",
        "kind": "whisper",
        "name": "Whisper large-v3-turbo",
        "repo_id": "deepdml/faster-whisper-large-v3-turbo-ct2",
        "marker": "model.bin",
        "est_size_mb": 1620,
        "benchmark": "High accuracy · ~90s / 2h RTX",
        "recommended_for": "Best Everyday Default & Sniper Stage 1",
        "description": "Fastest large multilingual Whisper model (~90s/movie on RTX)",
        "pros": [
            "~3x faster than large-v3 with near-identical recall",
            "Multilingual; pairs directly with large-v3 in Sniper Mode",
        ],
        "cons": [
            "Slightly looser on faint whispered profanity than full large-v3",
        ],
    },
    {
        "id": "distil-large-v3",
        "kind": "whisper",
        "name": "Distil-Whisper large-v3",
        "repo_id": "Systran/faster-distil-whisper-large-v3",
        "marker": "model.bin",
        "est_size_mb": 1510,
        "benchmark": "Fastest large EN · ~1.5 GB",
        "recommended_for": "Fast English Movies on 4–6 GB GPUs",
        "description": "Fast English-tuned distilled large-v3 model",
        "pros": [
            "Fewer hallucinations/repetitions over loud music and action scenes",
            "Lighter on VRAM than full large-v3",
        ],
        "cons": [
            "English only; word timestamps can be slightly looser than large-v3",
        ],
    },
    {
        "id": "medium.en",
        "kind": "whisper",
        "name": "Whisper medium.en",
        "repo_id": "Systran/faster-whisper-medium.en",
        "marker": "model.bin",
        "est_size_mb": 1530,
        "benchmark": "Balanced EN · ~1.5 GB",
        "recommended_for": "Legacy Mid-Tier GPUs (4–6 GB VRAM)",
        "description": "Strong English accuracy on 4–6 GB VRAM",
        "pros": [
            "Well-tested English accuracy on older hardware",
        ],
        "cons": [
            "English only; distil-large-v3 is usually faster and cleaner",
        ],
    },
    {
        "id": "small.en",
        "kind": "whisper",
        "name": "Whisper small.en",
        "repo_id": "Systran/faster-whisper-small.en",
        "marker": "model.bin",
        "est_size_mb": 485,
        "benchmark": "Lightweight EN · 485 MB",
        "recommended_for": "Low-VRAM Laptops & CPU Express Mode",
        "description": "Lightweight English model for low VRAM / CPU",
        "pros": [
            "Small 485 MB footprint with low RAM/VRAM usage",
        ],
        "cons": [
            "English only; can miss mumbled or overlapping profanity",
        ],
    },
    {
        "id": "base.en",
        "kind": "whisper",
        "name": "Whisper base.en",
        "repo_id": "Systran/faster-whisper-base.en",
        "marker": "model.bin",
        "est_size_mb": 145,
        "benchmark": "Starter EN · 145 MB",
        "recommended_for": "Quick Testing & CPU-Only PCs",
        "description": "Ultra-fast starter model (CPU friendly)",
        "pros": [
            "Tiny 145 MB download; fastest on CPU-only PCs",
        ],
        "cons": [
            "English only; noticeably lower recall than large-v3-turbo",
        ],
    },
    {
        "id": "mms_fa_aligner",
        "kind": "aligner",
        "name": "MMS-300M Forced Aligner (CTC)",
        "repo_id": "MahmoudAshraf/mms-300m-1130-forced-aligner",
        "allow_patterns": ["model.safetensors", "config.json", "vocab.json"],
        "marker": "model.safetensors",
        "est_size_mb": 1204,
        "benchmark": "20 ms CTC phoneme precision · 1,130 languages",
        "recommended_for": "Surgical Phoneme Dip & Millisecond Word Boundaries",
        "description": "Meta Wav2Vec2 CTC forced aligner for millisecond phoneme/word snapping",
        "pros": [
            "Pinpoints exact 20 ms vowel & consonant boundaries (eliminates Whisper drift)",
            "Snaps even rough subtitle cross-check hits to exact spoken milliseconds",
        ],
        "cons": [
            "1.2 GB download; requires the PyTorch AI runtime (CUDA recommended)",
        ],
    },
    {
        "id": "nllb_200_600m_ct2",
        "kind": "translator",
        "name": "NLLB-200 Distilled 600M (INT8)",
        "repo_id": "JustFrederik/nllb-200-distilled-600M-ct2-int8",
        "allow_patterns": [
            "model.bin",
            "tokenizer.json",
            "config.json",
            "shared_vocabulary.txt",
            "special_tokens_map.json",
            "tokenizer_config.json",
        ],
        "marker": "model.bin",
        "est_size_mb": 615,
        "benchmark": "INT8 CTranslate2 · 615 MB · 200 languages",
        "recommended_for": "Offline Any-to-Any Dubbing Script Translation",
        "description": "Fast offline neural translator covering all 23 Chatterbox languages",
        "pros": [
            "Runs completely offline inside CTranslate2 (zero PyTorch required)",
            "Translates between any pair of supported dubbing languages",
        ],
        "cons": [
            "615 MB download; literal subtitle lines may run slightly longer than speech",
        ],
    },
    {
        "id": "nudenet_320n",
        "kind": "vision",
        "name": "NudeNet v3 (320n Fast)",
        "repo_id": "zhangsongbo365/nudenet_onnx",
        "allow_patterns": ["320n.onnx"],
        "marker": "320n.onnx",
        "est_size_mb": 12,
        "benchmark": "YOLOv8n 320px · 12 MB · MIT",
        "recommended_for": "Fast Nudity / Explicit Bounding-Box Scan (Default)",
        "description": "Lightweight ONNX object detector locating explicit regions for smart box blur",
        "pros": [
            "Tiny 12 MB MIT-licensed model; runs fast on CPU inside ONNX Runtime",
            "Outputs exact bounding boxes for Smart Region Blur",
        ],
        "cons": [
            "Lower recall on small or distant subjects than 640m",
        ],
    },
    {
        "id": "nudenet_640m",
        "kind": "vision",
        "name": "NudeNet v3 (640m Precision)",
        "repo_id": "zhangsongbo365/nudenet_onnx",
        "allow_patterns": ["640m.onnx"],
        "marker": "640m.onnx",
        "est_size_mb": 103,
        "benchmark": "YOLOv8m 640px · 103 MB · MIT",
        "recommended_for": "High-Precision Nudity / Smart Region Blur",
        "description": "Higher-resolution ONNX detector for accurate region masking on HD movies",
        "pros": [
            "Sharper bounding boxes and better recall on wide shots than 320n",
            "MIT-licensed; runs offline via bundled ONNX Runtime",
        ],
        "cons": [
            "103 MB download; ~3-4x slower per frame on CPU than 320n",
        ],
    },
    {
        "id": "vit_violence_int8",
        "kind": "vision",
        "name": "ViT Violence Detector (INT8)",
        "repo_id": "onnx-community/vit-base-violence-detection-ONNX",
        "allow_patterns": [
            "onnx/model_quantized.onnx",
            "config.json",
            "preprocessor_config.json",
        ],
        "marker": "onnx/model_quantized.onnx",
        "est_size_mb": 87,
        "benchmark": "ViT-Base INT8 224px · 87 MB",
        "recommended_for": "Graphic Violence & Gore Scene Detection",
        "description": "INT8 quantized Vision Transformer trained to flag violent/graphic scenes",
        "pros": [
            "Quantized 87 MB ONNX checkpoint runs locally without PyTorch",
            "Catches intense fights and graphic violence across full frames",
        ],
        "cons": [
            "Frame-level score only (no bounding box); may flag dark action scenes",
        ],
    },
]


def _hf_repo_folder_name(repo_id):
    return "models--" + str(repo_id or "").strip().replace("/", "--")


_SEP_KINDS = {"htdemucs", "cinema_dnr", "music_vocal", "aligner"}
_EXTRA_NAME_KEYWORDS = (
    "whisper", "demucs", "bandit", "tiger", "roformer", "dnr",
    "mms", "aligner", "nllb", "nudenet", "violence",
)


def _get_catalog_repo_folders():
    return {_hf_repo_folder_name(s["repo_id"]).lower() for s in MODEL_CATALOG}


def _shared_repo_ids():
    counts = {}
    for s in MODEL_CATALOG:
        rid = s["repo_id"].lower()
        counts[rid] = counts.get(rid, 0) + 1
    return {rid for rid, cnt in counts.items() if cnt > 1}


def _load_cfg():
    try:
        p = engine_shared.get_settings_path()
        if os.path.isfile(p):
            with open(p, "r", encoding="utf-8") as f:
                data = json.load(f)
            return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError, ValueError):
        pass
    return {}


def get_model_spec(model_id):
    """Look up a curated model entry by friendly id or HuggingFace repo_id."""
    target = str(model_id or "").strip().lower()
    if not target:
        return None
    for spec in MODEL_CATALOG:
        if spec["id"].lower() == target or spec["repo_id"].lower() == target:
            return dict(spec)
    return None


def _is_hf_xet_available():
    try:
        if importlib.util.find_spec("hf_xet") is not None:
            return True
    except (ImportError, ValueError):
        pass
    if getattr(sys, "frozen", False):
        worker_exe = os.path.join(os.path.dirname(sys.executable), "transcribe_worker.exe")
        if os.path.isfile(worker_exe):
            return True
    return False


def get_preferred_cache_dir(kind="whisper"):
    """Return the preferred HuggingFace hub cache directory for whisper or separation models."""
    cfg = _load_cfg()
    cfg_key = "htdemucs_cache_dir" if kind in _SEP_KINDS else "model_cache_dir"
    custom = (cfg.get(cfg_key) or "").strip()
    if custom:
        if os.path.basename(os.path.normpath(custom)).lower() == "hub":
            return os.path.abspath(custom)
        return os.path.abspath(os.path.join(custom, "hub"))

    for env_key in ("HUGGINGFACE_HUB_CACHE", "HF_HUB_CACHE"):
        val = (os.environ.get(env_key) or "").strip()
        if val:
            return os.path.abspath(val)

    hf_home = (os.environ.get("HF_HOME") or "").strip()
    if hf_home:
        return os.path.abspath(os.path.join(hf_home, "hub"))

    return os.path.abspath(os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "hub"))


def get_allowed_cache_roots():
    """Return deduplicated list of existing HF cache directories allowed for scan/delete."""
    candidates = []
    candidates.extend(engine_shared.get_whisper_cache_search_dirs())
    candidates.extend(vocal_separator.get_htdemucs_cache_search_dirs())
    for kind in ("whisper", "htdemucs"):
        pref = get_preferred_cache_dir(kind)
        if pref and os.path.isdir(pref):
            candidates.append(pref)

    seen = set()
    roots = []
    for p in candidates:
        if not p or not os.path.isdir(p):
            continue
        rp = os.path.realpath(p)
        key = os.path.normcase(rp)
        if key not in seen:
            seen.add(key)
            roots.append(rp)
    return roots


def _dir_size_bytes(path):
    total = 0
    for root, _, files in os.walk(path):
        for fn in files:
            fp = os.path.join(root, fn)
            try:
                if not os.path.islink(fp):
                    total += os.path.getsize(fp)
            except OSError:
                pass
    return total


def _snapshot_has_marker(repo_dir, marker):
    snaps = os.path.join(repo_dir, "snapshots")
    if not os.path.isdir(snaps):
        return False
    marker_rel = os.path.join(*str(marker).replace("\\", "/").split("/"))
    for snap in glob.glob(os.path.join(snaps, "*")):
        if os.path.isfile(os.path.join(snap, marker_rel)):
            return True
    return False


def _matched_pattern_files(repo_dir, allow_patterns):
    """Return all files under snapshots/* matching any glob pattern in allow_patterns."""
    snaps = os.path.join(repo_dir, "snapshots")
    if not os.path.isdir(snaps) or not allow_patterns:
        return []
    matched = []
    for snap in glob.glob(os.path.join(snaps, "*")):
        if not os.path.isdir(snap):
            continue
        for root, _, files in os.walk(snap):
            for fn in files:
                fp = os.path.join(root, fn)
                rel = os.path.relpath(fp, snap).replace("\\", "/")
                if any(fnmatch.fnmatch(rel, pat) for pat in allow_patterns):
                    matched.append(fp)
    return matched


def _files_size_bytes(file_paths):
    """Sum unique real file sizes across paths (dereferences HF Hub blob symlinks)."""
    seen = set()
    total = 0
    for fp in file_paths:
        try:
            rp = os.path.realpath(fp)
            key = os.path.normcase(rp)
            if key in seen or not os.path.isfile(rp):
                continue
            seen.add(key)
            total += os.path.getsize(rp)
        except OSError:
            pass
    return total


def _repo_has_any_valid_model_file(repo_dir):
    snaps = os.path.join(repo_dir, "snapshots")
    if not os.path.isdir(snaps):
        return False
    for snap in glob.glob(os.path.join(snaps, "*")):
        if os.path.isfile(os.path.join(snap, "model.bin")):
            return True
        if glob.glob(os.path.join(snap, "*.safetensors")):
            return True
        if glob.glob(os.path.join(snap, "**", "*.safetensors"), recursive=True):
            return True
        if glob.glob(os.path.join(snap, "*.onnx")):
            return True
        if glob.glob(os.path.join(snap, "**", "*.onnx"), recursive=True):
            return True
    return False


def resolve_vision_model_path(model_id):
    """Return the exact cached .onnx file path for a curated vision model, or None."""
    spec = get_model_spec(model_id)
    if not spec or spec.get("kind") != "vision":
        return None
    repo_folder = _hf_repo_folder_name(spec["repo_id"])
    marker_rel = os.path.join(*str(spec["marker"]).replace("\\", "/").split("/"))
    for root in get_allowed_cache_roots():
        snaps = os.path.join(root, repo_folder, "snapshots")
        if not os.path.isdir(snaps):
            continue
        for snap in sorted(glob.glob(os.path.join(snaps, "*")), reverse=True):
            cand = os.path.join(snap, marker_rel)
            if os.path.isfile(cand):
                return cand
    return None


def list_model_catalog():
    """Scan all allowed HF cache roots and return curated + extra cached models."""
    roots = get_allowed_cache_roots()
    shared_repos = _shared_repo_ids()
    claimed_paths = set()
    models_out = []
    total_cached_mb = 0.0

    for spec in MODEL_CATALOG:
        prefixes = [_hf_repo_folder_name(spec["repo_id"])]
        if spec["kind"] == "whisper":
            for alias_pref in engine_shared._WHISPER_MODEL_REPO_PREFIXES.get(spec["id"].lower(), []):
                if alias_pref not in prefixes:
                    prefixes.append(alias_pref)

        is_shared = spec["repo_id"].lower() in shared_repos and bool(spec.get("allow_patterns"))
        found_path = ""
        found_bytes = 0
        for root in roots:
            for pref in prefixes:
                cand = os.path.join(root, pref)
                if not os.path.isdir(cand):
                    continue
                if _snapshot_has_marker(cand, spec["marker"]):
                    real_cand = os.path.realpath(cand)
                    claimed_paths.add(os.path.normcase(real_cand))
                    if not found_path:
                        found_path = cand
                        if is_shared:
                            found_bytes = _files_size_bytes(_matched_pattern_files(cand, spec["allow_patterns"]))
                        else:
                            found_bytes = _dir_size_bytes(cand)
                    break
            if found_path:
                break

        size_mb = round(found_bytes / (1024 * 1024), 1) if found_path else 0.0
        if found_path:
            total_cached_mb += size_mb

        models_out.append({
            "id": spec["id"],
            "kind": spec["kind"],
            "engine_id": spec.get("engine_id"),
            "name": spec["name"],
            "repo_id": spec["repo_id"],
            "description": spec["description"],
            "benchmark": spec.get("benchmark", ""),
            "recommended_for": spec.get("recommended_for", ""),
            "pros": list(spec.get("pros") or []),
            "cons": list(spec.get("cons") or []),
            "est_size_mb": spec["est_size_mb"],
            "installed": bool(found_path),
            "size_mb": size_mb,
            "path": found_path,
        })

    # Discover unlisted cached Whisper / separator repos so users can clean them up too
    extra_models = []
    seen_extra = set()
    for root in roots:
        try:
            entries = sorted(os.listdir(root))
        except OSError:
            continue
        for entry in entries:
            low = entry.lower()
            if not low.startswith("models--"):
                continue
            if not any(kw in low for kw in _EXTRA_NAME_KEYWORDS):
                continue
            cand = os.path.join(root, entry)
            if not os.path.isdir(cand):
                continue
            real_cand = os.path.realpath(cand)
            key = os.path.normcase(real_cand)
            if key in claimed_paths or key in seen_extra:
                continue
            if not _repo_has_any_valid_model_file(cand):
                continue
            seen_extra.add(key)
            size_mb = round(_dir_size_bytes(cand) / (1024 * 1024), 1)
            total_cached_mb += size_mb
            repo_disp = entry.replace("models--", "", 1).replace("--", "/")
            extra_kind = "htdemucs" if any(k in low for k in ("demucs", "bandit", "tiger", "roformer", "dnr")) else "whisper"
            extra_models.append({
                "id": repo_disp,
                "kind": extra_kind,
                "name": repo_disp,
                "repo_id": repo_disp,
                "description": "Cached model outside default catalog",
                "est_size_mb": int(round(size_mb)),
                "installed": True,
                "size_mb": size_mb,
                "path": cand,
            })

    return {
        "models": models_out,
        "extra_models": extra_models,
        "total_cached_mb": round(total_cached_mb, 1),
        "whisper_cache_dir": get_preferred_cache_dir("whisper"),
        "htdemucs_cache_dir": get_preferred_cache_dir("htdemucs"),
        "hf_xet_available": _is_hf_xet_available(),
    }


def _force_remove_readonly(func, path, _exc):
    try:
        os.chmod(path, stat.S_IWRITE)
    except OSError:
        pass
    func(path)


def _validate_cache_delete_target(target_path, allowed_roots):
    if not target_path or not os.path.exists(target_path):
        raise ValueError("Model cache path does not exist.")
    if os.path.islink(target_path):
        raise ValueError("Refusing to delete symlink inside HuggingFace model cache.")

    real_target = os.path.realpath(target_path)
    if not os.path.isdir(real_target):
        raise ValueError("Model cache target must be a directory.")

    parent_norm = os.path.normcase(os.path.dirname(real_target))
    allowed_norms = {os.path.normcase(os.path.realpath(r)) for r in allowed_roots}
    if parent_norm not in allowed_norms:
        raise ValueError("Refusing to delete path outside HuggingFace model cache.")

    base = os.path.basename(real_target).lower()
    if not base.startswith("models--"):
        raise ValueError("Refusing to delete non-model directory inside cache.")
    if base not in _get_catalog_repo_folders() and not any(kw in base for kw in _EXTRA_NAME_KEYWORDS):
        raise ValueError("Refusing to delete non-model directory inside cache.")
    return real_target


def _delete_shared_repo_model(real_repo_dir, spec):
    """Remove only this model's snapshot files and unreferenced blobs inside a shared HF repo."""
    matched = _matched_pattern_files(real_repo_dir, spec.get("allow_patterns") or [])
    candidate_blobs = set()
    freed = 0
    for fp in matched:
        try:
            rp = os.path.realpath(fp)
            if os.path.isfile(rp):
                candidate_blobs.add(os.path.normcase(rp))
            os.chmod(fp, stat.S_IWRITE)
        except OSError:
            pass
        try:
            os.remove(fp)
        except OSError:
            pass
        # Clean up empty parent dirs below snapshots/<rev>/
        parent = os.path.dirname(fp)
        snaps_dir = os.path.join(real_repo_dir, "snapshots")
        while parent and os.path.normcase(os.path.realpath(parent)) != os.path.normcase(os.path.realpath(snaps_dir)):
            try:
                if os.path.isdir(parent) and not os.listdir(parent):
                    os.rmdir(parent)
                    parent = os.path.dirname(parent)
                else:
                    break
            except OSError:
                break

    # Compute realpaths still referenced by remaining snapshot entries
    still_referenced = set()
    snaps_root = os.path.join(real_repo_dir, "snapshots")
    if os.path.isdir(snaps_root):
        for root, _, files in os.walk(snaps_root):
            for fn in files:
                still_referenced.add(os.path.normcase(os.path.realpath(os.path.join(root, fn))))

    for blob_norm in candidate_blobs:
        if blob_norm in still_referenced:
            continue
        if os.path.isfile(blob_norm):
            try:
                freed += os.path.getsize(blob_norm)
                os.chmod(blob_norm, stat.S_IWRITE)
                os.remove(blob_norm)
            except OSError:
                pass
    return freed


def delete_cached_model(model_id=None, path=None):
    """Safely delete a cached Whisper or separator repo directory (partial delete for shared repos)."""
    roots = get_allowed_cache_roots()
    targets = []
    spec = get_model_spec(model_id) if model_id else None
    shared_repos = _shared_repo_ids()

    if path:
        targets.append(path)
    elif model_id:
        cat = list_model_catalog()
        mid_low = str(model_id).strip().lower()
        for item in cat["models"] + cat["extra_models"]:
            if item["installed"] and item["path"]:
                if item["id"].lower() == mid_low or item["repo_id"].lower() == mid_low:
                    targets.append(item["path"])
        if not targets:
            return {"deleted": [], "freed_mb": 0.0}
    else:
        raise ValueError("Either model_id or path is required.")

    deleted = []
    freed_bytes = 0
    cleared_sep = False

    for raw_t in targets:
        real_t = _validate_cache_delete_target(raw_t, roots)
        base_low = os.path.basename(real_t).lower()
        is_shared_target = (
            spec is not None
            and spec["repo_id"].lower() in shared_repos
            and _hf_repo_folder_name(spec["repo_id"]).lower() == base_low
            and bool(spec.get("allow_patterns"))
        )
        other_installed_in_repo = False
        if is_shared_target:
            for other in MODEL_CATALOG:
                if other["id"] == spec["id"] or other["repo_id"].lower() != spec["repo_id"].lower():
                    continue
                if _snapshot_has_marker(real_t, other["marker"]):
                    other_installed_in_repo = True
                    break

        if is_shared_target and other_installed_in_repo:
            freed_bytes += _delete_shared_repo_model(real_t, spec)
            deleted.append(f"{real_t}::{spec['id']}")
        else:
            freed_bytes += _dir_size_bytes(real_t)
            for r, dirs, files in os.walk(real_t, topdown=False):
                for fn in files:
                    fp = os.path.join(r, fn)
                    try:
                        os.chmod(fp, stat.S_IWRITE)
                    except OSError:
                        pass
                for dn in dirs:
                    dp = os.path.join(r, dn)
                    try:
                        os.chmod(dp, stat.S_IWRITE)
                    except OSError:
                        pass
            try:
                os.chmod(real_t, stat.S_IWRITE)
            except OSError:
                pass
            shutil.rmtree(real_t, onexc=_force_remove_readonly)
            deleted.append(real_t)

        if any(k in base_low for k in ("demucs", "bandit", "tiger", "roformer", "dnr")) or (spec and spec["kind"] in _SEP_KINDS):
            cleared_sep = True

    if cleared_sep:
        vocal_separator.clear_status_cache()

    return {"deleted": deleted, "freed_mb": round(freed_bytes / (1024 * 1024), 1)}


def download_model_worker(model_id, cache_dir=None):
    """Download a curated model via huggingface_hub (hf_xet accelerated) with live MB/s logs.

    Intended to run inside step2_transcribe.py / transcribe_worker.exe so the lightweight
    GUI executable never needs to bundle huggingface_hub or hf_xet.
    """
    spec = get_model_spec(model_id)
    if not spec:
        print(f"ERROR: Unknown model id '{model_id}'.", flush=True)
        return 1

    target_cache = os.path.abspath(cache_dir) if cache_dir else get_preferred_cache_dir(spec["kind"])
    os.makedirs(target_cache, exist_ok=True)
    est_bytes = max(1, int(spec["est_size_mb"] * 1024 * 1024))
    repo_dir = os.path.join(target_cache, _hf_repo_folder_name(spec["repo_id"]))

    xet_on = importlib.util.find_spec("hf_xet") is not None
    print(
        f"Downloading {spec['name']} ({spec['repo_id']}) -> {target_cache}"
        + (" [hf_xet fast transfer]" if xet_on else ""),
        flush=True,
    )

    from huggingface_hub import snapshot_download
    from huggingface_hub.utils import tqdm as hf_tqdm

    state_lock = threading.Lock()
    state = {
        "tqdm_done": 0,
        "tqdm_total": 0,
        "disk_done": 0,
        "start_ts": time.time(),
        "last_emit": 0.0,
        "last_pct": -1,
        "last_bytes": 0,
        "last_ts": time.time(),
        "ema_mbps": 0.0,
    }
    stop_poller = threading.Event()

    def _emit_progress(force=False, done_override=None, total_override=None, pct_override=None):
        now = time.time()
        with state_lock:
            if not force and (now - state["last_emit"]) < 0.25:
                return
            done_b = done_override if done_override is not None else max(state["tqdm_done"], state["disk_done"])
            total_b = total_override if total_override is not None else max(state["tqdm_total"], est_bytes, done_b)
            dt = max(0.05, now - state["last_ts"])
            if done_b > state["last_bytes"]:
                inst_mbps = ((done_b - state["last_bytes"]) / (1024 * 1024)) / dt
                state["ema_mbps"] = inst_mbps if state["ema_mbps"] <= 0 else (0.35 * inst_mbps + 0.65 * state["ema_mbps"])
                state["last_bytes"] = done_b
                state["last_ts"] = now
            elif (now - state["last_ts"]) > 3.0:
                state["ema_mbps"] *= 0.7

            mbps = round(max(0.0, state["ema_mbps"]), 2)
            pct = (
                int(pct_override)
                if pct_override is not None
                else min(99, max(0, int(done_b * 100 / max(1, total_b))))
            )
            rem_bytes = max(0, total_b - done_b)
            eta_sec = int(round((rem_bytes / (1024 * 1024)) / mbps)) if (mbps >= 0.2 and pct < 100) else 0
            state["last_emit"] = now
            pct_changed = pct != state["last_pct"]
            state["last_pct"] = pct

        payload = {
            "model_id": spec["id"],
            "name": spec["name"],
            "downloaded_mb": round(done_b / (1024 * 1024), 1),
            "total_mb": round(total_b / (1024 * 1024), 1),
            "speed_mbps": mbps,
            "pct": pct,
            "eta_sec": eta_sec,
            "hf_xet": xet_on,
        }
        print(f"[MODEL_DL] {json.dumps(payload)}", flush=True)
        if pct_changed or force:
            print(f"[PROGRESS] {pct}", flush=True)

    def _poll_disk():
        while not stop_poller.is_set():
            if os.path.isdir(repo_dir):
                cur_b = _dir_size_bytes(repo_dir)
                with state_lock:
                    if cur_b > state["disk_done"]:
                        state["disk_done"] = cur_b
                _emit_progress(force=False)
            stop_poller.wait(0.5)

    class _ProgressTqdm(hf_tqdm):
        def __init__(self, *args, **kwargs):
            self._mm_is_bytes = kwargs.get("unit") in ("B", "bytes")
            self._mm_local_n = 0
            super().__init__(*args, **kwargs)
            if self._mm_is_bytes and getattr(self, "total", None):
                with state_lock:
                    state["tqdm_total"] += int(self.total)

        def update(self, n=1):
            res = super().update(n)
            if self._mm_is_bytes and n:
                self._mm_local_n += int(n)
                with state_lock:
                    state["tqdm_done"] += int(n)
                _emit_progress(force=False)
            return res

    poller = threading.Thread(target=_poll_disk, daemon=True)
    poller.start()
    _emit_progress(force=True, done_override=0, total_override=est_bytes, pct_override=0)
    try:
        dl_kwargs = {
            "repo_id": spec["repo_id"],
            "cache_dir": target_cache,
            "tqdm_class": _ProgressTqdm,
        }
        if spec.get("allow_patterns"):
            dl_kwargs["allow_patterns"] = spec["allow_patterns"]
        snap_path = snapshot_download(**dl_kwargs)
    except Exception as exc:
        print(f"ERROR: Failed downloading {spec['name']}: {exc}", flush=True)
        return 1
    finally:
        stop_poller.set()
        poller.join(timeout=1.5)

    marker_rel = os.path.join(*str(spec["marker"]).replace("\\", "/").split("/"))
    marker_path = os.path.join(snap_path, marker_rel)
    if not os.path.isfile(marker_path):
        print(f"ERROR: Download finished but expected file '{spec['marker']}' was missing.", flush=True)
        return 1

    if spec["repo_id"].lower() in _shared_repo_ids() and spec.get("allow_patterns"):
        final_bytes = _files_size_bytes(_matched_pattern_files(repo_dir, spec["allow_patterns"])) or est_bytes
    else:
        final_bytes = _dir_size_bytes(repo_dir) if os.path.isdir(repo_dir) else est_bytes
    _emit_progress(force=True, done_override=final_bytes, total_override=final_bytes, pct_override=100)
    if spec["kind"] in _SEP_KINDS:
        vocal_separator.clear_status_cache()
    print(f"Success! Downloaded {spec['name']} ({round(final_bytes / (1024 * 1024), 1)} MB).", flush=True)
    return 0


def _get_cpu_name():
    if sys.platform == "win32":
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
                val, _ = winreg.QueryValueEx(k, "ProcessorNameString")
                if val and str(val).strip():
                    return str(val).strip()
        except OSError:
            pass
    return platform.processor() or "Unknown CPU"


def _get_ram_info_gb():
    if sys.platform == "win32":
        try:
            class _MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]
            stat_obj = _MEMORYSTATUSEX()
            stat_obj.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat_obj)):
                return (
                    round(stat_obj.ullTotalPhys / (1024 ** 3), 1),
                    round(stat_obj.ullAvailPhys / (1024 ** 3), 1),
                )
        except (OSError, AttributeError, ValueError):
            pass
    return 0.0, 0.0


def detect_hardware_specs():
    """Probe CPU, RAM, NVIDIA GPU/VRAM, CUDA DLLs, CTranslate2 compute types, and HTDemucs."""
    cpu_cores = int(os.cpu_count() or 4)
    cpu_name = _get_cpu_name()
    ram_total_gb, ram_free_gb = _get_ram_info_gb()

    gpu_name = ""
    vram_total_gb = 0.0
    vram_free_gb = 0.0
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.free", "--format=csv,noheader,nounits"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=5,
            creationflags=engine_shared.SUBPROCESS_FLAGS,
        )
        if res.returncode == 0 and res.stdout.strip():
            first_line = res.stdout.strip().splitlines()[0]
            parts = [p.strip() for p in first_line.split(",")]
            if len(parts) >= 3:
                gpu_name = parts[0]
                vram_total_gb = round(float(parts[1]) / 1024.0, 1)
                vram_free_gb = round(float(parts[2]) / 1024.0, 1)
    except (OSError, subprocess.SubprocessError, ValueError):
        pass

    cuda_installed = bool(cuda_manager.is_cuda_installed())
    ct2_cuda_count = 0
    ct2_cuda_types = []
    try:
        engine_shared.inject_cuda_dlls()
        import ctranslate2
        ct2_cuda_count = int(ctranslate2.get_cuda_device_count())
        if ct2_cuda_count > 0:
            ct2_cuda_types = sorted(ctranslate2.get_supported_compute_types("cuda"))
    except (ImportError, OSError, RuntimeError, ValueError):
        pass

    ht_status = vocal_separator.get_status(force_refresh=False)
    return {
        "cpu_name": cpu_name,
        "cpu_cores": cpu_cores,
        "ram_total_gb": ram_total_gb,
        "ram_free_gb": ram_free_gb,
        "gpu_name": gpu_name,
        "vram_total_gb": vram_total_gb,
        "vram_free_gb": vram_free_gb,
        "cuda_installed": cuda_installed,
        "ct2_cuda_count": ct2_cuda_count,
        "ct2_cuda_types": ct2_cuda_types,
        "htdemucs_available": bool(ht_status.get("available")),
        "htdemucs_cuda": bool(ht_status.get("has_cuda")),
        "hf_xet_available": _is_hf_xet_available(),
    }


def recommend_settings_from_hardware(hw):
    """Return deterministic tuning recommendations from detected hardware specs."""
    hw = hw if isinstance(hw, dict) else {}
    vram = float(hw.get("vram_total_gb") or 0.0)
    ram = float(hw.get("ram_total_gb") or 0.0)
    cores = int(hw.get("cpu_cores") or 4)
    has_gpu = bool(hw.get("gpu_name"))
    cuda_ok = bool(hw.get("cuda_installed")) and (int(hw.get("ct2_cuda_count") or 0) > 0 or has_gpu)
    types = set(hw.get("ct2_cuda_types") or [])
    has_fp16 = (not types) or ("float16" in types)
    htdemucs_ok = bool(hw.get("htdemucs_available"))

    if cuda_ok and has_fp16 and vram >= 10.0:
        tier = "ultra"
        compute_type = "float16"
        batch_size = 16
        recommended = {
            "whisper_model": "large-v3",
            "vocal_separation": True,
            "vocal_only_mute": htdemucs_ok,
            "center_only_mute": False,
            "subtitle_express_mode": False,
            "speech_capture_mode": "balanced",
        }
        summary = (
            f"RTX/CUDA class GPU ({vram:.1f} GB VRAM) — ideal for full Whisper large-v3 "
            f"(float16, batch x16)" + (" + HTDemucs vocal-only muting." if htdemucs_ok else ".")
        )
    elif cuda_ok and has_fp16 and vram >= 6.0:
        tier = "high"
        compute_type = "float16"
        batch_size = 8
        recommended = {
            "whisper_model": "large-v3-turbo",
            "vocal_separation": True,
            "vocal_only_mute": htdemucs_ok,
            "center_only_mute": False,
            "subtitle_express_mode": False,
            "speech_capture_mode": "balanced",
        }
        summary = (
            f"CUDA GPU ({vram:.1f} GB VRAM) — Whisper large-v3-turbo (float16, batch x8) "
            f"gives the best speed/accuracy balance" + (" with HTDemucs." if htdemucs_ok else ".")
        )
    elif cuda_ok and (vram >= 3.5 or (not has_fp16 and has_gpu)):
        tier = "balanced"
        compute_type = "int8_float16" if (not types or "int8_float16" in types) else "float32"
        batch_size = 4
        w_model = "small.en" if vram < 4.5 else "medium.en"
        recommended = {
            "whisper_model": w_model,
            "vocal_separation": False,
            "vocal_only_mute": False,
            "center_only_mute": True,
            "subtitle_express_mode": True,
            "speech_capture_mode": "balanced",
        }
        summary = (
            f"Entry CUDA GPU ({vram:.1f} GB VRAM) — recommend {w_model} ({compute_type}, batch x4) "
            f"with Express Mode and Center-Only muting to stay snappy."
        )
    else:
        tier = "cpu_express"
        compute_type = "int8"
        batch_size = 1
        w_model = "small.en" if (cores >= 8 and ram >= 16.0) else "base.en"
        recommended = {
            "whisper_model": w_model,
            "vocal_separation": False,
            "vocal_only_mute": False,
            "center_only_mute": False,
            "subtitle_express_mode": True,
            "speech_capture_mode": "balanced",
        }
        summary = (
            f"CPU mode ({cores} threads, {ram:.1f} GB RAM) — recommend {w_model} (int8) "
            f"with Subtitle-Guided Express Mode enabled for fast runs."
        )

    return {
        "tier": tier,
        "compute_type": compute_type,
        "batch_size": batch_size,
        "recommended": recommended,
        "summary": summary,
    }


def _find_smallest_cached_whisper():
    order = ["base.en", "small.en", "medium.en", "distil-large-v3", "large-v3-turbo", "large-v3"]
    for name in order:
        resolved = engine_shared.resolve_whisper_model_path(name)
        if os.path.isdir(resolved) and os.path.isfile(os.path.join(resolved, "model.bin")):
            return name, resolved
    return None, None


def run_benchmark_worker():
    """Run a ~5-15s hardware + pipeline micro-benchmark and emit [BENCHMARK_JSON]."""
    import numpy as np

    print("[PROGRESS] 10", flush=True)
    print("Auto-Tune: detecting CPU, RAM, GPU, and runtimes...", flush=True)
    hw = detect_hardware_specs()
    rec = recommend_settings_from_hardware(hw)
    print("[PROGRESS] 25", flush=True)

    # 1. NumPy STFT micro-benchmark (30s of 16 kHz audio)
    stft_realtime_x = 0.0
    try:
        sr = 16000
        dur_s = 30.0
        sig = np.random.default_rng(42).standard_normal(int(sr * dur_s)).astype(np.float32)
        t0 = time.perf_counter()
        n_fft, hop = 400, 160
        for off in range(0, len(sig) - n_fft, hop * 64):
            seg = sig[off : off + hop * 64]
            if len(seg) < n_fft:
                break
            np.fft.rfft(seg[: (len(seg) // n_fft) * n_fft].reshape(-1, n_fft), axis=-1)
        dt = max(1e-4, time.perf_counter() - t0)
        stft_realtime_x = round(dur_s / dt, 1)
    except Exception as exc:
        print(f"DEBUG: STFT benchmark skipped: {exc}", flush=True)
    print("[PROGRESS] 45", flush=True)

    # 2. FFmpeg encode throughput micro-benchmark (10s lavfi sine -> AAC null)
    ffmpeg_realtime_x = 0.0
    try:
        ffmpeg_exe = engine_shared.resolve_ffmpeg()
        t0 = time.perf_counter()
        subprocess.run(
            [
                ffmpeg_exe, "-y", "-v", "error",
                "-f", "lavfi", "-i", "sine=f=440:d=10",
                "-c:a", "aac", "-f", "null", "-",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=20,
            creationflags=engine_shared.SUBPROCESS_FLAGS,
        )
        dt = max(1e-4, time.perf_counter() - t0)
        ffmpeg_realtime_x = round(10.0 / dt, 1)
    except Exception as exc:
        print(f"DEBUG: FFmpeg benchmark skipped: {exc}", flush=True)
    print("[PROGRESS] 65", flush=True)

    # 3. Real faster_whisper timing using smallest already-cached local model (never downloads)
    benchmark_model = ""
    whisper_realtime_x = 0.0
    est_2hr_movie_min = 0.0
    note = ""
    cached_name, _ = _find_smallest_cached_whisper()
    if cached_name:
        tmp_dir = tempfile.mkdtemp(prefix="mm_bench_")
        try:
            print(f"Auto-Tune: benchmarking cached Whisper '{cached_name}' on 15s clip...", flush=True)
            sr = 16000
            dur_s = 15.0
            t_arr = np.linspace(0, dur_s, int(sr * dur_s), endpoint=False, dtype=np.float32)
            # Gentle harmonic tone simulating voiced frames
            wav_sig = (0.15 * np.sin(2 * np.pi * 220 * t_arr) + 0.08 * np.sin(2 * np.pi * 440 * t_arr))
            wav_i16 = np.clip(wav_sig * 32767.0, -32768, 32767).astype(np.int16)
            bench_wav = os.path.join(tmp_dir, "bench_15s.wav")
            with wave.open(bench_wav, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sr)
                wf.writeframes(wav_i16.tobytes())

            dev = "cuda" if (hw["cuda_installed"] and hw["ct2_cuda_count"] > 0) else "cpu"
            model, actual_dev, _ = engine_shared.create_whisper_model(cached_name, device=dev)
            t0 = time.perf_counter()
            segs, _ = model.transcribe(bench_wav, beam_size=1, vad_filter=False, language="en")
            list(segs)
            dt = max(1e-3, time.perf_counter() - t0)
            whisper_realtime_x = round(dur_s / dt, 1)
            benchmark_model = f"{cached_name} ({actual_dev.upper()})"
            if whisper_realtime_x > 0:
                est_2hr_movie_min = round((7200.0 / whisper_realtime_x) / 60.0, 1)
            if actual_dev != "cuda":
                del model
        except Exception as exc:
            note = f"Live Whisper timing skipped ({exc})."
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)
    else:
        note = "No cached Whisper model found yet — download a model to include live transcription timing."

    result = {
        "hardware": hw,
        "stft_realtime_x": stft_realtime_x,
        "ffmpeg_realtime_x": ffmpeg_realtime_x,
        "benchmark_model": benchmark_model,
        "whisper_realtime_x": whisper_realtime_x,
        "est_2hr_movie_min": est_2hr_movie_min,
        "note": note,
        **rec,
    }
    print(f"[BENCHMARK_JSON] {json.dumps(result)}", flush=True)
    print("[PROGRESS] 100", flush=True)
    print(f"Auto-Tune complete: tier={rec['tier']}, recommended={rec['recommended']['whisper_model']}.", flush=True)
    return 0
