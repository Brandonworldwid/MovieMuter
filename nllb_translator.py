"""Offline NLLB-200 (CTranslate2 INT8) translator for Voice-Clone Dubbing.

Uses `ctranslate2.Translator` + `tokenizers.Tokenizer` directly (zero PyTorch or
`transformers` dependency) so it runs inside `transcribe_worker.exe` and dev `.venv`.
"""

from __future__ import annotations

import glob
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Callable

import engine_shared

NLLB_REPO_ID = "JustFrederik/nllb-200-distilled-600M-ct2-int8"
NLLB_REPO_FOLDER = "models--JustFrederik--nllb-200-distilled-600M-ct2-int8"

# All 23 Chatterbox Multilingual languages mapped to (name, iso639_2, flores200).
CHATTERBOX_LANGUAGES: tuple[dict[str, str], ...] = (
    {"code": "en", "name": "English", "iso3": "eng", "flores": "eng_Latn"},
    {"code": "es", "name": "Spanish", "iso3": "spa", "flores": "spa_Latn"},
    {"code": "fr", "name": "French", "iso3": "fra", "flores": "fra_Latn"},
    {"code": "de", "name": "German", "iso3": "deu", "flores": "deu_Latn"},
    {"code": "it", "name": "Italian", "iso3": "ita", "flores": "ita_Latn"},
    {"code": "pt", "name": "Portuguese", "iso3": "por", "flores": "por_Latn"},
    {"code": "nl", "name": "Dutch", "iso3": "nld", "flores": "nld_Latn"},
    {"code": "pl", "name": "Polish", "iso3": "pol", "flores": "pol_Latn"},
    {"code": "ru", "name": "Russian", "iso3": "rus", "flores": "rus_Cyrl"},
    {"code": "tr", "name": "Turkish", "iso3": "tur", "flores": "tur_Latn"},
    {"code": "ar", "name": "Arabic", "iso3": "ara", "flores": "arb_Arab"},
    {"code": "hi", "name": "Hindi", "iso3": "hin", "flores": "hin_Deva"},
    {"code": "ja", "name": "Japanese", "iso3": "jpn", "flores": "jpn_Jpan"},
    {"code": "ko", "name": "Korean", "iso3": "kor", "flores": "kor_Hang"},
    {"code": "zh", "name": "Chinese (Simplified)", "iso3": "zho", "flores": "zho_Hans"},
    {"code": "da", "name": "Danish", "iso3": "dan", "flores": "dan_Latn"},
    {"code": "el", "name": "Greek", "iso3": "ell", "flores": "ell_Grek"},
    {"code": "fi", "name": "Finnish", "iso3": "fin", "flores": "fin_Latn"},
    {"code": "he", "name": "Hebrew", "iso3": "heb", "flores": "heb_Hebr"},
    {"code": "ms", "name": "Malay", "iso3": "msa", "flores": "zsm_Latn"},
    {"code": "no", "name": "Norwegian", "iso3": "nor", "flores": "nob_Latn"},
    {"code": "sv", "name": "Swedish", "iso3": "swe", "flores": "swe_Latn"},
    {"code": "sw", "name": "Swahili", "iso3": "swa", "flores": "swh_Latn"},
)

_LANG_BY_CODE = {item["code"]: item for item in CHATTERBOX_LANGUAGES}


def get_language_info(code: str | None) -> dict[str, str] | None:
    """Return metadata dict for a 2-letter Chatterbox ISO code."""
    key = (code or "").strip().lower().split("-")[0].split("_")[0]
    if key == "nb":
        key = "no"
    return dict(_LANG_BY_CODE[key]) if key in _LANG_BY_CODE else None


def iso_to_flores(iso_code: str | None) -> str | None:
    """Map a 2-letter ISO code (or FLORES tag) to an NLLB FLORES-200 tag."""
    raw = (iso_code or "").strip()
    if "_" in raw and len(raw) == 8:
        return raw
    info = get_language_info(raw)
    return info["flores"] if info else None


def _ct2_available() -> bool:
    if importlib.util.find_spec("ctranslate2") is not None and importlib.util.find_spec("tokenizers") is not None:
        return True
    if getattr(sys, "frozen", False):
        w = os.path.join(os.path.dirname(sys.executable), "transcribe_worker.exe")
        return os.path.isfile(w)
    return False


def find_nllb_model() -> dict[str, Any]:
    """Locate a cached NLLB-200 CT2 INT8 snapshot containing model.bin + tokenizer.json."""
    for d in engine_shared.get_whisper_cache_search_dirs():
        if not d:
            continue
        pat = os.path.join(d, NLLB_REPO_FOLDER, "snapshots", "*", "model.bin")
        for model_bin in sorted(glob.glob(pat)):
            snap_dir = os.path.dirname(model_bin)
            if os.path.isfile(os.path.join(snap_dir, "tokenizer.json")):
                return {"available": True, "model_dir": snap_dir}
    return {"available": False, "model_dir": None}


def get_status() -> dict[str, Any]:
    """Return readiness dict for offline NLLB-200 translation."""
    info = find_nllb_model()
    ct2_ok = _ct2_available()
    return {
        "available": bool(ct2_ok and info["available"]),
        "ct2_ready": ct2_ok,
        "model_installed": bool(info["available"]),
        "model_dir": info.get("model_dir") or "",
        "model_id": "nllb_200_600m_ct2",
        "repo_id": NLLB_REPO_ID,
    }


def _run_batch_inprocess(
    lines: list[str],
    src_flores: str,
    tgt_flores: str,
    model_dir: str,
    device: str = "auto",
    batch_size: int = 16,
    on_progress: Callable[[int, int], None] | None = None,
) -> list[str]:
    import ctranslate2
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))
    use_cuda = False
    if device == "cuda":
        use_cuda = True
    elif device == "auto":
        try:
            use_cuda = ctranslate2.get_cuda_device_count() > 0
        except RuntimeError:
            use_cuda = False

    dev = "cuda" if use_cuda else "cpu"
    ctype = "int8_float16" if use_cuda else "int8"
    translator = ctranslate2.Translator(model_dir, device=dev, compute_type=ctype)

    outputs = [""] * len(lines)
    non_empty = [(i, str(txt or "").strip()) for i, txt in enumerate(lines) if str(txt or "").strip()]
    total = len(non_empty)
    step = max(1, int(batch_size))

    for start in range(0, total, step):
        if engine_shared.is_cancelled():
            raise RuntimeError("Translation cancelled by user.")
        chunk = non_empty[start : start + step]
        src_batch = [[src_flores, *tok.encode(text, add_special_tokens=False).tokens, "</s>"] for _, text in chunk]
        tgt_prefixes = [[tgt_flores] for _ in chunk]
        results = translator.translate_batch(
            src_batch,
            target_prefix=tgt_prefixes,
            beam_size=4,
            max_decoding_length=256,
            repetition_penalty=1.15,
        )
        for (orig_idx, _), res in zip(chunk, results):
            hyps = list(res.hypotheses[0]) if res.hypotheses else []
            if hyps and hyps[0] == tgt_flores:
                hyps = hyps[1:]
            if hyps and hyps[-1] == "</s>":
                hyps = hyps[:-1]
            ids = [tid for t in hyps if (tid := tok.token_to_id(t)) is not None]
            outputs[orig_idx] = tok.decode(ids, skip_special_tokens=True).strip()
        if on_progress is not None:
            on_progress(min(total, start + len(chunk)), total)
    return outputs


def translate_lines(
    lines: list[str],
    src_lang: str,
    tgt_lang: str,
    *,
    model_dir: str | None = None,
    device: str = "auto",
    batch_size: int = 16,
    on_progress: Callable[[int, int], None] | None = None,
) -> list[str]:
    """Translate text lines offline using NLLB-200 CT2 INT8 (preserves empty lines)."""
    if not lines:
        return []
    src_f = iso_to_flores(src_lang)
    tgt_f = iso_to_flores(tgt_lang)
    if not src_f or not tgt_f:
        raise ValueError(f"Unsupported NLLB language pair: {src_lang!r} -> {tgt_lang!r}")
    if src_f == tgt_f:
        return [str(x or "") for x in lines]

    resolved_dir = model_dir or (find_nllb_model().get("model_dir") or "")
    if not resolved_dir or not os.path.isfile(os.path.join(resolved_dir, "model.bin")):
        raise FileNotFoundError(
            "NLLB-200 offline translator is not downloaded yet. "
            "Download it in Settings → AI & Runtimes."
        )

    if importlib.util.find_spec("ctranslate2") is not None and importlib.util.find_spec("tokenizers") is not None:
        return _run_batch_inprocess(lines, src_f, tgt_f, resolved_dir, device, batch_size, on_progress)

    # Frozen gui_muter.exe delegates to transcribe_worker.exe which bundles ctranslate2.
    worker_exe = os.path.join(os.path.dirname(sys.executable), "transcribe_worker.exe")
    if not getattr(sys, "frozen", False) or not os.path.isfile(worker_exe):
        raise RuntimeError("CTranslate2 translation runtime not found.")

    work_dir = tempfile.mkdtemp(prefix="mm_nllb_")
    try:
        job_path = os.path.join(work_dir, "nllb_job.json")
        out_path = os.path.join(work_dir, "nllb_out.json")
        with open(job_path, "w", encoding="utf-8") as f:
            json.dump({
                "lines": lines,
                "src_lang": src_f,
                "tgt_lang": tgt_f,
                "model_dir": resolved_dir,
                "device": device,
                "batch_size": batch_size,
                "output_json": out_path,
            }, f)
        proc = subprocess.Popen(
            [worker_exe, "--translate-nllb", job_path],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=engine_shared.SUBPROCESS_FLAGS,
        )
        engine_shared.register_active_process(proc)
        try:
            if proc.stdout is not None:
                for line in proc.stdout:
                    print(line, end="", flush=True)
            rc = proc.wait()
        finally:
            engine_shared.clear_active_process(proc)
        if rc != 0 or not os.path.isfile(out_path):
            raise RuntimeError(f"NLLB translation worker failed (exit {rc}).")
        with open(out_path, "r", encoding="utf-8") as f:
            return list(json.load(f).get("translations") or [])
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def run_cli_worker(job_json_path: str) -> int:
    """CLI entrypoint called by `transcribe_worker.exe --translate-nllb <job.json>`."""
    with open(job_json_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    lines = list(cfg.get("lines") or [])
    out_path = cfg["output_json"]

    def _prog(done: int, total: int) -> None:
        if total > 0:
            print(f"[PROGRESS] {int((done / float(total)) * 100)}", flush=True)

    translated = _run_batch_inprocess(
        lines,
        str(cfg["src_lang"]),
        str(cfg["tgt_lang"]),
        str(cfg["model_dir"]),
        device=str(cfg.get("device") or "auto"),
        batch_size=int(cfg.get("batch_size") or 16),
        on_progress=_prog,
    )
    tmp_out = out_path + ".tmp"
    with open(tmp_out, "w", encoding="utf-8") as f:
        json.dump({"translations": translated}, f)
    os.replace(tmp_out, out_path)
    return 0
