"""Unified pure-PyTorch multi-engine audio source separation package.

Exposes a single interface across all 5 supported engines:
  - htdemucs          (Meta HTDemucs / HTDemucs-ft 4-stem)
  - bandit_dnr        (Cinema DnR Bandit-64 3-stem: dialogue / fx / music)
  - dbs_tiger_dnr     (Cinema DnR DBS-TIGER 3-stem: music / sfx / speech)
  - bs_roformer       (BS-RoFormer Vocals viperx)
  - mel_band_roformer (Mel-Band RoFormer Vocals viperx)
"""

from __future__ import annotations

import os
from typing import List, Optional, Tuple

import numpy as np
import torch


class HTDemucsSeparator:
    """Wrapper giving HTDemucs / HTDemucs-ft the unified separator interface."""

    engine_id = "htdemucs"
    display_name = "HTDemucs (4-Stem)"

    def __init__(self, model: torch.nn.Module, device: torch.device):
        self.model = model.to(device).eval()
        self.device = device
        self.sample_rate = int(getattr(model, "samplerate", 44100))
        self.segment_samples = int(round(float(getattr(model, "segment", 7.8)) * self.sample_rate))
        sources = list(getattr(model, "sources", ["drums", "bass", "other", "vocals"]))
        self._v_idx = sources.index("vocals")
        self._non_v_idxs = [i for i in range(len(sources)) if i != self._v_idx]

    @classmethod
    def from_checkpoint(
        cls,
        model_path: Optional[str] = None,
        repo_fallback: str = "htdemucs",
        device: Optional[torch.device] = None,
        cache_dir: Optional[str] = None,
    ) -> "HTDemucsSeparator":
        from demucs.hf import get_hf_model, load_safetensors_model

        if cache_dir and os.path.isdir(cache_dir):
            os.environ["HUGGINGFACE_HUB_CACHE"] = cache_dir
            os.environ["HF_HOME"] = (
                os.path.dirname(cache_dir)
                if os.path.basename(cache_dir).lower() == "hub"
                else cache_dir
            )
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        if model_path and os.path.isfile(model_path):
            print(f"Loading HTDemucs checkpoint: {os.path.basename(model_path)} on {str(device).upper()}...", flush=True)
            model = load_safetensors_model(model_path)
        else:
            print(f"Loading HTDemucs ({repo_fallback}) via HuggingFace Hub on {str(device).upper()}...", flush=True)
            bag = get_hf_model(repo_fallback)
            model = bag.models[0] if hasattr(bag, "models") and bag.models else bag

        return cls(model, device)

    def separate_batch(self, chunks_list: List[np.ndarray], use_fp16: bool = True) -> List[Tuple[np.ndarray, np.ndarray]]:
        n = len(chunks_list)
        if n == 0:
            return []
        seg_len = chunks_list[0].shape[-1]
        results: List[Tuple[np.ndarray, np.ndarray] | None] = [None] * n
        active_indices = []
        active_tensors = []
        active_stats = []

        for i, ch in enumerate(chunks_list):
            ref = ch.mean(axis=0)
            std = float(ref.std())
            if std < 1e-6:
                z = np.zeros((2, seg_len), dtype=np.float32)
                results[i] = (z, z.copy())
            else:
                mean = float(ref.mean())
                active_indices.append(i)
                active_tensors.append((ch - mean) / (std + 1e-8))
                active_stats.append((mean, std + 1e-8))

        if not active_indices:
            return results  # type: ignore[return-value]

        batch_np = np.stack(active_tensors, axis=0)
        batch_t = torch.from_numpy(batch_np).to(self.device, non_blocking=True)

        with torch.inference_mode():
            if self.device.type == "cuda" and use_fp16:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    out_t = self.model(batch_t)
            else:
                out_t = self.model(batch_t)
            out_np = out_t.float().cpu().numpy()

        for b_idx, orig_idx in enumerate(active_indices):
            mean, std = active_stats[b_idx]
            stems = out_np[b_idx] * std + mean
            vocals = stems[self._v_idx].astype(np.float32, copy=False)
            accomp = stems[self._non_v_idxs].sum(axis=0).astype(np.float32, copy=False)
            results[orig_idx] = (vocals, accomp)

        return results  # type: ignore[return-value]


def load_separator(
    engine_id: str = "htdemucs",
    model_path: Optional[str] = None,
    config_path: Optional[str] = None,
    device: str = "auto",
    cache_dir: Optional[str] = None,
):
    """Instantiate the requested separation engine inside the current PyTorch runtime."""
    eid = (engine_id or "htdemucs").strip().lower()
    if device == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(device)

    if eid == "dbs_tiger_dnr":
        from .dbs_tiger_dnr import DBSTigerDnRSeparator

        if not model_path or not os.path.isfile(model_path):
            raise FileNotFoundError(f"DBS-TIGER DnR checkpoint not found: {model_path}")
        print(f"Loading Cinema DnR (DBS-TIGER): {os.path.basename(model_path)} on {str(dev).upper()}...", flush=True)
        return DBSTigerDnRSeparator.from_checkpoint(model_path, config_path=config_path, device=dev)

    if eid == "bandit_dnr":
        from .bandit_dnr import BanditDnRSeparator

        if not model_path or not os.path.isfile(model_path):
            raise FileNotFoundError(f"Bandit-64 DnR checkpoint not found: {model_path}")
        print(f"Loading Cinema DnR (Bandit-64): {os.path.basename(model_path)} on {str(dev).upper()}...", flush=True)
        return BanditDnRSeparator.from_checkpoint(model_path, config_path=config_path, device=dev)

    if eid in ("bs_roformer", "mel_band_roformer"):
        from .roformer import RoFormerSeparator

        if not model_path or not os.path.isfile(model_path):
            raise FileNotFoundError(f"{eid} checkpoint not found: {model_path}")
        print(f"Loading {eid}: {os.path.basename(model_path)} on {str(dev).upper()}...", flush=True)
        return RoFormerSeparator.from_checkpoint(eid, model_path, config_path=config_path, device=dev)

    return HTDemucsSeparator.from_checkpoint(
        model_path=model_path,
        repo_fallback="htdemucs",
        device=dev,
        cache_dir=cache_dir,
    )
