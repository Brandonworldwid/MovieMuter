"""Self-contained Bandit-64 (DnR) 3-stem cinematic separator.

Apache-2.0 port from kwatcharasupat/bandit (bandit-ojsp2023-musical64) and
bandit-v2 modules, with pure-NumPy musical 64-band filterbank (zero librosa/spafe).
Separates 44.1 kHz audio into dialogue ('dx'), effects ('fx'), and music ('mx').
"""

from __future__ import annotations

import json
import os
from typing import Dict, List, Mapping, Optional, Tuple

import numpy as np
import torch
import torchaudio as ta
from torch import nn
from torch.nn.modules import activation, rnn
from torch.nn.utils.parametrizations import weight_norm


def _hz_to_midi(freqs: float | np.ndarray) -> np.ndarray:
    return 12.0 * (np.log2(np.asanyarray(freqs, dtype=np.float64)) - np.log2(440.0)) + 69.0


def _midi_to_hz(midi: float | np.ndarray) -> np.ndarray:
    return 440.0 * (2.0 ** ((np.asanyarray(midi, dtype=np.float64) - 69.0) / 12.0))


def _musical_filterbank(n_bands: int, fs: int, n_freqs: int) -> Tuple[List[Tuple[int, int]], List[torch.Tensor]]:
    """Exact pure-NumPy match for Bandit's MusicalBandsplitSpecification."""
    nfft = 2 * (n_freqs - 1)
    df = fs / float(nfft)
    f_max = fs / 2.0
    f_min = fs / float(nfft)

    n_octaves = np.log2(f_max / f_min)
    n_octaves_per_band = n_octaves / float(n_bands)
    bandwidth_mult = np.power(2.0, n_octaves_per_band)

    low_midi = max(0.0, float(_hz_to_midi(f_min)))
    high_midi = float(_hz_to_midi(f_max))
    midi_points = np.linspace(low_midi, high_midi, n_bands)
    hz_pts = _midi_to_hz(midi_points)

    low_pts = hz_pts / bandwidth_mult
    high_pts = hz_pts * bandwidth_mult
    low_bins = np.floor(low_pts / df).astype(int)
    high_bins = np.ceil(high_pts / df).astype(int)

    fb = np.zeros((n_bands, n_freqs), dtype=np.float64)
    for i in range(n_bands):
        lo = max(0, int(low_bins[i]))
        hi = min(n_freqs - 1, int(high_bins[i]))
        fb[i, lo : hi + 1] = 1.0
    if low_bins[0] > 0:
        fb[0, : int(low_bins[0])] = 1.0
    if high_bins[-1] + 1 < n_freqs:
        fb[-1, int(high_bins[-1]) + 1 :] = 1.0

    weight_per_bin = np.sum(fb, axis=0, keepdims=True)
    norm_fb = np.divide(fb, np.maximum(weight_per_bin, 1e-12))

    band_specs: List[Tuple[int, int]] = []
    freq_weights: List[torch.Tensor] = []
    for i in range(n_bands):
        nz = np.nonzero(fb[i, :])[0]
        if nz.size == 0:
            continue
        start_idx = int(nz[0])
        end_idx = int(nz[-1]) + 1
        band_specs.append((start_idx, end_idx))
        # Preserve float64 dtype to match safetensors checkpoint buffers.
        freq_weights.append(torch.from_numpy(norm_fb[i, start_idx:end_idx].copy()))
    return band_specs, freq_weights


def _maybe_weight_norm(layer: nn.Module, use_wn: bool) -> nn.Module:
    return weight_norm(layer) if use_wn else layer


class NormFC(nn.Module):
    def __init__(self, emb_dim: int, bandwidth: int, in_channels: int = 1, use_weight_norm: bool = True):
        super().__init__()
        fc_in = in_channels * bandwidth * 2
        self.combined = nn.Sequential(
            nn.LayerNorm(fc_in),
            _maybe_weight_norm(nn.Linear(fc_in, emb_dim), use_weight_norm),
        )

    def forward(self, xb: torch.Tensor) -> torch.Tensor:
        return self.combined(xb)


class BandSplitModule(nn.Module):
    def __init__(
        self,
        band_specs: List[Tuple[int, int]],
        emb_dim: int,
        in_channels: int = 1,
        use_weight_norm: bool = True,
    ):
        super().__init__()
        self.band_specs = band_specs
        self.n_bands = len(band_specs)
        self.emb_dim = emb_dim
        self.norm_fc_modules = nn.ModuleList([
            NormFC(emb_dim=emb_dim, bandwidth=(e - s), in_channels=in_channels, use_weight_norm=use_weight_norm)
            for s, e in band_specs
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: complex spectrogram (batch, in_chan, n_freq, n_time)
        batch, _in_chan, _n_freq, n_time = x.shape
        z = torch.zeros((batch, self.n_bands, n_time, self.emb_dim), device=x.device, dtype=torch.float32)
        xp = torch.permute(x, (0, 3, 1, 2)).contiguous()  # (B, T, C, F)
        for i, nfm in enumerate(self.norm_fc_modules):
            fstart, fend = self.band_specs[i]
            xb = torch.view_as_real(xp[:, :, :, fstart:fend]).reshape(batch, n_time, -1)
            z[:, i, :, :] = nfm(xb)
        return z


class ResidualRNN(nn.Module):
    def __init__(
        self,
        emb_dim: int = 128,
        rnn_dim: int = 256,
        bidirectional: bool = True,
        rnn_type: str = "GRU",
        use_weight_norm: bool = True,
    ):
        super().__init__()
        self.norm = nn.LayerNorm(emb_dim)
        self.rnn = rnn.__dict__[rnn_type](
            input_size=emb_dim,
            hidden_size=rnn_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=bidirectional,
        )
        self.fc = _maybe_weight_norm(
            nn.Linear(rnn_dim * (2 if bidirectional else 1), emb_dim),
            use_weight_norm,
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        z0 = z
        z = self.norm(z)
        batch, n_uncrossed, n_across, emb_dim = z.shape
        z = z.reshape(batch * n_uncrossed, n_across, emb_dim).contiguous()
        z = self.rnn(z)[0]
        z = z.reshape(batch, n_uncrossed, n_across, -1)
        return self.fc(z) + z0


class Transpose(nn.Module):
    def __init__(self, dim0: int = 1, dim1: int = 2):
        super().__init__()
        self.dim0 = dim0
        self.dim1 = dim1

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return z.transpose(self.dim0, self.dim1)


class SeqBandModellingModule(nn.Module):
    def __init__(
        self,
        n_modules: int = 8,
        emb_dim: int = 128,
        rnn_dim: int = 256,
        bidirectional: bool = True,
        rnn_type: str = "GRU",
        use_weight_norm: bool = True,
    ):
        super().__init__()
        self.n_modules = n_modules
        layers: List[nn.Module] = []
        for _ in range(2 * n_modules):
            layers.append(
                ResidualRNN(
                    emb_dim=emb_dim,
                    rnn_dim=rnn_dim,
                    bidirectional=bidirectional,
                    rnn_type=rnn_type,
                    use_weight_norm=use_weight_norm,
                )
            )
            layers.append(Transpose(1, 2))
        self.seqband = nn.Sequential(*layers)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.seqband(z)


class NormMLP(nn.Module):
    def __init__(
        self,
        emb_dim: int,
        mlp_dim: int,
        bandwidth: int,
        in_channels: int = 1,
        hidden_activation: str = "Tanh",
        complex_mask: bool = True,
        use_weight_norm: bool = True,
    ):
        super().__init__()
        self.bandwidth = bandwidth
        self.in_channels = in_channels
        self.complex_mask = complex_mask
        self.reim = 2 if complex_mask else 1
        act_cls = getattr(activation, hidden_activation)
        self.combined = nn.Sequential(
            nn.LayerNorm(emb_dim),
            nn.Sequential(
                _maybe_weight_norm(nn.Linear(emb_dim, mlp_dim), use_weight_norm),
                act_cls(),
            ),
            nn.Sequential(
                _maybe_weight_norm(nn.Linear(mlp_dim, bandwidth * in_channels * self.reim * 2), use_weight_norm),
                nn.GLU(dim=-1),
            ),
        )

    def forward(self, qb: torch.Tensor) -> torch.Tensor:
        mb = self.combined(qb)
        batch, n_time, _ = mb.shape
        if self.complex_mask:
            mb = mb.reshape(batch, n_time, self.in_channels, self.bandwidth, self.reim).contiguous()
            mb = torch.view_as_complex(mb.float())
        else:
            mb = mb.reshape(batch, n_time, self.in_channels, self.bandwidth)
        return torch.permute(mb, (0, 2, 3, 1))


class OverlappingMaskEstimationModule(nn.Module):
    def __init__(
        self,
        in_channels: int,
        band_specs: List[Tuple[int, int]],
        freq_weights: List[torch.Tensor],
        n_freq: int,
        emb_dim: int,
        mlp_dim: int,
        hidden_activation: str = "Tanh",
        complex_mask: bool = True,
        use_freq_weights: bool = True,
        use_weight_norm: bool = True,
    ):
        super().__init__()
        self.n_freq = n_freq
        self.band_specs = band_specs
        self.in_channels = in_channels
        self.use_freq_weights = use_freq_weights and freq_weights is not None
        self.norm_mlp = nn.ModuleList([
            NormMLP(
                emb_dim=emb_dim,
                mlp_dim=mlp_dim,
                bandwidth=(e - s),
                in_channels=in_channels,
                hidden_activation=hidden_activation,
                complex_mask=complex_mask,
                use_weight_norm=use_weight_norm,
            )
            for s, e in band_specs
        ])
        if self.use_freq_weights:
            for i, fw in enumerate(freq_weights):
                self.register_buffer(f"freq_weights/{i}", fw)

    def forward(self, q: torch.Tensor) -> torch.Tensor:
        batch, n_bands, n_time, _emb_dim = q.shape
        masks = torch.zeros((batch, self.in_channels, self.n_freq, n_time), device=q.device, dtype=torch.complex64)
        for im in range(n_bands):
            fstart, fend = self.band_specs[im]
            mask = self.norm_mlp[im](q[:, im, :, :])
            if self.use_freq_weights:
                fw = self.get_buffer(f"freq_weights/{im}").to(dtype=mask.real.dtype)[:, None]
                mask = mask * fw
            masks[:, :, fstart:fend, :] += mask
        return masks


class BanditDnR(nn.Module):
    """Bandit-64 (musical64) 3-stem cinematic separator matching kwatcharasupat/bandit-ojsp2023-musical64."""

    def __init__(
        self,
        in_channels: int = 1,
        stems: Tuple[str, ...] = ("dx", "fx", "mx"),
        n_bands: int = 64,
        fs: int = 44100,
        n_sqm_modules: int = 8,
        emb_dim: int = 128,
        rnn_dim: int = 256,
        bidirectional: bool = True,
        rnn_type: str = "GRU",
        mlp_dim: int = 512,
        hidden_activation: str = "Tanh",
        complex_mask: bool = True,
        n_fft: int = 2048,
        win_length: int = 2048,
        hop_length: int = 512,
        center: bool = True,
        normalized: bool = True,
        pad_mode: str = "constant",
        onesided: bool = True,
        use_weight_norm: bool = True,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.stems = list(stems)
        self.fs = int(fs)
        self.n_fft = int(n_fft)
        n_freq = self.n_fft // 2 + 1

        self.stft = ta.transforms.Spectrogram(
            n_fft=n_fft,
            win_length=win_length,
            hop_length=hop_length,
            pad_mode=pad_mode,
            pad=0,
            window_fn=torch.hann_window,
            power=None,
            normalized=normalized,
            center=center,
            onesided=onesided,
        )
        self.istft = ta.transforms.InverseSpectrogram(
            n_fft=n_fft,
            win_length=win_length,
            hop_length=hop_length,
            pad_mode=pad_mode,
            pad=0,
            window_fn=torch.hann_window,
            normalized=normalized,
            center=center,
            onesided=onesided,
        )

        band_specs, freq_weights = _musical_filterbank(n_bands=n_bands, fs=fs, n_freqs=n_freq)
        self.band_split = BandSplitModule(
            band_specs=band_specs,
            emb_dim=emb_dim,
            in_channels=in_channels,
            use_weight_norm=use_weight_norm,
        )
        self.tf_model = SeqBandModellingModule(
            n_modules=n_sqm_modules,
            emb_dim=emb_dim,
            rnn_dim=rnn_dim,
            bidirectional=bidirectional,
            rnn_type=rnn_type,
            use_weight_norm=use_weight_norm,
        )
        self.mask_estim = nn.ModuleDict({
            stem: OverlappingMaskEstimationModule(
                in_channels=in_channels,
                band_specs=band_specs,
                freq_weights=freq_weights,
                n_freq=n_freq,
                emb_dim=emb_dim,
                mlp_dim=mlp_dim,
                hidden_activation=hidden_activation,
                complex_mask=complex_mask,
                use_freq_weights=True,
                use_weight_norm=use_weight_norm,
            )
            for stem in self.stems
        })

    def forward(self, mixture: torch.Tensor) -> Dict[str, torch.Tensor]:
        # mixture: (B, 1, T)
        if mixture.ndim == 2:
            mixture = mixture.unsqueeze(1)
        length = mixture.shape[-1]
        with torch.amp.autocast("cuda", enabled=False):
            x = self.stft(mixture.float())
            z = self.band_split(x)
            q = self.tf_model(z)
            out: Dict[str, torch.Tensor] = {}
            for stem, mem in self.mask_estim.items():
                m = mem(q)
                s = x * m.to(dtype=x.dtype)
                out[stem] = self.istft(s, length)
        return out


def build_bandit_model(config: Mapping[str, object] | None = None, state_keys: set[str] | None = None) -> BanditDnR:
    cfg = dict(config or {})
    stems = ("dx", "fx", "mx")
    use_wn = True
    if state_keys:
        if any(k.startswith("mask_estim.speech.") for k in state_keys):
            stems = ("speech", "music", "effects")
        use_wn = any("parametrizations.weight.original0" in k for k in state_keys)
    elif "stems" in cfg and isinstance(cfg["stems"], (list, tuple)):
        stems = tuple(str(s) for s in cfg["stems"])

    return BanditDnR(
        in_channels=int(cfg.get("in_channels", cfg.get("in_channel", 1))),
        stems=stems,
        n_bands=int(cfg.get("n_bands", cfg.get("n_band", 64))),
        fs=int(cfg.get("fs", 44100)),
        n_sqm_modules=int(cfg.get("n_sqm_modules", 8)),
        emb_dim=int(cfg.get("emb_dim", 128)),
        rnn_dim=int(cfg.get("rnn_dim", 256)),
        bidirectional=bool(cfg.get("bidirectional", True)),
        rnn_type=str(cfg.get("rnn_type", "GRU")),
        mlp_dim=int(cfg.get("mlp_dim", 512)),
        hidden_activation=str(cfg.get("hidden_activation", "Tanh")),
        complex_mask=bool(cfg.get("complex_mask", True)),
        n_fft=int(cfg.get("n_fft", 2048)),
        win_length=int(cfg.get("win_length", 2048)),
        hop_length=int(cfg.get("hop_length", 512)),
        center=bool(cfg.get("center", True)),
        normalized=bool(cfg.get("normalized", True)),
        pad_mode=str(cfg.get("pad_mode", "constant")),
        onesided=bool(cfg.get("onesided", True)),
        use_weight_norm=use_wn,
    )


class BanditDnRSeparator:
    """Unified separator wrapper for Bandit-64 DnR (dialogue as vocals, music+sfx as accomp)."""

    engine_id = "bandit_dnr"
    display_name = "Cinema DnR (Bandit-64)"

    def __init__(self, model: BanditDnR, device: torch.device):
        self.model = model.to(device).eval()
        self.device = device
        self.sample_rate = int(model.fs)
        self.segment_samples = int(6 * self.sample_rate)  # 264600 (6.0s)
        stems = set(model.stems)
        self._dx_key = "dx" if "dx" in stems else "speech"
        self._accomp_keys = [k for k in model.stems if k != self._dx_key]

    @classmethod
    def from_checkpoint(
        cls,
        model_path: str,
        config_path: Optional[str] = None,
        device: Optional[torch.device] = None,
    ) -> "BanditDnRSeparator":
        from safetensors.torch import load_file

        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        cfg_path = config_path or os.path.join(os.path.dirname(model_path), "config.json")
        cfg: dict = {}
        if os.path.isfile(cfg_path):
            with open(cfg_path, "r", encoding="utf-8") as f:
                cfg = json.load(f)
        state = load_file(model_path, device="cpu")
        model = build_bandit_model(cfg, state_keys=set(state.keys()))
        model.load_state_dict(state, strict=True)
        return cls(model, device)

    def separate_batch(self, chunks_list: List[np.ndarray], use_fp16: bool = True) -> List[Tuple[np.ndarray, np.ndarray]]:
        _ = use_fp16
        n = len(chunks_list)
        if n == 0:
            return []
        seg_len = chunks_list[0].shape[-1]
        results: List[Tuple[np.ndarray, np.ndarray] | None] = [None] * n
        active_indices = []
        active_mono = []

        for i, ch in enumerate(chunks_list):
            if float(ch.std()) < 1e-6:
                z = np.zeros((2, seg_len), dtype=np.float32)
                results[i] = (z, z.copy())
            else:
                active_indices.append(i)
                active_mono.append(ch[0])
                active_mono.append(ch[1])

        if not active_indices:
            return results  # type: ignore[return-value]

        inp_np = np.stack(active_mono, axis=0)[:, np.newaxis, :].astype(np.float32, copy=False)
        inp_t = torch.from_numpy(inp_np).to(self.device, non_blocking=True)
        with torch.inference_mode():
            out_dict = self.model(inp_t)
            dx_np = out_dict[self._dx_key].squeeze(1).float().cpu().numpy()
            acc_t = sum(out_dict[k] for k in self._accomp_keys)
            acc_np = acc_t.squeeze(1).float().cpu().numpy()

        for b_idx, orig_idx in enumerate(active_indices):
            voc = np.stack([dx_np[2 * b_idx], dx_np[2 * b_idx + 1]], axis=0).astype(np.float32, copy=False)
            acc = np.stack([acc_np[2 * b_idx], acc_np[2 * b_idx + 1]], axis=0).astype(np.float32, copy=False)
            results[orig_idx] = (voc, acc)

        return results  # type: ignore[return-value]
