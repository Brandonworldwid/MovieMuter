"""Self-contained BS-RoFormer & Mel-Band RoFormer vocal separators.

MIT port from lucidrains/BS-RoFormer and ZFTurbo/Music-Source-Separation-Training
with zero rotary_embedding_torch / beartype dependencies.
Supports YAML configs with !!python/tuple safely via a yaml.SafeLoader subclass.
"""

from __future__ import annotations

from functools import partial
import os
from typing import Any, List, Mapping, Optional, Tuple

import numpy as np
import torch
from einops import pack, rearrange, reduce, repeat, unpack
from torch import Tensor, einsum, nn
from torch.nn import Module, ModuleList
import torch.nn.functional as F
import yaml


class _TupleSafeLoader(yaml.SafeLoader):
    """Safe YAML loader supporting !!python/tuple tags found in RoFormer configs."""


_TupleSafeLoader.add_constructor(
    "tag:yaml.org,2002:python/tuple",
    lambda loader, node: tuple(loader.construct_sequence(node)),
)


def load_roformer_yaml(config_path: str) -> dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        data = yaml.load(f, Loader=_TupleSafeLoader)
    return data if isinstance(data, dict) else {}


def _exists(val: Any) -> bool:
    return val is not None


def _default(v: Any, d: Any) -> Any:
    return v if _exists(v) else d


def _rotate_half(x: Tensor) -> Tensor:
    x = rearrange(x, "... (d r) -> ... d r", r=2)
    x1, x2 = x.unbind(dim=-1)
    x = torch.stack((-x2, x1), dim=-1)
    return rearrange(x, "... d r -> ... (d r)")


class RotaryEmbedding(Module):
    """Pure-PyTorch drop-in matching rotary_embedding_torch.RotaryEmbedding."""

    def __init__(self, dim: int, theta: float = 10000.0):
        super().__init__()
        freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim))
        self.register_buffer("freqs", freqs, persistent=True)

    def _get_freqs(self, seq_len: int, device: torch.device, dtype: torch.dtype) -> Tensor:
        t = torch.arange(seq_len, device=device, dtype=self.freqs.dtype)
        freqs = torch.einsum("i,j->ij", t, self.freqs)
        freqs = repeat(freqs, "n d -> n (d r)", r=2)
        return freqs.to(dtype=dtype)

    def rotate_queries_or_keys(self, t: Tensor) -> Tensor:
        seq_len = t.shape[-2]
        freqs = self._get_freqs(seq_len, device=t.device, dtype=t.dtype)
        return (t * freqs.cos()) + (_rotate_half(t) * freqs.sin())


def _slaney_mel_filterbank(sr: int, n_fft: int, n_mels: int) -> np.ndarray:
    """Use librosa.filters.mel when installed; otherwise exact Slaney numpy fallback."""
    try:
        from librosa import filters
        return filters.mel(sr=sr, n_fft=n_fft, n_mels=n_mels)
    except Exception:
        pass

    fmin = 0.0
    fmax = float(sr) / 2.0
    n_freqs = 1 + n_fft // 2

    def hz_to_mel(freq: np.ndarray) -> np.ndarray:
        freq = np.asanyarray(freq, dtype=np.float64)
        f_sp = 200.0 / 3.0
        min_log_hz = 1000.0
        min_log_mel = min_log_hz / f_sp
        logstep = np.log(6.4) / 27.0
        mels = freq / f_sp
        log_mask = freq >= min_log_hz
        mels[log_mask] = min_log_mel + np.log(freq[log_mask] / min_log_hz) / logstep
        return mels

    def mel_to_hz(mels: np.ndarray) -> np.ndarray:
        mels = np.asanyarray(mels, dtype=np.float64)
        f_sp = 200.0 / 3.0
        min_log_hz = 1000.0
        min_log_mel = min_log_hz / f_sp
        logstep = np.log(6.4) / 27.0
        freqs = f_sp * mels
        log_mask = mels >= min_log_mel
        freqs[log_mask] = min_log_hz * np.exp(logstep * (mels[log_mask] - min_log_mel))
        return freqs

    fftfreqs = np.fft.rfftfreq(n=n_fft, d=1.0 / sr)
    mel_f = mel_to_hz(np.linspace(hz_to_mel(np.array([fmin]))[0], hz_to_mel(np.array([fmax]))[0], n_mels + 2))
    fdiff = np.diff(mel_f)
    ramps = np.subtract.outer(mel_f, fftfreqs)
    weights = np.zeros((n_mels, n_freqs), dtype=np.float32)
    for i in range(n_mels):
        lower = -ramps[i] / fdiff[i]
        upper = ramps[i + 2] / fdiff[i + 1]
        weights[i] = np.maximum(0.0, np.minimum(lower, upper)).astype(np.float32)
    enorm = 2.0 / (mel_f[2 : n_mels + 2] - mel_f[:n_mels])
    weights *= enorm[:, np.newaxis].astype(np.float32)
    return weights


class RMSNorm(Module):
    def __init__(self, dim: int):
        super().__init__()
        self.scale = dim ** 0.5
        self.gamma = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        return F.normalize(x, dim=-1) * self.scale * self.gamma


class Attend(Module):
    def __init__(self, dropout: float = 0.0, flash: bool = True, scale: Optional[float] = None):
        super().__init__()
        self.scale = scale
        self.dropout = dropout
        self.attn_dropout = nn.Dropout(dropout)
        self.flash = flash

    def forward(self, q: Tensor, k: Tensor, v: Tensor) -> Tensor:
        if self.flash:
            if _exists(self.scale):
                default_scale = q.shape[-1] ** -0.5
                q = q * (self.scale / default_scale)
            return F.scaled_dot_product_attention(q, k, v, dropout_p=self.dropout if self.training else 0.0)
        scale = _default(self.scale, q.shape[-1] ** -0.5)
        sim = einsum("b h i d, b h j d -> b h i j", q, k) * scale
        attn = self.attn_dropout(sim.softmax(dim=-1))
        return einsum("b h i j, b h j d -> b h i d", attn, v)


class FeedForward(Module):
    def __init__(self, dim: int, mult: int = 4, dropout: float = 0.0):
        super().__init__()
        dim_inner = int(dim * mult)
        self.net = nn.Sequential(
            RMSNorm(dim),
            nn.Linear(dim, dim_inner),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_inner, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class Attention(Module):
    def __init__(
        self,
        dim: int,
        heads: int = 8,
        dim_head: int = 64,
        dropout: float = 0.0,
        rotary_embed: Optional[RotaryEmbedding] = None,
        flash: bool = True,
    ):
        super().__init__()
        self.heads = heads
        dim_inner = heads * dim_head
        self.rotary_embed = rotary_embed
        self.attend = Attend(flash=flash, dropout=dropout)
        self.norm = RMSNorm(dim)
        self.to_qkv = nn.Linear(dim, dim_inner * 3, bias=False)
        self.to_gates = nn.Linear(dim, heads)
        self.to_out = nn.Sequential(nn.Linear(dim_inner, dim, bias=False), nn.Dropout(dropout))

    def forward(self, x: Tensor) -> Tensor:
        x = self.norm(x)
        q, k, v = rearrange(self.to_qkv(x), "b n (qkv h d) -> qkv b h n d", qkv=3, h=self.heads)
        if _exists(self.rotary_embed):
            q = self.rotary_embed.rotate_queries_or_keys(q)
            k = self.rotary_embed.rotate_queries_or_keys(k)
        out = self.attend(q, k, v)
        gates = self.to_gates(x)
        out = out * rearrange(gates, "b n h -> b h n 1").sigmoid()
        return self.to_out(rearrange(out, "b h n d -> b n (h d)"))


class Transformer(Module):
    def __init__(
        self,
        *,
        dim: int,
        depth: int,
        dim_head: int = 64,
        heads: int = 8,
        attn_dropout: float = 0.0,
        ff_dropout: float = 0.0,
        ff_mult: int = 4,
        norm_output: bool = True,
        rotary_embed: Optional[RotaryEmbedding] = None,
        flash_attn: bool = True,
    ):
        super().__init__()
        self.layers = ModuleList([
            ModuleList([
                Attention(
                    dim=dim,
                    dim_head=dim_head,
                    heads=heads,
                    dropout=attn_dropout,
                    rotary_embed=rotary_embed,
                    flash=flash_attn,
                ),
                FeedForward(dim=dim, mult=ff_mult, dropout=ff_dropout),
            ])
            for _ in range(depth)
        ])
        self.norm = RMSNorm(dim) if norm_output else nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        for attn, ff in self.layers:
            x = attn(x) + x
            x = ff(x) + x
        return self.norm(x)


class BandSplit(Module):
    def __init__(self, dim: int, dim_inputs: Tuple[int, ...]):
        super().__init__()
        self.dim_inputs = dim_inputs
        self.to_features = ModuleList([
            nn.Sequential(RMSNorm(dim_in), nn.Linear(dim_in, dim))
            for dim_in in dim_inputs
        ])

    def forward(self, x: Tensor) -> Tensor:
        parts = x.split(self.dim_inputs, dim=-1)
        return torch.stack([fn(p) for p, fn in zip(parts, self.to_features)], dim=-2)


def _build_mlp(dim_in: int, dim_out: int, dim_hidden: int, num_hidden: int, activation=nn.Tanh) -> nn.Sequential:
    net: List[nn.Module] = []
    dims = (dim_in, *((dim_hidden,) * num_hidden), dim_out)
    for ind, (d_in, d_out) in enumerate(zip(dims[:-1], dims[1:])):
        net.append(nn.Linear(d_in, d_out))
        if ind < len(dims) - 2:
            net.append(activation())
    return nn.Sequential(*net)


class MaskEstimator(Module):
    def __init__(
        self,
        dim: int,
        dim_inputs: Tuple[int, ...],
        depth: int,
        mlp_expansion_factor: int = 4,
        is_mel: bool = False,
    ):
        super().__init__()
        self.dim_inputs = dim_inputs
        dim_hidden = dim * mlp_expansion_factor
        # Match upstream: BSRoformer uses (depth - 1) hidden layers; MelBandRoformer uses (depth) hidden layers.
        num_hidden = depth if is_mel else max(0, depth - 1)
        self.to_freqs = ModuleList([
            nn.Sequential(_build_mlp(dim, dim_in * 2, dim_hidden=dim_hidden, num_hidden=num_hidden), nn.GLU(dim=-1))
            for dim_in in dim_inputs
        ])

    def forward(self, x: Tensor) -> Tensor:
        return torch.cat([mlp(feat) for feat, mlp in zip(x.unbind(dim=-2), self.to_freqs)], dim=-1)


DEFAULT_FREQS_PER_BANDS = (
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
    4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4,
    12, 12, 12, 12, 12, 12, 12, 12,
    24, 24, 24, 24, 24, 24, 24, 24,
    48, 48, 48, 48, 48, 48, 48, 48,
    128, 129,
)


class BSRoformer(Module):
    def __init__(
        self,
        dim: int,
        *,
        depth: int,
        stereo: bool = True,
        num_stems: int = 1,
        time_transformer_depth: int = 1,
        freq_transformer_depth: int = 1,
        freqs_per_bands: Tuple[int, ...] = DEFAULT_FREQS_PER_BANDS,
        dim_head: int = 64,
        heads: int = 8,
        attn_dropout: float = 0.0,
        ff_dropout: float = 0.0,
        flash_attn: bool = True,
        stft_n_fft: int = 2048,
        stft_hop_length: int = 441,
        stft_win_length: int = 2048,
        stft_normalized: bool = False,
        zero_dc: bool = True,
        mask_estimator_depth: int = 2,
        mlp_expansion_factor: int = 4,
        skip_connection: bool = False,
        **_ignored: Any,
    ):
        super().__init__()
        self.stereo = stereo
        self.audio_channels = 2 if stereo else 1
        self.num_stems = num_stems
        self.skip_connection = skip_connection
        self.zero_dc = zero_dc

        time_rotary = RotaryEmbedding(dim=dim_head)
        freq_rotary = RotaryEmbedding(dim=dim_head)
        tkw = dict(
            dim=dim,
            heads=heads,
            dim_head=dim_head,
            attn_dropout=attn_dropout,
            ff_dropout=ff_dropout,
            flash_attn=flash_attn,
            norm_output=False,
        )
        self.layers = ModuleList([
            ModuleList([
                Transformer(depth=time_transformer_depth, rotary_embed=time_rotary, **tkw),
                Transformer(depth=freq_transformer_depth, rotary_embed=freq_rotary, **tkw),
            ])
            for _ in range(depth)
        ])
        self.final_norm = RMSNorm(dim)
        self.stft_kwargs = dict(
            n_fft=stft_n_fft,
            hop_length=stft_hop_length,
            win_length=stft_win_length,
            normalized=stft_normalized,
        )
        self.stft_window_fn = partial(torch.hann_window, stft_win_length)
        freqs = stft_n_fft // 2 + 1
        if sum(freqs_per_bands) != freqs:
            raise ValueError(f"freqs_per_bands sum ({sum(freqs_per_bands)}) != {freqs}")
        dim_inputs = tuple(2 * int(f) * self.audio_channels for f in freqs_per_bands)
        self.band_split = BandSplit(dim=dim, dim_inputs=dim_inputs)
        self.mask_estimators = ModuleList([
            MaskEstimator(
                dim=dim,
                dim_inputs=dim_inputs,
                depth=mask_estimator_depth,
                mlp_expansion_factor=mlp_expansion_factor,
                is_mel=False,
            )
            for _ in range(num_stems)
        ])

    def forward(self, raw_audio: Tensor, use_fp16: bool = True) -> Tensor:
        device = raw_audio.device
        if raw_audio.ndim == 2:
            raw_audio = rearrange(raw_audio, "b t -> b 1 t")
        audio_len = raw_audio.shape[-1]
        packed_audio, ps_audio = pack([raw_audio.float()], "* t")
        stft_window = self.stft_window_fn(device=device, dtype=torch.float32)

        with torch.amp.autocast("cuda", enabled=False):
            stft_complex = torch.stft(packed_audio, **self.stft_kwargs, window=stft_window, return_complex=True)
            stft_ri = torch.view_as_real(stft_complex)
            stft_ri = unpack(stft_ri, ps_audio, "* f t c")[0]
            stft_ri = rearrange(stft_ri, "b s f t c -> b (f s) t c")
            x = rearrange(stft_ri, "b f t c -> b t (f c)")

        amp_on = bool(use_fp16 and device.type == "cuda")
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp_on):
            x = self.band_split(x)
            store: List[Optional[Tensor]] = [None] * len(self.layers)
            for i, (time_tf, freq_tf) in enumerate(self.layers):
                if self.skip_connection:
                    for j in range(i):
                        x = x + store[j]  # type: ignore[operator]
                x = rearrange(x, "b t f d -> b f t d")
                x, ps = pack([x], "* t d")
                x = time_tf(x)
                x, = unpack(x, ps, "* t d")
                x = rearrange(x, "b f t d -> b t f d")
                x, ps = pack([x], "* f d")
                x = freq_tf(x)
                x, = unpack(x, ps, "* f d")
                if self.skip_connection:
                    store[i] = x
            x = self.final_norm(x)
            mask = torch.stack([fn(x) for fn in self.mask_estimators], dim=1)

        with torch.amp.autocast("cuda", enabled=False):
            mask = rearrange(mask.float(), "b n t (f c) -> b n f t c", c=2).contiguous()
            stft_c = torch.view_as_complex(rearrange(stft_ri.float(), "b f t c -> b 1 f t c").contiguous())
            mask_c = torch.view_as_complex(mask)
            out_c = rearrange(stft_c * mask_c, "b n (f s) t -> (b n s) f t", s=self.audio_channels)
            if self.zero_dc:
                out_c[:, 0] = 0.0
            recon = torch.istft(
                out_c,
                **self.stft_kwargs,
                window=stft_window,
                return_complex=False,
                length=audio_len,
            )
            recon = rearrange(recon, "(b n s) t -> b n s t", s=self.audio_channels, n=self.num_stems)
        return recon[:, 0] if self.num_stems == 1 else recon


class MelBandRoformer(Module):
    def __init__(
        self,
        dim: int,
        *,
        depth: int,
        stereo: bool = True,
        num_stems: int = 1,
        time_transformer_depth: int = 1,
        freq_transformer_depth: int = 1,
        num_bands: int = 60,
        dim_head: int = 64,
        heads: int = 8,
        attn_dropout: float = 0.1,
        ff_dropout: float = 0.1,
        flash_attn: bool = True,
        sample_rate: int = 44100,
        stft_n_fft: int = 2048,
        stft_hop_length: int = 441,
        stft_win_length: int = 2048,
        stft_normalized: bool = False,
        zero_dc: bool = True,
        mask_estimator_depth: int = 2,
        mlp_expansion_factor: int = 4,
        skip_connection: bool = False,
        **_ignored: Any,
    ):
        super().__init__()
        self.stereo = stereo
        self.audio_channels = 2 if stereo else 1
        self.num_stems = num_stems
        self.skip_connection = skip_connection
        self.zero_dc = zero_dc

        time_rotary = RotaryEmbedding(dim=dim_head)
        freq_rotary = RotaryEmbedding(dim=dim_head)
        tkw = dict(
            dim=dim,
            heads=heads,
            dim_head=dim_head,
            attn_dropout=attn_dropout,
            ff_dropout=ff_dropout,
            flash_attn=flash_attn,
        )
        self.layers = ModuleList([
            ModuleList([
                Transformer(depth=time_transformer_depth, rotary_embed=time_rotary, **tkw),
                Transformer(depth=freq_transformer_depth, rotary_embed=freq_rotary, **tkw),
            ])
            for _ in range(depth)
        ])
        self.stft_kwargs = dict(
            n_fft=stft_n_fft,
            hop_length=stft_hop_length,
            win_length=stft_win_length,
            normalized=stft_normalized,
        )
        self.stft_window_fn = partial(torch.hann_window, stft_win_length)
        freqs = stft_n_fft // 2 + 1

        mel_fb_np = _slaney_mel_filterbank(sr=sample_rate, n_fft=stft_n_fft, n_mels=num_bands)
        mel_fb = torch.from_numpy(mel_fb_np)
        mel_fb[0, 0] = 1.0
        mel_fb[-1, -1] = 1.0
        freqs_per_band = mel_fb > 0
        if not freqs_per_band.any(dim=0).all():
            raise ValueError("All frequency bins must be covered by mel bands.")

        rep_idx = repeat(torch.arange(freqs), "f -> b f", b=num_bands)
        freq_indices = rep_idx[freqs_per_band]
        if stereo:
            freq_indices = repeat(freq_indices, "f -> f s", s=2)
            freq_indices = rearrange(freq_indices * 2 + torch.arange(2), "f s -> (f s)")

        self.register_buffer("freq_indices", freq_indices, persistent=False)
        self.register_buffer("freqs_per_band", freqs_per_band, persistent=False)
        num_freqs_per_band = reduce(freqs_per_band, "b f -> b", "sum")
        num_bands_per_freq = reduce(freqs_per_band, "b f -> f", "sum")
        self.register_buffer("num_freqs_per_band", num_freqs_per_band, persistent=False)
        self.register_buffer("num_bands_per_freq", num_bands_per_freq, persistent=False)

        dim_inputs = tuple(2 * int(f) * self.audio_channels for f in num_freqs_per_band.tolist())
        self.band_split = BandSplit(dim=dim, dim_inputs=dim_inputs)
        self.mask_estimators = ModuleList([
            MaskEstimator(
                dim=dim,
                dim_inputs=dim_inputs,
                depth=mask_estimator_depth,
                mlp_expansion_factor=mlp_expansion_factor,
                is_mel=True,
            )
            for _ in range(num_stems)
        ])

    def forward(self, raw_audio: Tensor, use_fp16: bool = True) -> Tensor:
        device = raw_audio.device
        if raw_audio.ndim == 2:
            raw_audio = rearrange(raw_audio, "b t -> b 1 t")
        batch, channels, audio_len = raw_audio.shape
        packed_audio, ps_audio = pack([raw_audio.float()], "* t")
        stft_window = self.stft_window_fn(device=device, dtype=torch.float32)

        with torch.amp.autocast("cuda", enabled=False):
            stft_complex = torch.stft(packed_audio, **self.stft_kwargs, window=stft_window, return_complex=True)
            stft_ri = torch.view_as_real(stft_complex)
            stft_ri = unpack(stft_ri, ps_audio, "* f t c")[0]
            stft_ri = rearrange(stft_ri, "b s f t c -> b (f s) t c")
            batch_arange = torch.arange(batch, device=device)[..., None]
            x = rearrange(stft_ri[batch_arange, self.freq_indices], "b f t c -> b t (f c)")

        amp_on = bool(use_fp16 and device.type == "cuda")
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp_on):
            x = self.band_split(x)
            store: List[Optional[Tensor]] = [None] * len(self.layers)
            for i, (time_tf, freq_tf) in enumerate(self.layers):
                if self.skip_connection:
                    for j in range(i):
                        x = x + store[j]  # type: ignore[operator]
                x = rearrange(x, "b t f d -> b f t d")
                x, ps = pack([x], "* t d")
                x = time_tf(x)
                x, = unpack(x, ps, "* t d")
                x = rearrange(x, "b f t d -> b t f d")
                x, ps = pack([x], "* f d")
                x = freq_tf(x)
                x, = unpack(x, ps, "* f d")
                if self.skip_connection:
                    store[i] = x
            masks = torch.stack([fn(x) for fn in self.mask_estimators], dim=1)

        with torch.amp.autocast("cuda", enabled=False):
            masks = rearrange(masks.float(), "b n t (f c) -> b n f t c", c=2).contiguous()
            stft_c = torch.view_as_complex(rearrange(stft_ri.float(), "b f t c -> b 1 f t c").contiguous())
            masks_c = torch.view_as_complex(masks).type(stft_c.dtype)

            scatter_indices = repeat(
                self.freq_indices, "f -> b n f t", b=batch, n=self.num_stems, t=stft_c.shape[-1]
            )
            stft_exp = repeat(stft_c, "b 1 ... -> b n ...", n=self.num_stems)
            masks_sum = torch.zeros_like(stft_exp).scatter_add_(2, scatter_indices, masks_c)
            denom = repeat(self.num_bands_per_freq, "f -> (f r) 1", r=channels)
            masks_avg = masks_sum / denom.clamp(min=1e-8)

            out_c = rearrange(stft_c * masks_avg, "b n (f s) t -> (b n s) f t", s=self.audio_channels)
            if self.zero_dc:
                out_c[:, 0] = 0.0
            recon = torch.istft(
                out_c,
                **self.stft_kwargs,
                window=stft_window,
                return_complex=False,
                length=audio_len,
            )
            recon = rearrange(recon, "(b n s) t -> b n s t", b=batch, s=self.audio_channels, n=self.num_stems)
        return recon[:, 0] if self.num_stems == 1 else recon


class RoFormerSeparator:
    """Unified separator wrapper for BS-RoFormer and Mel-Band RoFormer vocal models."""

    def __init__(
        self,
        model: Module,
        device: torch.device,
        engine_id: str,
        display_name: str,
        sample_rate: int = 44100,
        segment_samples: int = 352800,
    ):
        self.model = model.to(device).eval()
        self.device = device
        self.engine_id = engine_id
        self.display_name = display_name
        self.sample_rate = int(sample_rate)
        self.segment_samples = int(segment_samples)

    @classmethod
    def from_checkpoint(
        cls,
        engine_id: str,
        model_path: str,
        config_path: Optional[str] = None,
        device: Optional[torch.device] = None,
    ) -> "RoFormerSeparator":
        from safetensors.torch import load_file

        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        cfg_path = config_path or os.path.join(os.path.dirname(model_path), "config.yaml")
        raw_cfg = load_roformer_yaml(cfg_path)
        audio_cfg = raw_cfg.get("audio") or {}
        model_cfg = dict(raw_cfg.get("model") or {})
        sample_rate = int(audio_cfg.get("sample_rate", 44100))
        seg_samples = int(audio_cfg.get("chunk_size", 352800))

        # Build model using exact safetensors tensors without strict failures on non-persistent buffers
        if engine_id == "mel_band_roformer":
            model: Module = MelBandRoformer(**model_cfg)
            disp = "Mel-Band RoFormer Vocals"
        else:
            model = BSRoformer(**model_cfg)
            disp = "BS-RoFormer Vocals"

        state = load_file(model_path, device="cpu")
        model.load_state_dict(state, strict=True)
        return cls(
            model=model,
            device=device,
            engine_id=engine_id,
            display_name=disp,
            sample_rate=sample_rate,
            segment_samples=seg_samples,
        )

    def separate_batch(self, chunks_list: List[np.ndarray], use_fp16: bool = True) -> List[Tuple[np.ndarray, np.ndarray]]:
        n = len(chunks_list)
        if n == 0:
            return []
        seg_len = chunks_list[0].shape[-1]
        results: List[Tuple[np.ndarray, np.ndarray] | None] = [None] * n
        active_indices = []
        active_tensors = []

        for i, ch in enumerate(chunks_list):
            if float(ch.std()) < 1e-6:
                z = np.zeros((2, seg_len), dtype=np.float32)
                results[i] = (z, z.copy())
            else:
                active_indices.append(i)
                active_tensors.append(ch.astype(np.float32, copy=False))

        if not active_indices:
            return results  # type: ignore[return-value]

        batch_np = np.stack(active_tensors, axis=0)  # (B, 2, T)
        batch_t = torch.from_numpy(batch_np).to(self.device, non_blocking=True)
        with torch.inference_mode():
            pred_t = self.model(batch_t, use_fp16=use_fp16)
            pred_np = pred_t.float().cpu().numpy()

        for b_idx, orig_idx in enumerate(active_indices):
            voc = pred_np[b_idx].astype(np.float32, copy=False)
            if voc.shape[-1] != seg_len:
                if voc.shape[-1] > seg_len:
                    voc = voc[:, :seg_len]
                else:
                    voc = np.pad(voc, ((0, 0), (0, seg_len - voc.shape[-1])), mode="constant")
            acc = (active_tensors[b_idx] - voc).astype(np.float32, copy=False)
            results[orig_idx] = (voc, acc)

        return results  # type: ignore[return-value]


def build_roformer_model(engine_id: str, config: Mapping[str, Any]) -> Module:
    model_cfg = dict(config.get("model") or config)
    if engine_id == "mel_band_roformer":
        return MelBandRoformer(**model_cfg)
    return BSRoformer(**model_cfg)
