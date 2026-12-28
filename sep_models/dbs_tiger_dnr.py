"""Self-contained DBS-TIGER (DnR v2) 3-stem cinematic separator.

Apache-2.0 port from JusperLee/Dynamic-Band-Splitting (no hub/extra deps).
Separates 44.1 kHz mono waveforms into [music, sfx, speech] stems using
Dynamic Band Splitting with 1.0M parameters (3.92 MB safetensors checkpoint).
"""

from __future__ import annotations

import json
import os
from typing import Any, List, Mapping, Sequence, Tuple

import numpy as np
import torch
from torch import Tensor, nn
import torch.nn.functional as F


def _desired_token_count(width: int, target_ratio: float, max_chunks: int) -> int:
    return max(1, min(int(max_chunks), int(round(width / max(float(target_ratio), 1.01)))))


def _validate_region_configs(configs: Sequence[Mapping[str, Any]], num_freqs: int) -> None:
    cursor = 0
    for cfg in configs:
        start, end = int(cfg["start"]), int(cfg["end"])
        if start != cursor or end <= start:
            raise ValueError(f"regions must tile [0, {num_freqs}) contiguously: {list(configs)}")
        cursor = end
    if cursor != num_freqs:
        raise ValueError(f"regions end at {cursor}, expected {num_freqs}")


def _flat_segment_ids(seg: Tensor, num_slots: int) -> Tensor:
    offsets = torch.arange(seg.shape[0], device=seg.device).unsqueeze(1) * num_slots
    return (seg + offsets).reshape(-1)


def _segment_softmax_pool(features: Tensor, scores: Tensor, flat_ids: Tensor, num_segments: int) -> Tensor:
    bsz, freq, dim, time = features.shape
    flat_scores = scores.reshape(-1)
    max_scores = torch.full(
        (num_segments,),
        torch.finfo(flat_scores.dtype).min,
        device=features.device,
        dtype=flat_scores.dtype,
    )
    max_scores.scatter_reduce_(0, flat_ids, flat_scores, reduce="amax", include_self=True)
    exp_scores = torch.exp(flat_scores - max_scores.gather(0, flat_ids))
    denominator = torch.zeros(num_segments, device=features.device, dtype=exp_scores.dtype)
    denominator.scatter_add_(0, flat_ids, exp_scores)
    weights = exp_scores / denominator.gather(0, flat_ids).clamp(min=1e-8)

    weighted = features.reshape(bsz * freq, dim, time) * weights.to(features.dtype).view(bsz * freq, 1, 1)
    pooled = torch.zeros(num_segments, dim, time, device=features.device, dtype=weighted.dtype)
    pooled.scatter_add_(0, flat_ids.view(bsz * freq, 1, 1).expand(-1, dim, time), weighted)
    return pooled


def _topk_boundaries(probs: Tensor, num_tokens: int) -> Tensor:
    hard = probs.new_zeros(probs.shape)
    hard[:, 0] = 1.0
    internal = min(num_tokens - 1, probs.shape[1] - 1)
    if internal > 0:
        hard.scatter_(1, probs[:, 1:].topk(internal, dim=1).indices + 1, 1.0)
    return hard


def GlobLN(channels: int) -> nn.GroupNorm:
    return nn.GroupNorm(1, channels, eps=1e-8)


class ConvNormAct(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, groups: int = 1):
        super().__init__()
        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=(kernel_size - 1) // 2,
            bias=True,
            groups=groups,
        )
        self.norm = GlobLN(out_channels)
        self.act = nn.PReLU()

    def forward(self, x: Tensor) -> Tensor:
        return self.act(self.norm(self.conv(x)))


class ConvNorm(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        groups: int = 1,
        bias: bool = True,
    ):
        super().__init__()
        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=(kernel_size - 1) // 2,
            bias=bias,
            groups=groups,
        )
        self.norm = GlobLN(out_channels)

    def forward(self, x: Tensor) -> Tensor:
        return self.norm(self.conv(x))


class DilatedConvNorm(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        dilation: int = 1,
        groups: int = 1,
    ):
        super().__init__()
        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            dilation=dilation,
            padding=((kernel_size - 1) // 2) * dilation,
            groups=groups,
        )
        self.norm = GlobLN(out_channels)

    def forward(self, x: Tensor) -> Tensor:
        return self.norm(self.conv(x))


class LayerNormalization4D(nn.Module):
    def __init__(self, input_dimension: Sequence[int], eps: float = 1e-5):
        super().__init__()
        param_size = [1, input_dimension[0], 1, input_dimension[1]]
        self.dim = (1, 3) if param_size[-1] > 1 else (1,)
        self.gamma = nn.Parameter(torch.ones(*param_size))
        self.beta = nn.Parameter(torch.zeros(*param_size))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        mean = x.mean(dim=self.dim, keepdim=True)
        std = torch.sqrt(x.var(dim=self.dim, unbiased=False, keepdim=True) + self.eps)
        return (x - mean) / std * self.gamma + self.beta


class ATTConvActNorm(nn.Module):
    def __init__(self, in_chan: int, out_chan: int, n_freqs: int = 1):
        super().__init__()
        self.conv = nn.Conv2d(in_chan, out_chan, kernel_size=1, padding="same")
        self.act = nn.PReLU()
        self.norm = LayerNormalization4D((out_chan, n_freqs))

    def forward(self, x: Tensor) -> Tensor:
        return self.norm(self.act(self.conv(x)))


class Mlp(nn.Module):
    def __init__(self, in_features: int, hidden_size: int, drop: float = 0.1):
        super().__init__()
        self.fc1 = ConvNorm(in_features, hidden_size, 1, bias=False)
        self.dwconv = nn.Conv1d(hidden_size, hidden_size, 5, 1, 2, bias=True, groups=hidden_size)
        self.act = nn.ReLU()
        self.fc2 = ConvNorm(hidden_size, in_features, 1, bias=False)
        self.drop = nn.Dropout(drop)

    def forward(self, x: Tensor) -> Tensor:
        x = self.drop(self.act(self.dwconv(self.fc1(x))))
        return self.drop(self.fc2(x))


class InjectionMultiSum(nn.Module):
    def __init__(self, inp: int, oup: int, kernel: int = 1):
        super().__init__()
        groups = inp if inp == oup else 1
        self.local_embedding = ConvNorm(inp, oup, kernel, groups=groups, bias=False)
        self.global_embedding = ConvNorm(inp, oup, kernel, groups=groups, bias=False)
        self.global_act = ConvNorm(inp, oup, kernel, groups=groups, bias=False)
        self.act = nn.Sigmoid()

    def forward(self, x_l: Tensor, x_g: Tensor) -> Tensor:
        length = x_l.shape[-1]
        gate = F.interpolate(self.act(self.global_act(x_g)), size=length, mode="nearest")
        global_feat = F.interpolate(self.global_embedding(x_g), size=length, mode="nearest")
        return self.local_embedding(x_l) * gate + global_feat


class UConvBlock(nn.Module):
    def __init__(self, out_channels: int = 128, in_channels: int = 512, upsampling_depth: int = 4):
        super().__init__()
        self.proj_1x1 = ConvNormAct(out_channels, in_channels, 1)
        self.depth = upsampling_depth
        self.spp_dw = nn.ModuleList([DilatedConvNorm(in_channels, in_channels, 5, stride=1, groups=in_channels)])
        for _ in range(1, upsampling_depth):
            self.spp_dw.append(DilatedConvNorm(in_channels, in_channels, 5, stride=2, groups=in_channels))
        self.loc_glo_fus = nn.ModuleList([InjectionMultiSum(in_channels, in_channels) for _ in range(upsampling_depth)])
        self.res_conv = nn.Conv1d(in_channels, out_channels, 1)
        self.globalatt = Mlp(in_channels, in_channels, drop=0.1)
        self.last_layer = nn.ModuleList([
            InjectionMultiSum(in_channels, in_channels, 5)
            for _ in range(upsampling_depth - 1)
        ])

    def forward(self, x: Tensor) -> Tensor:
        residual = x
        out = [self.spp_dw[0](self.proj_1x1(x))]
        for k in range(1, self.depth):
            out.append(self.spp_dw[k](out[-1]))
        global_f = torch.zeros(out[-1].shape, device=x.device, dtype=out[-1].dtype)
        for feature in out:
            global_f = global_f + F.adaptive_avg_pool1d(feature, output_size=out[-1].shape[-1])
        global_f = self.globalatt(global_f)
        fused = [self.loc_glo_fus[i](out[i], global_f) for i in range(self.depth)]
        expanded = None
        for i in range(self.depth - 2, -1, -1):
            expanded = self.last_layer[i](fused[i], fused[i - 1] if i == self.depth - 2 else expanded)
        return self.res_conv(expanded) + residual


class MultiHeadSelfAttention2D(nn.Module):
    def __init__(self, in_chan: int, n_freqs: int, n_head: int = 4, hid_chan: int = 4, dim: int = 3):
        super().__init__()
        assert in_chan % n_head == 0
        self.n_head = n_head
        self.dim = dim
        self.Queries = nn.ModuleList([ATTConvActNorm(in_chan, hid_chan, n_freqs) for _ in range(n_head)])
        self.Keys = nn.ModuleList([ATTConvActNorm(in_chan, hid_chan, n_freqs) for _ in range(n_head)])
        self.Values = nn.ModuleList([ATTConvActNorm(in_chan, in_chan // n_head, n_freqs) for _ in range(n_head)])
        self.attn_concat_proj = ATTConvActNorm(in_chan, in_chan, n_freqs)

    def forward(self, x: Tensor) -> Tensor:
        if self.dim == 4:
            x = x.transpose(-2, -1).contiguous()
        batch, _, time, freq = x.shape
        residual = x
        q = torch.cat([layer(x) for layer in self.Queries], dim=0).transpose(1, 2).flatten(start_dim=2)
        k = torch.cat([layer(x) for layer in self.Keys], dim=0).transpose(1, 2).flatten(start_dim=2)
        v = torch.cat([layer(x) for layer in self.Values], dim=0).transpose(1, 2)
        v_shape = v.shape
        v = v.flatten(start_dim=2)
        attn = F.softmax(torch.matmul(q, k.transpose(1, 2)) / (q.shape[-1] ** 0.5), dim=2)
        v = torch.matmul(attn, v).reshape(v_shape).transpose(1, 2)
        head_dim = v.shape[1]
        x = v.view([self.n_head, batch, head_dim, time, freq]).transpose(0, 1).contiguous()
        x = self.attn_concat_proj(x.view([batch, self.n_head * head_dim, time, freq])) + residual
        if self.dim == 4:
            x = x.transpose(-2, -1).contiguous()
        return x


class Recurrent(nn.Module):
    def __init__(
        self,
        out_channels: int = 128,
        in_channels: int = 512,
        upsampling_depth: int = 3,
        n_head: int = 4,
        att_hid_chan: int = 4,
        iterations: int = 4,
    ):
        super().__init__()
        self.freq_path = nn.ModuleList([
            UConvBlock(out_channels, in_channels, upsampling_depth),
            MultiHeadSelfAttention2D(out_channels, 1, n_head=n_head, hid_chan=att_hid_chan, dim=4),
            LayerNormalization4D((out_channels, 1)),
        ])
        self.frame_path = nn.ModuleList([
            UConvBlock(out_channels, in_channels, upsampling_depth),
            MultiHeadSelfAttention2D(out_channels, 1, n_head=n_head, hid_chan=att_hid_chan, dim=4),
            LayerNormalization4D((out_channels, 1)),
        ])
        self.iterations = iterations
        self.concat_block = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 1, 1, groups=out_channels),
            nn.PReLU(),
        )

    def forward(self, x: Tensor, chunk_mask: Tensor | None = None) -> Tensor:
        batch, bands, channels, time = x.shape
        if chunk_mask is not None:
            x = x * chunk_mask.to(x.dtype).unsqueeze(-1).unsqueeze(-1)
        x = x.permute(0, 2, 1, 3).contiguous()
        mixture = x.clone()
        mask = None if chunk_mask is None else chunk_mask.to(x.dtype).unsqueeze(1).unsqueeze(-1)
        for i in range(self.iterations):
            inp = x if i == 0 else self.concat_block(mixture + x)
            x = self._freq_time(inp, batch, bands, channels, time, mask)
        return x.permute(0, 2, 1, 3).contiguous()

    def _freq_time(self, x: Tensor, batch: int, bands: int, channels: int, time: int, mask: Tensor | None) -> Tensor:
        if mask is not None:
            x = x * mask
        residual = x.clone()
        x = x.permute(0, 3, 1, 2).contiguous()
        freq = self.freq_path[0](x.view(batch * time, channels, bands))
        freq = freq.view(batch, time, channels, bands).permute(0, 2, 1, 3).contiguous()
        freq = self.freq_path[2](self.freq_path[1](freq)).permute(0, 1, 3, 2).contiguous()
        x = freq + residual
        residual = x.clone()
        frame = self.frame_path[0](x.permute(0, 2, 1, 3).contiguous().view(batch * bands, channels, time))
        frame = frame.view(batch, bands, channels, time).permute(0, 2, 1, 3).contiguous()
        x = self.frame_path[2](self.frame_path[1](frame)) + residual
        if mask is not None:
            x = x * mask
        return x


def _energy_features(spec_ri: Tensor, mode: str) -> Tensor:
    magnitude = torch.norm(spec_ri, dim=1)
    mean = magnitude.mean(dim=-1)
    features = [torch.log1p(mean)]
    if mode == "mean_peak_std":
        features.append(torch.log1p(magnitude.amax(dim=-1) / mean.clamp(min=1e-6)))
        features.append(torch.log1p(magnitude.std(dim=-1, unbiased=False) / mean.clamp(min=1e-6)))
    return torch.stack(features, dim=-1)


class SharedChunkRouterBackbone(nn.Module):
    def __init__(self, feature_dim: int, energy_feature_mode: str = "mean"):
        super().__init__()
        self.energy_feature_mode = energy_feature_mode
        self.energy_feature_dim = 3 if energy_feature_mode == "mean_peak_std" else 1
        self.energy_dim = max(1, feature_dim // 4)
        self.cnn_extractor = nn.Sequential(
            nn.Conv2d(2, 32, kernel_size=(3, 3), stride=(1, 2), padding=(1, 1)),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=(3, 3), stride=(1, 2), padding=(1, 1)),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, feature_dim, kernel_size=1),
        )
        self.energy_proj = nn.Sequential(nn.Linear(self.energy_feature_dim, self.energy_dim), nn.ReLU())
        self.lstm = nn.LSTM(
            input_size=feature_dim + self.energy_dim,
            hidden_size=feature_dim // 2,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )

    def forward(self, spec_ri: Tensor, use_energy: bool) -> Tensor:
        batch, _, freq, _ = spec_ri.shape
        cnn = self.cnn_extractor(spec_ri)
        _, dim, _, time = cnn.shape
        x = cnn.permute(0, 2, 3, 1).reshape(batch * freq, time, dim)
        if use_energy:
            energy = _energy_features(spec_ri, self.energy_feature_mode)
            energy = self.energy_proj(energy.reshape(batch * freq, 1, -1).expand(-1, time, -1))
        else:
            energy = x.new_zeros(batch * freq, time, self.energy_dim)
        _, (hidden, _) = self.lstm(torch.cat([x, energy], dim=-1))
        return torch.cat([hidden[-2], hidden[-1]], dim=-1).view(batch, freq, dim)


class SharedBandSimilarityProjection(nn.Module):
    def __init__(self, feature_dim: int, num_bands: int):
        super().__init__()
        self.W_q = nn.Linear(feature_dim, feature_dim, bias=False)
        self.W_k = nn.Linear(feature_dim, feature_dim, bias=False)
        self.band_embedding = nn.Embedding(num_bands, feature_dim)
        self.energy_strength = nn.Parameter(torch.tensor(0.25))

    def forward(self, router_feat: Tensor, band_idx: int, energy: Tensor | None = None) -> Tensor:
        feat = router_feat + self.band_embedding.weight[band_idx].view(1, 1, -1)
        q = F.normalize(self.W_q(feat), dim=-1)
        k = F.normalize(self.W_k(feat), dim=-1)
        score = 0.5 * (1.0 - torch.sum(q[:, 1:] * k[:, :-1], dim=-1))
        if energy is not None:
            delta = torch.abs(energy[:, 1:] - energy[:, :-1])
            if delta.ndim == 3:
                delta = delta.mean(dim=-1)
            score = torch.clamp(score * (1.0 + torch.sigmoid(self.energy_strength) * torch.sigmoid(delta)), max=1.0)
        return F.pad(score, (1, 0), value=1.0)


class PhysicsChunker(nn.Module):
    def __init__(
        self,
        *,
        band_width: int,
        feature_dim: int,
        target_ratio: float,
        max_chunks: int,
        band_id: int,
        global_start: int,
        global_enc_dim: int,
        use_energy: bool = True,
        energy_feature_mode: str = "mean",
        ratio_loss_mode: str = "density",
        ste_start_epoch: int = 30,
    ):
        super().__init__()
        self.band_width = int(band_width)
        self.target_ratio = float(target_ratio)
        self.max_chunks = int(max_chunks)
        self.band_id = int(band_id)
        self.use_energy = bool(use_energy)
        self.energy_feature_mode = energy_feature_mode
        self.ratio_loss_mode = ratio_loss_mode
        self.ste_start_epoch = int(ste_start_epoch)
        self.num_tokens = _desired_token_count(self.band_width, self.target_ratio, self.max_chunks)

        self.boundary_pool_gain = nn.Parameter(torch.tensor(0.5))
        self.interior_pool_gain = nn.Parameter(torch.tensor(0.15))
        self.encoder_proj = nn.Sequential(nn.GroupNorm(1, 2, eps=1e-8), nn.Conv2d(2, feature_dim, 1))
        hidden = max(1, feature_dim // 2)
        self.chunk_attn = nn.Sequential(nn.Linear(feature_dim, hidden), nn.Tanh(), nn.Linear(hidden, 1))

        self.alpha = nn.Parameter(torch.tensor(5.0))
        self.beta = nn.Parameter(torch.tensor(2.0))
        self.gamma = nn.Parameter(torch.tensor(2.0))
        self.residual_scale = nn.Parameter(torch.tensor(1.0))
        self.bias = nn.Parameter(torch.zeros(self.band_width))
        with torch.no_grad():
            abs_bins = global_start + torch.arange(self.band_width)
            self.bias.fill_(-3.0)
            self.bias[abs_bins < min(168, global_enc_dim)] = -0.5
            self.bias[abs_bins < min(80, global_enc_dim)] = 0.5
            self.bias[abs_bins < min(40, global_enc_dim)] = 1.5

    @staticmethod
    def physics_features(spec_ri: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        mag = torch.norm(spec_ri, dim=1) + 1e-6
        phase = torch.atan2(spec_ri[:, 1], spec_ri[:, 0])
        mag_norm = F.normalize(mag - mag.mean(dim=-1, keepdim=True), dim=-1)
        term_time = 1.0 - (mag_norm[:, :-1] * mag_norm[:, 1:]).sum(dim=-1)
        phase_diff = torch.angle(torch.exp(1j * (phase[:, 1:] - phase[:, :-1])))
        term_phase = phase_diff.std(dim=-1)
        mag_pad = F.pad(mag.mean(dim=-1), (1, 1), mode="replicate")
        term_peak = torch.relu(2 * mag_pad[:, 1:-1] - mag_pad[:, :-2] - mag_pad[:, 2:])
        return term_time, term_phase, term_peak

    def boundary_probs(
        self,
        spec_ri: Tensor,
        router: SharedChunkRouterBackbone,
        similarity: SharedBandSimilarityProjection,
    ) -> Tensor:
        term_time, term_phase, term_peak = self.physics_features(spec_ri)
        router_feat = router(spec_ri, use_energy=self.use_energy)
        energy = _energy_features(spec_ri, self.energy_feature_mode) if self.use_energy else None
        residual = self.residual_scale * similarity(router_feat, self.band_id, energy)
        logits = (
            self.alpha * F.pad(term_time, (1, 0), value=1.0)
            + self.beta * F.pad(term_phase, (1, 0), value=1.0)
            + self.gamma * term_peak
            + residual
            + self.bias
        )
        logits[:, 0] = 10.0
        return torch.sigmoid(logits)

    def pool(self, features: Tensor, probs: Tensor, hard: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        bsz, freq, dim, time = features.shape
        is_boundary = (hard > 0.5).to(torch.long)
        boundary_float = is_boundary.to(features.dtype)
        seg = torch.clamp(torch.cumsum(is_boundary, dim=1) - 1, 0, self.max_chunks - 1).long()
        flat_ids = _flat_segment_ids(seg, self.max_chunks)
        num_segments = bsz * self.max_chunks

        p = probs.detach()
        pool_weights = (
            1.0
            + torch.sigmoid(self.boundary_pool_gain) * boundary_float * p
            + torch.sigmoid(self.interior_pool_gain) * (1.0 - boundary_float) * p
        )
        scores = self.chunk_attn(features.mean(dim=-1)).squeeze(-1) + torch.log(pool_weights.clamp(min=1e-6))
        tokens = _segment_softmax_pool(features, scores, flat_ids, num_segments).view(bsz, self.max_chunks, dim, time)

        counts = torch.zeros(num_segments, device=features.device, dtype=scores.dtype)
        counts.scatter_add_(0, flat_ids, torch.ones_like(scores.reshape(-1)))
        counts = counts.view(bsz, self.max_chunks)
        confidence = torch.where(is_boundary.bool(), p, 1.0 - p)
        conf_sum = torch.zeros(num_segments, device=features.device, dtype=confidence.dtype)
        conf_sum.scatter_add_(0, flat_ids, confidence.reshape(-1))
        conf_mean = conf_sum.view(bsz, self.max_chunks) / counts.clamp(min=1.0)

        positions = torch.arange(freq, device=features.device, dtype=torch.long).view(1, freq).expand(bsz, -1)
        boundary_flat = is_boundary.reshape(-1).bool()
        first = torch.full((num_segments,), freq, device=features.device, dtype=torch.long)
        if boundary_flat.any():
            first.scatter_reduce_(
                0,
                flat_ids[boundary_flat],
                positions.reshape(-1)[boundary_flat],
                reduce="amin",
                include_self=True,
            )
        first = first.view(bsz, self.max_chunks)
        valid = first < freq
        boundary_p = probs.gather(1, first.clamp(max=max(freq - 1, 0)))
        token_probs = (0.5 * (boundary_p + conf_mean) * valid.to(boundary_p.dtype)).to(dtype=features.dtype)
        return tokens, token_probs, (counts > 0) & valid

    def forward(
        self,
        spec_ri: Tensor,
        router: SharedChunkRouterBackbone,
        similarity: SharedBandSimilarityProjection,
    ):
        probs = self.boundary_probs(spec_ri, router, similarity)
        hard = _topk_boundaries(probs, self.num_tokens)
        features = self.encoder_proj(spec_ri).permute(0, 2, 1, 3)
        tokens, token_probs, token_mask = self.pool(features, probs, hard)
        return tokens, token_probs, hard, probs, token_mask


class FreqDechunker(nn.Module):
    def __init__(
        self,
        *,
        feature_dim: int,
        num_sources: int,
        band_width: int,
        refine_kernel_size: int = 3,
        refine_layers: int = 1,
        use_mixture_context: bool = False,
    ):
        super().__init__()
        self.num_sources = int(num_sources)
        self.band_width = int(band_width)
        self.spec_context_proj = (
            nn.Sequential(
                nn.Conv2d(4, feature_dim, kernel_size=1, bias=False),
                nn.GroupNorm(1, feature_dim, eps=1e-8),
                nn.PReLU(),
            )
            if use_mixture_context
            else None
        )
        padding = refine_kernel_size // 2
        self.freq_refine_blocks = nn.ModuleList([
            nn.ModuleDict({
                "dw": nn.Conv2d(
                    feature_dim,
                    feature_dim,
                    kernel_size=(refine_kernel_size, 1),
                    padding=(padding, 0),
                    groups=feature_dim,
                    bias=False,
                ),
                "pw": nn.Conv2d(feature_dim, feature_dim, kernel_size=1, bias=True),
                "norm": nn.GroupNorm(1, feature_dim, eps=1e-8),
                "act": nn.PReLU(),
            })
            for _ in range(int(refine_layers))
        ])
        self.mask_net = nn.Sequential(
            nn.PReLU(),
            nn.Conv1d(feature_dim, feature_dim * 2, 1),
            nn.PReLU(),
            nn.Conv1d(feature_dim * 2, 4 * num_sources, 1, groups=num_sources),
        )

    @staticmethod
    def smooth(tokens: Tensor, token_probs: Tensor, token_mask: Tensor) -> Tensor:
        bsz, count = tokens.shape[:2]
        outs = [tokens[:, 0]]
        for i in range(1, count):
            p = token_probs[:, i].view(bsz, 1, 1)
            value = p * tokens[:, i] + (1 - p) * outs[-1]
            outs.append(torch.where(token_mask[:, i].view(bsz, 1, 1), value, torch.zeros_like(value)))
        return torch.stack(outs, dim=1)

    def forward(
        self,
        tokens: Tensor,
        hard: Tensor,
        probs: Tensor,
        token_probs: Tensor,
        token_mask: Tensor,
        spec_complex: Tensor,
    ) -> Tensor:
        bsz, count, dim, time = tokens.shape
        freq = self.band_width
        smoothed = self.smooth(tokens, token_probs, token_mask)
        seg = (torch.cumsum(hard, dim=1).long() - 1).clamp(min=0, max=count - 1)
        expanded = torch.gather(smoothed, 1, seg.view(bsz, freq, 1, 1).expand(bsz, freq, dim, time))

        c = torch.where(hard > 0.5, probs, 1.0 - probs).to(dtype=expanded.dtype).view(bsz, freq, 1, 1)
        z = (c + (1.0 - c).detach()) * expanded

        z = z.permute(0, 2, 1, 3).contiguous()
        if self.spec_context_proj is not None:
            context = torch.stack(
                [
                    spec_complex.real,
                    spec_complex.imag,
                    spec_complex.abs(),
                    c.expand(bsz, freq, 1, time).squeeze(2),
                ],
                dim=1,
            )
            z = z + self.spec_context_proj(context)
        for block in self.freq_refine_blocks:
            z = block["norm"](z + block["pw"](block["act"](block["dw"](z))))
        z = z.permute(0, 2, 1, 3).contiguous()

        params = self.mask_net(z.view(bsz * freq, dim, time)).view(bsz, freq, self.num_sources, 2, 2, time)
        mask_real = params[..., 0, 0, :] * torch.sigmoid(params[..., 0, 1, :])
        mask_imag = params[..., 1, 0, :] * torch.sigmoid(params[..., 1, 1, :])
        mask_real = mask_real - (mask_real.sum(dim=2, keepdim=True) - 1) / self.num_sources
        mask_imag = mask_imag - mask_imag.sum(dim=2, keepdim=True) / self.num_sources
        spec_real, spec_imag = spec_complex.real.unsqueeze(2), spec_complex.imag.unsqueeze(2)
        estimate = torch.complex(
            spec_real * mask_real - spec_imag * mask_imag,
            spec_real * mask_imag + spec_imag * mask_real,
        )
        return estimate.permute(0, 2, 1, 3)


DEFAULT_REGION_CONFIGS = (
    dict(start=0, end=40, max_chunks=32, target_ratio=1.25, use_energy=True),
    dict(start=40, end=80, max_chunks=32, target_ratio=1.25, use_energy=True),
    dict(start=80, end=352, max_chunks=32, target_ratio=8.5, use_energy=False),
    dict(start=352, end=1025, max_chunks=32, target_ratio=21.03125, use_energy=False),
)


class DBSTIGER(nn.Module):
    """TIGER with Dynamic Band Splitting (mono input -> [music, sfx, speech])."""

    def __init__(
        self,
        out_channels: int = 132,
        in_channels: int = 256,
        num_blocks: int = 8,
        upsampling_depth: int = 5,
        num_sources: int = 3,
        win: int = 2048,
        stride: int = 512,
        sample_rate: int = 44100,
        region_configs: Sequence[Mapping[str, Any]] = DEFAULT_REGION_CONFIGS,
        energy_feature_mode: str = "mean_peak_std",
        dechunker_refine_kernel_size: int = 3,
        dechunker_refine_layers: int = 1,
        use_mixture_context: bool = False,
        ratio_loss_mode: str = "density",
        normalize_ratio_loss: bool = True,
        ste_start_epoch: int = 30,
        use_fla: bool = False,
    ):
        super().__init__()
        if use_fla:
            raise ValueError("use_fla=True is not supported in self-contained DBS-TIGER inference.")
        self.win = int(win)
        self.stride = int(stride)
        self.sample_rate = int(sample_rate)
        self.enc_dim = self.win // 2 + 1
        self.num_sources = int(num_sources)
        self.region_configs = [dict(cfg) for cfg in region_configs]
        _validate_region_configs(self.region_configs, self.enc_dim)
        self.band_slices = [(int(cfg["start"]), int(cfg["end"])) for cfg in self.region_configs]

        self.shared_router_backbone = SharedChunkRouterBackbone(out_channels, energy_feature_mode)
        self.shared_similarity_projection = SharedBandSimilarityProjection(out_channels, len(self.region_configs))
        self.separator = Recurrent(
            out_channels,
            in_channels,
            upsampling_depth=upsampling_depth,
            iterations=num_blocks,
        )
        self.chunkers = nn.ModuleList()
        self.dechunkers = nn.ModuleList()
        for index, (cfg, (start, end)) in enumerate(zip(self.region_configs, self.band_slices)):
            self.chunkers.append(
                PhysicsChunker(
                    band_width=end - start,
                    feature_dim=out_channels,
                    target_ratio=float(cfg["target_ratio"]),
                    max_chunks=int(cfg["max_chunks"]),
                    band_id=index,
                    global_start=start,
                    global_enc_dim=self.enc_dim,
                    use_energy=bool(cfg.get("use_energy", True)),
                    energy_feature_mode=energy_feature_mode,
                    ratio_loss_mode=ratio_loss_mode,
                    ste_start_epoch=ste_start_epoch,
                )
            )
            self.dechunkers.append(
                FreqDechunker(
                    feature_dim=out_channels,
                    num_sources=self.num_sources,
                    band_width=end - start,
                    refine_kernel_size=dechunker_refine_kernel_size,
                    refine_layers=dechunker_refine_layers,
                    use_mixture_context=use_mixture_context,
                )
            )

    def _window(self, audio: Tensor) -> Tensor:
        return torch.hann_window(self.win, device=audio.device, dtype=torch.float32)

    def forward(self, mixture: Tensor) -> Tensor:
        if mixture.ndim == 1:
            mixture = mixture.view(1, 1, -1)
        if mixture.ndim == 2:
            mixture = mixture.unsqueeze(1)
        batch, channels, length = mixture.shape
        audio = mixture.reshape(batch * channels, length).float()
        # Keep STFT, complex ops, scatter_reduce_, and iSTFT strictly in float32.
        with torch.amp.autocast("cuda", enabled=False):
            spec = torch.stft(
                audio,
                n_fft=self.win,
                hop_length=self.stride,
                window=self._window(audio),
                return_complex=True,
            )
            spec_ri = torch.stack([spec.real, spec.imag], 1)

            tokens, masks, states = [], [], []
            for (start, end), chunker in zip(self.band_slices, self.chunkers):
                x, token_probs, hard, probs, token_mask = chunker(
                    spec_ri[:, :, start:end],
                    self.shared_router_backbone,
                    self.shared_similarity_projection,
                )
                tokens.append(x)
                masks.append(token_mask)
                states.append((token_probs, hard, probs, token_mask, x.shape[1]))

            separated = self.separator(torch.cat(tokens, dim=1), chunk_mask=torch.cat(masks, dim=1))
            region_specs, offset = [], 0
            for (start, end), dechunker, (token_probs, hard, probs, token_mask, count) in zip(
                self.band_slices, self.dechunkers, states
            ):
                region_specs.append(
                    dechunker(
                        separated[:, offset : offset + count],
                        hard,
                        probs,
                        token_probs,
                        token_mask,
                        spec[:, start:end],
                    )
                )
                offset += count
            spec_out = torch.cat(region_specs, dim=2)
            estimate = torch.istft(
                spec_out.reshape(batch * channels * self.num_sources, self.enc_dim, -1),
                n_fft=self.win,
                hop_length=self.stride,
                window=self._window(audio),
                length=length,
            )
        return estimate.view(batch * channels, self.num_sources, -1)


def build_dbs_tiger_model(config: Mapping[str, Any] | None = None) -> DBSTIGER:
    cfg = dict(config or {})
    allowed = {
        "out_channels",
        "in_channels",
        "num_blocks",
        "upsampling_depth",
        "num_sources",
        "win",
        "stride",
        "sample_rate",
        "region_configs",
        "energy_feature_mode",
        "dechunker_refine_kernel_size",
        "dechunker_refine_layers",
        "use_mixture_context",
        "ratio_loss_mode",
        "normalize_ratio_loss",
        "ste_start_epoch",
        "use_fla",
    }
    kwargs = {k: v for k, v in cfg.items() if k in allowed}
    return DBSTIGER(**kwargs)


class DBSTigerDnRSeparator:
    """Unified separator wrapper for DBS-TIGER DnR (outputs speech as vocals, music+sfx as accomp)."""

    engine_id = "dbs_tiger_dnr"
    display_name = "Cinema DnR (DBS-TIGER)"

    def __init__(self, model: DBSTIGER, device: torch.device):
        self.model = model.to(device).eval()
        self.device = device
        self.sample_rate = int(model.sample_rate)
        self.segment_samples = int(6 * self.sample_rate)  # 264600 (6.0s training chunk)

    @classmethod
    def from_checkpoint(
        cls,
        model_path: str,
        config_path: str | None = None,
        device: torch.device | None = None,
    ) -> "DBSTigerDnRSeparator":
        from safetensors.torch import load_file

        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        cfg_path = config_path or os.path.join(os.path.dirname(model_path), "config.json")
        cfg: dict[str, Any] = {}
        if os.path.isfile(cfg_path):
            with open(cfg_path, "r", encoding="utf-8") as f:
                cfg = json.load(f)
        model = build_dbs_tiger_model(cfg)
        state = load_file(model_path, device="cpu")
        model.load_state_dict(state, strict=True)
        return cls(model, device)

    def separate_batch(self, chunks_list: List[np.ndarray], use_fp16: bool = True) -> List[Tuple[np.ndarray, np.ndarray]]:
        """Separate a list of stereo (2, T) float32 numpy arrays -> list[(vocals_2ch, accomp_2ch)].

        DBS-TIGER is mono-native and 1.0M params, so L & R channels are stacked as
        (2*N_active, 1, T) in float32 (STFT + scatter_reduce_ require fp32 stability).
        """
        _ = use_fp16
        n = len(chunks_list)
        if n == 0:
            return []
        seg_len = chunks_list[0].shape[-1]
        results: List[Tuple[np.ndarray, np.ndarray] | None] = [None] * n
        active_indices = []
        active_mono = []

        for i, ch in enumerate(chunks_list):
            std = float(ch.std())
            if std < 1e-6:
                z = np.zeros((2, seg_len), dtype=np.float32)
                results[i] = (z, z.copy())
            else:
                active_indices.append(i)
                active_mono.append(ch[0])
                active_mono.append(ch[1])

        if not active_indices:
            return results  # type: ignore[return-value]

        inp_np = np.stack(active_mono, axis=0)[:, np.newaxis, :].astype(np.float32, copy=False)  # (2*B, 1, T)
        inp_t = torch.from_numpy(inp_np).to(self.device, non_blocking=True)
        with torch.inference_mode():
            out_t = self.model(inp_t)  # (2*B, 3, T) -> [music, sfx, speech]
            out_np = out_t.float().cpu().numpy()

        for b_idx, orig_idx in enumerate(active_indices):
            st_l = out_np[2 * b_idx]       # (3, T)
            st_r = out_np[2 * b_idx + 1]   # (3, T)
            vocals = np.stack([st_l[2], st_r[2]], axis=0).astype(np.float32, copy=False)
            accomp = np.stack([st_l[0] + st_l[1], st_r[0] + st_r[1]], axis=0).astype(np.float32, copy=False)
            results[orig_idx] = (vocals, accomp)

        return results  # type: ignore[return-value]
