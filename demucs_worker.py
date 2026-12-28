"""
Standalone HTDemucs GPU/CPU worker subprocess for MovieMuter.

Runs inside a Python environment that has PyTorch + Demucs (4.x) + safetensors
installed (either the app's own Python or an external CUDA Python such as
Python 3.12), keeping the frozen MovieMuter installer small (~70 MB) while
delivering full RTX GPU HTDemucs performance.

Supports two modes:
  1. extract_vocals:
     Separates clean vocals from a stereo 44.1 kHz WAV in batched FP16 chunks
     (73x real-time on RTX 3060) and writes a mono 16 kHz 16-bit PCM WAV for
     Whisper transcription. Prefers HTDemucs-ft vocal specialist (04573f0d)
     when cached, falling back to HTDemucs base (955717e8).

  2. mute_vocals:
     Surgical windowed HTDemucs vocal-only muting across ALL channels (Stereo,
     5.1, 7.1, etc.). Streams the original audio track bit-exact everywhere
     outside the mute regions; inside each mute window, runs HTDemucs on
     FC, FL/FR, and SL/SR/BL/BR pairs (leaving LFE untouched) and applies
     cross-channel Wiener spectral vocal-bleed suppression so voices + L/R
     reverb are completely muted while music and sound effects keep playing.
"""

import collections
import gc
import json
import math
import os
import shutil
import subprocess
import sys
import threading
import wave

# CRITICAL: Scrub any foreign PyInstaller / Python-version directories (e.g.
# C:\Program Files\MovieMuter\_internal containing python314.dll / _ctypes.pyd)
# from sys.path so an external Python 3.12 CUDA runtime never loads incompatible .pyd binaries!
_my_ver = f"python{sys.version_info.major}{sys.version_info.minor}.dll"
def _is_foreign_py_dir(p):
    if not p or not os.path.isdir(p):
        return False
    norm = p.replace("\\", "/").lower()
    if norm.endswith("/_internal") or "/_internal/" in norm:
        return True
    try:
        for fn in os.listdir(p):
            low = fn.lower()
            if low.startswith("python3") and low.endswith(".dll") and low != _my_ver:
                return True
    except Exception:
        pass
    return False

sys.path[:] = [p for p in sys.path if not _is_foreign_py_dir(p)]

_WORKER_DIR = os.path.dirname(os.path.abspath(__file__))
if _WORKER_DIR not in sys.path:
    sys.path.insert(0, _WORKER_DIR)

import sep_models  # noqa: E402

# Ensure UTF-8 console output on Windows
try:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
SUBPROCESS_FLAGS = 0x08000000 if sys.platform == "win32" else 0


# Channel-layout definitions for multi-channel pairing in mute_vocals mode.
# Maps layout string -> ordered channel labels matching FFmpeg's decoded PCM order.
LAYOUT_CHANNEL_MAPS = {
    "mono": ["FC"],
    "stereo": ["FL", "FR"],
    "2.1": ["FL", "FR", "LFE"],
    "3.0": ["FL", "FR", "FC"],
    "3.0(back)": ["FL", "FR", "FC"],
    "3.1": ["FL", "FR", "FC", "LFE"],
    "4.0": ["FL", "FR", "FC", "BC"],
    "quad": ["FL", "FR", "BL", "BR"],
    "quad(side)": ["FL", "FR", "SL", "SR"],
    "4.1": ["FL", "FR", "FC", "LFE", "BC"],
    "5.0": ["FL", "FR", "FC", "BL", "BR"],
    "5.0(side)": ["FL", "FR", "FC", "SL", "SR"],
    "5.1": ["FL", "FR", "FC", "LFE", "BL", "BR"],
    "5.1(side)": ["FL", "FR", "FC", "LFE", "SL", "SR"],
    "6.0": ["FL", "FR", "FC", "BC", "SL", "SR"],
    "6.0(front)": ["FL", "FR", "FLC", "FRC", "SL", "SR"],
    "6.1": ["FL", "FR", "FC", "LFE", "BC", "SL", "SR"],
    "6.1(back)": ["FL", "FR", "FC", "LFE", "BC", "BL", "BR"],
    "7.0": ["FL", "FR", "FC", "BL", "BR", "SL", "SR"],
    "7.0(front)": ["FL", "FR", "FC", "FLC", "FRC", "SL", "SR"],
    "7.1": ["FL", "FR", "FC", "LFE", "BL", "BR", "SL", "SR"],
    "7.1(wide)": ["FL", "FR", "FC", "LFE", "BL", "BR", "FLC", "FRC"],
    "7.1(wide-side)": ["FL", "FR", "FC", "LFE", "FLC", "FRC", "SL", "SR"],
    "5.1.2": ["FL", "FR", "FC", "LFE", "BL", "BR", "TFL", "TFR"],
    "5.1.4": ["FL", "FR", "FC", "LFE", "BL", "BR", "TFL", "TFR", "TBL", "TBR"],
    "7.1.2": ["FL", "FR", "FC", "LFE", "BL", "BR", "SL", "SR", "TFL", "TFR"],
    "7.1.4": ["FL", "FR", "FC", "LFE", "BL", "BR", "SL", "SR", "TFL", "TFR", "TBL", "TBR"],
}

DEFAULT_CHANNELS_BY_COUNT = {
    1: ["FC"],
    2: ["FL", "FR"],
    3: ["FL", "FR", "LFE"],
    4: ["FL", "FR", "BL", "BR"],
    5: ["FL", "FR", "FC", "BL", "BR"],
    6: ["FL", "FR", "FC", "LFE", "BL", "BR"],
    7: ["FL", "FR", "FC", "LFE", "BC", "SL", "SR"],
    8: ["FL", "FR", "FC", "LFE", "BL", "BR", "SL", "SR"],
}

# Stereo pairs for surround channel grouping
_STEREO_PAIRS = [
    ("FL", "FR"),
    ("BL", "BR"),
    ("SL", "SR"),
    ("FLC", "FRC"),
    ("TFL", "TFR"),
    ("TBL", "TBR"),
]


def _get_channel_groups(channels, layout_str=""):
    """Return channel processing plan: (fc_idx_or_None, groups, lfe_indices).

    Each item in `groups` is `(kind, idx_tuple)` where:
      - kind == 'fc': mono center channel `(c_idx,)`
      - kind == 'pair': stereo pair `(l_idx, r_idx)`
      - kind == 'mono': standalone non-LFE channel `(c_idx,)`
    """
    labels = LAYOUT_CHANNEL_MAPS.get((layout_str or "").strip().lower())
    if not labels or len(labels) != channels:
        labels = DEFAULT_CHANNELS_BY_COUNT.get(channels)
    if not labels or len(labels) != channels:
        # Generic fallback: pair adjacent channels
        groups = []
        i = 0
        while i < channels:
            if i + 1 < channels:
                groups.append(("pair", (i, i + 1)))
                i += 2
            else:
                groups.append(("mono", (i,)))
                i += 1
        return None, groups, set()

    label_to_idx = {lbl: idx for idx, lbl in enumerate(labels)}
    used = set()
    lfe_indices = set()
    if "LFE" in label_to_idx:
        lfe_indices.add(label_to_idx["LFE"])
        used.add(label_to_idx["LFE"])

    groups = []
    fc_idx = None
    # Process FC first so its vocal STFT can guide L/R + surround reverb suppression!
    if "FC" in label_to_idx:
        fc_idx = label_to_idx["FC"]
        groups.append(("fc", (fc_idx,)))
        used.add(fc_idx)

    for left_lbl, right_lbl in _STEREO_PAIRS:
        if left_lbl in label_to_idx and right_lbl in label_to_idx:
            li, ri = label_to_idx[left_lbl], label_to_idx[right_lbl]
            groups.append(("pair", (li, ri)))
            used.add(li)
            used.add(ri)

    # Any remaining non-LFE channels (e.g., BC)
    for idx in range(channels):
        if idx not in used:
            groups.append(("mono", (idx,)))
            used.add(idx)

    return fc_idx, groups, lfe_indices


def _load_separator(cfg):
    """Load the configured separation engine inside the current PyTorch runtime."""
    engine_id = (cfg.get("separator_engine") or "htdemucs").strip().lower()
    return sep_models.load_separator(
        engine_id=engine_id,
        model_path=cfg.get("model_path"),
        config_path=cfg.get("config_path"),
        device=cfg.get("device", "auto"),
        cache_dir=cfg.get("cache_dir"),
    )


def _choose_batch_size(dev, engine_id="htdemucs"):
    """Choose safe GPU batch size based on available VRAM and separator engine."""
    import torch
    if dev.type != "cuda":
        return 1
    eid = (engine_id or "htdemucs").strip().lower()
    try:
        total_gb = torch.cuda.get_device_properties(dev).total_memory / (1024 ** 3)
    except Exception:
        total_gb = 8.0
    if eid in ("bs_roformer", "mel_band_roformer"):
        if total_gb >= 14.0:
            return 4
        if total_gb >= 8.0:
            return 2
        return 1
    if eid == "bandit_dnr":
        if total_gb >= 10.0:
            return 4
        if total_gb >= 6.0:
            return 2
        return 1
    if total_gb >= 10.0:
        return 8
    if total_gb >= 6.0:
        return 4
    return 2


def _resample_np(arr, src_sr, dst_sr, target_len=None):
    """Zero-phase polyphase resample for 1D or 2D (C, T) float32 numpy arrays."""
    import numpy as np
    if src_sr == dst_sr:
        out = arr.astype(np.float32, copy=False)
    else:
        from scipy.signal import resample_poly
        g = math.gcd(int(src_sr), int(dst_sr))
        up = int(dst_sr) // g
        down = int(src_sr) // g
        out = resample_poly(arr, up, down, axis=-1).astype(np.float32, copy=False)

    if target_len is not None:
        cur = out.shape[-1]
        if cur > target_len:
            out = out[..., :target_len]
        elif cur < target_len:
            pad_width = [(0, 0)] * (out.ndim - 1) + [(0, target_len - cur)]
            out = np.pad(out, pad_width, mode="constant")
    return out


def _separate_stereo_window(sep, stereo_44k, seg_samples, batch_size, use_fp16=True):
    """Separate a stereo 44.1 kHz array (2, T) of arbitrary length into (vocals, accomp).

    Uses the engine's segment length with 1.0s raised-cosine overlap-add.
    Returns (vocals (2, T), accomp (2, T)) as float32 numpy arrays.
    """
    import numpy as np

    T = stereo_44k.shape[1]
    if T <= 0:
        empty = np.zeros((2, 0), dtype=np.float32)
        return empty, empty

    # Single-chunk fast path (most mute windows fit inside one segment!)
    if T <= seg_samples:
        pad = seg_samples - T
        if pad > 0:
            inp = np.pad(stereo_44k, ((0, 0), (0, pad)), mode="reflect" if T > 1 else "constant")
        else:
            inp = stereo_44k
        voc, acc = sep.separate_batch([inp], use_fp16=use_fp16)[0]
        return voc[:, :T].copy(), acc[:, :T].copy()

    # Multi-chunk overlap-add path for long windows (> seg_samples)
    ovl = min(44100, seg_samples // 4)
    step = seg_samples - ovl
    chunks = []
    starts = []
    pos = 0
    while pos < T:
        end = min(pos + seg_samples, T)
        seg = stereo_44k[:, pos:end]
        if seg.shape[1] < seg_samples:
            seg = np.pad(seg, ((0, 0), (0, seg_samples - seg.shape[1])), mode="constant")
        chunks.append(seg)
        starts.append((pos, end - pos))
        if end >= T:
            break
        pos += step

    voc_acc = np.zeros((2, T), dtype=np.float32)
    acc_acc = np.zeros((2, T), dtype=np.float32)
    weight_sum = np.zeros((1, T), dtype=np.float32)

    base_win = np.ones(seg_samples, dtype=np.float32)
    if ovl > 0:
        ramp = 0.5 - 0.5 * np.cos(np.linspace(0.0, math.pi, ovl, dtype=np.float32))
        base_win[:ovl] = ramp
        base_win[-ovl:] = ramp[::-1]

    for b0 in range(0, len(chunks), batch_size):
        out_batch = sep.separate_batch(chunks[b0 : b0 + batch_size], use_fp16=use_fp16)
        for offset, (voc, acc) in enumerate(out_batch):
            idx = b0 + offset
            p0, valid_len = starts[idx]
            w = base_win[:valid_len].copy()
            if idx == 0 and ovl > 0:
                w[: min(ovl, valid_len)] = 1.0
            if idx == len(chunks) - 1 and ovl > 0:
                tail_start = max(0, valid_len - ovl)
                w[tail_start:valid_len] = 1.0
            w2 = w[np.newaxis, :]
            voc_acc[:, p0 : p0 + valid_len] += voc[:, :valid_len] * w2
            acc_acc[:, p0 : p0 + valid_len] += acc[:, :valid_len] * w2
            weight_sum[:, p0 : p0 + valid_len] += w2

    np.maximum(weight_sum, 1e-6, out=weight_sum)
    voc_acc /= weight_sum
    acc_acc /= weight_sum
    return voc_acc, acc_acc


def _wiener_vocal_suppress(accomp_2ch, vocals_2ch, sr=44100, alpha=3.5, power=1.5, guide_vocal_mag2=None, guide_weight=0.0):
    """Apply STFT Wiener vocal-bleed suppression to accompaniment so zero faint/reverb
    voice bleeds through during muted profanity while music & SFX stay intact.

    Parameters
    ----------
    accomp_2ch : np.ndarray (2, T) float32
        Non-vocal stems (drums + bass + other) from HTDemucs.
    vocals_2ch : np.ndarray (2, T) float32
        Vocals stem from HTDemucs for this channel/pair.
    alpha : float
        Suppression aggressiveness (higher = cleaner voice kill; 3.5 for FL/FR, 8.0 for FC).
    power : float
        Mask sharpness exponent (1.5 for stereo pairs, 2.0 for FC).
    guide_vocal_mag2 : np.ndarray (F, N_frames) float32 or None
        Optional STFT power spectrogram of FC vocals to kill L/R & surround reverb bleed!
    guide_weight : float
        Coupling factor for FC vocal guide (e.g. 0.35 for FL/FR, 0.25 for SL/SR).

    Returns
    -------
    cleaned : np.ndarray (2, T) float32
    vocal_mag2_mono : np.ndarray (F, N_frames) float32
        Mean STFT power spectrogram of `vocals_2ch` (for guiding other surround channels).
    """
    import numpy as np
    import torch

    T = accomp_2ch.shape[1]
    if T < 512:
        return accomp_2ch.copy(), None

    n_fft = 2048
    hop = 512
    win = torch.hann_window(n_fft, dtype=torch.float32)

    acc_t = torch.from_numpy(np.ascontiguousarray(accomp_2ch, dtype=np.float32))
    voc_t = torch.from_numpy(np.ascontiguousarray(vocals_2ch, dtype=np.float32))

    S_a = torch.stft(acc_t, n_fft=n_fft, hop_length=hop, window=win, return_complex=True)
    S_v = torch.stft(voc_t, n_fft=n_fft, hop_length=hop, window=win, return_complex=True)

    E_a = (S_a.real * S_a.real + S_a.imag * S_a.imag)
    E_v = (S_v.real * S_v.real + S_v.imag * S_v.imag)

    # Save mono vocal power before guide coupling (so FC can guide FL/FR and SL/SR)
    voc_mag2_mono = E_v.mean(dim=0).numpy()

    # Couple with FC vocal guide to obliterate reverberant dialogue bleed in FL/FR & surrounds
    if guide_vocal_mag2 is not None and guide_weight > 0.0:
        g = torch.from_numpy(guide_vocal_mag2)
        if g.shape == E_v.shape[1:]:
            E_v = torch.maximum(E_v, g.unsqueeze(0) * float(guide_weight))

    # Speech-band boost (160 Hz - 8000 Hz): human vocal formants & sibilants live here;
    # keep sub-bass (<140 Hz) kick drums & explosions untouched!
    freqs = torch.linspace(0.0, sr / 2.0, E_a.shape[1], dtype=torch.float32)
    band_alpha = torch.full_like(freqs, float(alpha))
    band_alpha[freqs < 130.0] = 0.25   # protect sub-bass / kick drums
    band_alpha[(freqs >= 130.0) & (freqs < 220.0)] = float(alpha) * 0.55
    band_alpha = band_alpha.view(1, -1, 1)

    mask = E_a / (E_a + band_alpha * E_v + 1e-10)
    if power != 1.0:
        mask = torch.pow(mask, float(power))

    # Temporal smoothing (3-frame moving min/avg blend) reduces musical-noise flutter
    if mask.shape[-1] >= 3:
        m_pad = torch.nn.functional.pad(mask, (1, 1), mode="replicate")
        m_avg = (m_pad[..., :-2] + m_pad[..., 1:-1] + m_pad[..., 2:]) / 3.0
        mask = torch.minimum(mask, m_avg)

    S_clean = S_a * mask
    cleaned_t = torch.istft(S_clean, n_fft=n_fft, hop_length=hop, window=win, length=T)
    return cleaned_t.numpy().astype(np.float32, copy=False), voc_mag2_mono


def _build_mute_envelope(n_samples, win_start_s, sr, local_mutes, fade_duration):
    """Build a 1D float32 envelope in [0, 1] for a window starting at win_start_s.

    1.0 = full vocal removal inside [m_start, m_end].
    Smooth raised-cosine ramp OUTSIDE [m_start, m_end] over min(fade_duration, 0.06s),
    clamped so ramps never encroach on adjacent mutes.
    """
    import numpy as np

    env = np.zeros(n_samples, dtype=np.float32)
    fade_s = max(0.008, min(float(fade_duration or 0.05), 0.06))

    for m_start, m_end, _ in local_mutes:
        i0 = max(0, int(round((m_start - win_start_s) * sr)))
        i1 = min(n_samples, int(round((m_end - win_start_s) * sr)))
        if i1 <= i0:
            continue
        env[i0:i1] = 1.0

        fade_n = max(1, int(round(fade_s * sr)))
        # Left outer Hann ramp
        r_start = max(0, i0 - fade_n)
        r_len = i0 - r_start
        if r_len > 0:
            ramp = 0.5 - 0.5 * np.cos(np.linspace(0.0, math.pi, r_len, dtype=np.float32))
            env[r_start:i0] = np.maximum(env[r_start:i0], ramp)

        # Right outer Hann ramp
        r_end = min(n_samples, i1 + fade_n)
        r_len = r_end - i1
        if r_len > 0:
            ramp = 0.5 + 0.5 * np.cos(np.linspace(0.0, math.pi, r_len, dtype=np.float32))
            env[i1:r_end] = np.maximum(env[i1:r_end], ramp)

    return env


def _build_bleep_signal(n_samples, win_start_s, sr, local_mutes, bleep_style="1000hz", custom_bleep_wav=None):
    """Generate a clean non-clipping bleep / soft chime / custom WAV overlay for local_mutes."""
    import numpy as np

    bleep = np.zeros(n_samples, dtype=np.float32)
    style = (bleep_style or "1000hz").strip().lower()
    amp = 0.088  # ~ -21.1 dBFS, matching MovieMuter's standard bleep level
    edge_n = max(1, int(round(0.008 * sr)))

    custom_clip = None
    if style == "custom_wav" and custom_bleep_wav and os.path.isfile(custom_bleep_wav):
        try:
            with wave.open(custom_bleep_wav, "rb") as wf:
                c_ch = wf.getnchannels()
                c_sw = wf.getsampwidth()
                c_sr = wf.getframerate()
                raw = wf.readframes(wf.getnframes())
            if c_sw == 2 and raw:
                arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
                if c_ch > 1:
                    arr = arr.reshape(-1, c_ch).mean(axis=1)
                if c_sr != sr:
                    arr = _resample_np(arr, c_sr, sr)
                pk = float(np.max(np.abs(arr))) if arr.size else 1.0
                if pk > 1e-5:
                    arr = arr * (0.14 / pk)  # safe ~ -17 dBFS peak
                custom_clip = arr
        except Exception:
            custom_clip = None

    for m_start, m_end, _ in local_mutes:
        i0 = max(0, int(round((m_start - win_start_s) * sr)))
        i1 = min(n_samples, int(round((m_end - win_start_s) * sr)))
        if i1 <= i0:
            continue
        length = i1 - i0
        if custom_clip is not None and custom_clip.size > 0:
            if custom_clip.size >= length:
                tone = custom_clip[:length].copy()
            else:
                reps = (length // custom_clip.size) + 1
                tone = np.tile(custom_clip, reps)[:length].copy()
        elif style == "soft_chime":
            t = (np.arange(length, dtype=np.float64) + (i0 + win_start_s * sr)) / float(sr)
            # Gentle harmonic chime (528 Hz + 792 Hz fifth) with soft envelope
            tone = (
                amp * 0.72 * np.sin(2.0 * math.pi * 528.0 * t)
                + amp * 0.35 * np.sin(2.0 * math.pi * 792.0 * t)
            ).astype(np.float32)
        else:
            t = (np.arange(length, dtype=np.float64) + (i0 + win_start_s * sr)) / float(sr)
            tone = (amp * np.sin(2.0 * math.pi * 1000.0 * t)).astype(np.float32)

        en = min(edge_n, length // 2)
        if en > 0:
            ramp = 0.5 - 0.5 * np.cos(np.linspace(0.0, math.pi, en, dtype=np.float32))
            tone[:en] *= ramp
            tone[-en:] *= ramp[::-1]
        bleep[i0:i1] = tone
    return bleep


def _build_aresample_filter(audio_start_time=None):
    """Build PTS-aligned aresample filter identical to Step 1 (guarded for high-PTS MPEG-TS)."""
    use_first_pts_zero = True
    if audio_start_time is not None:
        try:
            st = float(audio_start_time)
            if st >= 30.0 or st < -2.0:
                use_first_pts_zero = False
        except Exception:
            pass
    return (
        "aresample=async=1:first_pts=0:max_soft_comp=0"
        if use_first_pts_zero
        else "aresample=async=1:max_soft_comp=0"
    )


class _StderrDrainer:
    """Continuously drains a subprocess stderr pipe on a daemon thread so FFmpeg can NEVER
    deadlock on a full OS pipe buffer (>4 KB of warnings on long movies), while keeping the
    last 16 KB of diagnostic text if FFmpeg exits non-zero.
    """

    def __init__(self, stream, max_chunks=64):
        self._stream = stream
        self._chunks = collections.deque(maxlen=max_chunks)
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        try:
            while True:
                data = self._stream.read(4096)
                if not data:
                    break
                self._chunks.append(data)
        except Exception:
            pass

    def finish(self, timeout=2.0):
        try:
            self._thread.join(timeout=timeout)
        except Exception:
            pass
        return b"".join(self._chunks).decode("utf-8", "replace")


def _lowpass_muffle(sig, sr, cutoff_hz=350.0):
    """Apply a clean zero-phase 350 Hz low-pass filter to muffle vocals (1D or (C, T) float32)."""
    import numpy as np
    from scipy.signal import butter, sosfiltfilt

    orig_1d = (sig.ndim == 1)
    arr = sig[np.newaxis, :] if orig_1d else sig
    T = arr.shape[-1]
    if T < 32 or sr <= 0:
        return (sig * 0.15).astype(np.float32)
    nyq = 0.5 * float(sr)
    wn = max(0.001, min(0.95, float(cutoff_hz) / nyq))
    sos = butter(4, wn, btype="low", output="sos")
    out = np.empty_like(arr, dtype=np.float32)
    for c in range(arr.shape[0]):
        try:
            out[c] = sosfiltfilt(sos, arr[c].astype(np.float64)).astype(np.float32) * 0.45
        except Exception:
            out[c] = (arr[c] * 0.15).astype(np.float32)
    return out[0] if orig_1d else out


def _chunk_has_speech_energy(stereo_44k, sr=44100):
    """Fast lightweight speech-band (180-4000 Hz) RMS check to skip obvious silence/sub-bass."""
    import numpy as np
    mono = stereo_44k.mean(axis=0)
    rms = float(np.sqrt(np.mean(mono * mono)))
    if rms < 5e-4:
        return False
    # Quick coarse decimated FFT (~11 kHz) to check speech-band presence
    sub = mono[::4]
    if sub.size < 256:
        return True
    spec = np.abs(np.fft.rfft(sub))
    freqs = np.fft.rfftfreq(sub.size, d=4.0 / sr)
    sp_mask = (freqs >= 180.0) & (freqs <= 4000.0)
    sp_energy = float(np.mean(spec[sp_mask] ** 2)) if np.any(sp_mask) else 1.0
    total_energy = float(np.mean(spec ** 2)) + 1e-12
    # Skip only if virtually zero energy in speech frequencies
    return (sp_energy / total_energy) > 0.008 or rms > 0.02


def run_extract_vocals_stream(cfg):
    """Stream stereo 44.1 kHz audio directly from FFmpeg stdout into batched FP16 HTDemucs
    and write mono 16 kHz vocals WAV — ZERO 950 MB intermediate raw WAV written to disk!
    """
    import numpy as np
    import torch

    input_media = cfg["input_media"]
    stream_index = int(cfg.get("stream_index", 0))
    output_wav = cfg["output_wav"]
    target_sr = int(cfg.get("target_sr", 16000))
    dialogue_boost = bool(cfg.get("dialogue_boost", False))
    audio_start_time = cfg.get("audio_start_time")
    total_duration = float(cfg.get("total_duration") or 0.0)
    fast_speech_gate = bool(cfg.get("fast_speech_gate", False))
    prog_lo, prog_hi = cfg.get("progress_range", [6, 14])
    ffmpeg_exe = cfg.get("ffmpeg_path") or shutil.which("ffmpeg") or "ffmpeg"

    sep = _load_separator(cfg)
    dev = sep.device
    model_sr = int(sep.sample_rate)
    seg_samples = int(sep.segment_samples)
    ovl_samples = min(44100, seg_samples // 6)
    step_samples = seg_samples - ovl_samples
    batch_size = _choose_batch_size(dev, sep.engine_id)
    use_fp16 = dev.type == "cuda"
    eng_label = sep.display_name

    af_filters = [_build_aresample_filter(audio_start_time)]
    if dialogue_boost:
        af_filters.extend(["highpass=f=80", "lowpass=f=7000", "dynaudnorm=f=150:g=15:p=0.9:m=4.0:t=0.02"])

    dec_cmd = [
        ffmpeg_exe, "-v", "error", "-y",
        "-i", input_media,
        "-map", f"0:a:{stream_index}",
        "-vn", "-sn", "-dn",
        "-af", ",".join(af_filters),
        "-f", "s16le",
        "-acodec", "pcm_s16le",
        "-ar", str(model_sr),
        "-ac", "2",
        "pipe:1",
    ]

    print(
        f"{eng_label} streaming vocal extraction started (batch={batch_size}, fp16={use_fp16}, "
        f"seg={seg_samples/model_sr:.1f}s, zero-temp-wav, gate={fast_speech_gate})...",
        flush=True,
    )

    tmp_out = output_wav + ".tmp"
    dec_proc = None
    frame_bytes = 2 * 2  # stereo int16

    def _read_frames(stream, n_frames):
        need = n_frames * frame_bytes
        buf = bytearray()
        while len(buf) < need:
            piece = stream.read(need - len(buf))
            if not piece:
                break
            buf.extend(piece)
        usable = (len(buf) // frame_bytes) * frame_bytes
        if usable <= 0:
            return np.zeros((2, 0), dtype=np.float32)
        arr = np.frombuffer(buf[:usable], dtype=np.int16).astype(np.float32) / 32768.0
        return arr.reshape(-1, 2).T

    try:
        dec_proc = subprocess.Popen(
            dec_cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            creationflags=SUBPROCESS_FLAGS,
        )
        dec_err_drainer = _StderrDrainer(dec_proc.stderr)

        fade_in = (0.5 - 0.5 * np.cos(np.linspace(0.0, math.pi, ovl_samples, dtype=np.float32)))
        fade_out = 1.0 - fade_in
        est_total_frames = int(total_duration * model_sr) if total_duration > 0 else 0
        prev_tail = None
        carry = np.zeros((2, 0), dtype=np.float32)
        frames_read_total = 0
        chunks_done = 0
        chunks_skipped = 0
        last_pct_logged = -10
        eof = False

        with wave.open(tmp_out, "wb") as wf_out:
            wf_out.setnchannels(1)
            wf_out.setsampwidth(2)
            wf_out.setframerate(target_sr)

            def _flush_mono(mono_m):
                if mono_m.size == 0:
                    return
                out_mono = _resample_np(mono_m, model_sr, target_sr) if model_sr != target_sr else mono_m
                pcm = (np.clip(out_mono, -1.0, 1.0) * 32767.0).astype(np.int16)
                wf_out.writeframes(pcm.tobytes())

            while not eof:
                batch_chunks = []
                batch_meta = []  # (valid_len, is_last, skip_gpu)

                while len(batch_chunks) < batch_size and not eof:
                    need = seg_samples - carry.shape[1]
                    if need > 0:
                        fresh = _read_frames(dec_proc.stdout, need)
                        frames_read_total += fresh.shape[1]
                        if fresh.shape[1] < need:
                            eof = True
                        if fresh.shape[1] > 0:
                            carry = np.concatenate([carry, fresh], axis=1) if carry.shape[1] > 0 else fresh

                    if carry.shape[1] == 0:
                        eof = True
                        break

                    valid_len = min(seg_samples, carry.shape[1])
                    seg = carry[:, :valid_len]
                    is_last = eof and (carry.shape[1] <= seg_samples)
                    if valid_len < seg_samples:
                        seg_padded = np.pad(seg, ((0, 0), (0, seg_samples - valid_len)), mode="constant")
                    else:
                        seg_padded = seg.copy()

                    skip_gpu = fast_speech_gate and (not _chunk_has_speech_energy(seg, model_sr))
                    batch_chunks.append(seg_padded)
                    batch_meta.append((valid_len, is_last, skip_gpu))

                    if is_last:
                        carry = np.zeros((2, 0), dtype=np.float32)
                        break
                    carry = carry[:, step_samples:]

                if not batch_chunks:
                    break

                # Run GPU only on chunks that passed the optional speech gate
                gpu_indices = [i for i, (_, _, skip) in enumerate(batch_meta) if not skip]
                gpu_inputs = [batch_chunks[i] for i in gpu_indices]
                gpu_outputs = sep.separate_batch(gpu_inputs, use_fp16=use_fp16) if gpu_inputs else []
                gpu_map = {orig_i: voc for orig_i, (voc, _acc) in zip(gpu_indices, gpu_outputs)}
                chunks_skipped += (len(batch_chunks) - len(gpu_indices))

                for i, (valid_len, is_last, _skip) in enumerate(batch_meta):
                    if i in gpu_map:
                        vocals_mono = gpu_map[i][:, :valid_len].mean(axis=0)
                    else:
                        vocals_mono = np.zeros(valid_len, dtype=np.float32)

                    if prev_tail is not None:
                        bl = min(len(prev_tail), len(vocals_mono))
                        if bl > 0:
                            if bl == ovl_samples:
                                fi, fo = fade_in, fade_out
                            else:
                                fi = 0.5 - 0.5 * np.cos(np.linspace(0.0, math.pi, bl, dtype=np.float32))
                                fo = 1.0 - fi
                            _flush_mono(prev_tail[:bl] * fo + vocals_mono[:bl] * fi)
                        body = vocals_mono[bl:]
                    else:
                        body = vocals_mono

                    if is_last:
                        _flush_mono(body)
                        prev_tail = None
                    else:
                        if len(body) > ovl_samples:
                            _flush_mono(body[:-ovl_samples])
                            prev_tail = body[-ovl_samples:].copy()
                        else:
                            prev_tail = body.copy()

                    chunks_done += 1

                if est_total_frames > 0:
                    pct = min(100, int((frames_read_total / float(est_total_frames)) * 100))
                    if pct >= last_pct_logged + 10 or eof:
                        last_pct_logged = pct
                        prog = prog_lo + int((pct / 100.0) * (prog_hi - prog_lo))
                        print(f"[PROGRESS] {prog}", flush=True)
                        skip_note = f", {chunks_skipped} non-speech skipped" if chunks_skipped else ""
                        print(f"{eng_label} vocal isolation: {pct}% ({chunks_done} chunks{skip_note})", flush=True)

        dec_rc = dec_proc.wait()
        dec_stderr = dec_err_drainer.finish()
        if dec_rc != 0:
            print(f"ERROR: FFmpeg streaming decode failed (code {dec_rc}): {dec_stderr[-400:]}", flush=True)
            return 1

        os.replace(tmp_out, output_wav)
        print(f"{eng_label} streaming vocal extraction complete: {output_wav}", flush=True)
        return 0
    finally:
        if dec_proc is not None and dec_proc.poll() is None:
            try:
                dec_proc.terminate()
                dec_proc.wait(timeout=3)
            except Exception:
                try:
                    dec_proc.kill()
                except Exception:
                    pass
        try:
            if os.path.exists(tmp_out):
                os.remove(tmp_out)
        except Exception:
            pass
        del sep
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        gc.collect()


def run_extract_vocals(cfg):
    """Extract clean mono 16 kHz vocals WAV from a 44.1 kHz stereo/mono WAV using the configured separator."""
    import numpy as np
    import torch

    input_wav = cfg["input_wav"]
    output_wav = cfg["output_wav"]
    target_sr = int(cfg.get("target_sr", 16000))
    prog_lo, prog_hi = cfg.get("progress_range", [6, 14])

    sep = _load_separator(cfg)
    dev = sep.device
    model_sr = int(sep.sample_rate)
    seg_samples = int(sep.segment_samples)
    ovl_samples = min(44100, seg_samples // 6)  # ~1.0s overlap
    step_samples = seg_samples - ovl_samples
    batch_size = _choose_batch_size(dev, sep.engine_id)
    use_fp16 = dev.type == "cuda"
    eng_label = sep.display_name

    print(
        f"{eng_label} vocal extraction started (batch={batch_size}, fp16={use_fp16}, "
        f"seg={seg_samples/model_sr:.1f}s)...",
        flush=True,
    )

    tmp_out = output_wav + ".tmp"
    try:
        with wave.open(input_wav, "rb") as wf_in:
            n_ch = wf_in.getnchannels()
            sw = wf_in.getsampwidth()
            in_sr = wf_in.getframerate()
            total_in_frames = wf_in.getnframes()
            if sw != 2:
                raise ValueError(f"Expected 16-bit PCM WAV, got {sw * 8}-bit")
            if total_in_frames <= 0:
                raise ValueError("Input WAV has 0 frames")

            # Input window sizes in input_sr units
            seg_in = int(round(seg_samples * in_sr / model_sr))
            step_in = int(round(step_samples * in_sr / model_sr))

            fade_in = (0.5 - 0.5 * np.cos(np.linspace(0.0, math.pi, ovl_samples, dtype=np.float32)))
            fade_out = 1.0 - fade_in

            # Pre-compute chunk plan
            chunk_plan = []
            pos = 0
            while pos < total_in_frames:
                end = min(pos + seg_in, total_in_frames)
                chunk_plan.append((pos, end, end >= total_in_frames))
                if end >= total_in_frames:
                    break
                pos += step_in

            total_chunks = max(1, len(chunk_plan))
            prev_tail = None
            last_pct_logged = -10

            with wave.open(tmp_out, "wb") as wf_out:
                wf_out.setnchannels(1)
                wf_out.setsampwidth(2)
                wf_out.setframerate(target_sr)

                def _flush_mono(mono_m):
                    if mono_m.size == 0:
                        return
                    out_mono = _resample_np(mono_m, model_sr, target_sr) if model_sr != target_sr else mono_m
                    pcm = (np.clip(out_mono, -1.0, 1.0) * 32767.0).astype(np.int16)
                    wf_out.writeframes(pcm.tobytes())

                for b_start in range(0, total_chunks, batch_size):
                    b_plan = chunk_plan[b_start : b_start + batch_size]
                    chunks_44k = []
                    valid_lens = []

                    for pos_i, end_i, _ in b_plan:
                        wf_in.setpos(pos_i)
                        raw = wf_in.readframes(end_i - pos_i)
                        arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
                        if n_ch >= 2:
                            arr = arr.reshape(-1, n_ch).T[:2, :]
                        else:
                            arr = np.vstack([arr, arr])
                        if in_sr != model_sr:
                            arr = _resample_np(arr, in_sr, model_sr)
                        valid_len = arr.shape[1]
                        valid_lens.append(valid_len)
                        if valid_len < seg_samples:
                            arr = np.pad(arr, ((0, 0), (0, seg_samples - valid_len)), mode="constant")
                        elif valid_len > seg_samples:
                            arr = arr[:, :seg_samples]
                            valid_lens[-1] = seg_samples
                        chunks_44k.append(arr)

                    out_batch = sep.separate_batch(chunks_44k, use_fp16=use_fp16)

                    for local_i, (voc_arr, _acc_arr) in enumerate(out_batch):
                        _, _, is_last = b_plan[local_i]
                        valid_len = valid_lens[local_i]
                        vocals_mono = voc_arr[:, :valid_len].mean(axis=0)

                        if prev_tail is not None:
                            bl = min(len(prev_tail), len(vocals_mono))
                            if bl > 0:
                                if bl == ovl_samples:
                                    fi, fo = fade_in, fade_out
                                else:
                                    fi = 0.5 - 0.5 * np.cos(np.linspace(0.0, math.pi, bl, dtype=np.float32))
                                    fo = 1.0 - fi
                                _flush_mono(prev_tail[:bl] * fo + vocals_mono[:bl] * fi)
                            body = vocals_mono[bl:]
                        else:
                            body = vocals_mono

                        if is_last:
                            _flush_mono(body)
                            prev_tail = None
                        else:
                            if len(body) > ovl_samples:
                                _flush_mono(body[:-ovl_samples])
                                prev_tail = body[-ovl_samples:].copy()
                            else:
                                prev_tail = body.copy()

                    done_chunks = min(total_chunks, b_start + len(b_plan))
                    pct = int((done_chunks / total_chunks) * 100)
                    if pct >= last_pct_logged + 10 or done_chunks == total_chunks:
                        last_pct_logged = pct
                        prog = prog_lo + int((pct / 100.0) * (prog_hi - prog_lo))
                        print(f"[PROGRESS] {prog}", flush=True)
                        print(f"{eng_label} vocal isolation: {pct}% ({done_chunks}/{total_chunks} chunks)", flush=True)

        os.replace(tmp_out, output_wav)
        print(f"{eng_label} vocal extraction complete: {output_wav}", flush=True)
        return 0
    finally:
        try:
            if os.path.exists(tmp_out):
                os.remove(tmp_out)
        except Exception:
            pass
        del sep
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        gc.collect()


def _cluster_mute_windows(mute_regions, context_s=2.5, merge_gap_s=2.5, min_win_s=7.8):
    """Group nearby mute regions into context-padded super-windows for HTDemucs.

    Returns list of dicts: {'start_s': float, 'end_s': float, 'mutes': [(s, e, phrase), ...]}
    """
    if not mute_regions:
        return []
    ordered = sorted(mute_regions, key=lambda r: (float(r[0]), float(r[1])))
    windows = []
    for s, e, phrase in ordered:
        s, e = float(s), float(e)
        if e <= s:
            continue
        w_s = max(0.0, s - context_s)
        w_e = e + context_s
        if windows and w_s <= windows[-1]["end_s"] + merge_gap_s:
            windows[-1]["end_s"] = max(windows[-1]["end_s"], w_e)
            windows[-1]["mutes"].append((s, e, phrase))
        else:
            windows.append({"start_s": w_s, "end_s": w_e, "mutes": [(s, e, phrase)]})

    # Ensure each window is at least min_win_s wide when possible (gives HTDemucs full 7.8s context)
    for idx, w in enumerate(windows):
        dur = w["end_s"] - w["start_s"]
        if dur < min_win_s:
            need = min_win_s - dur
            grow_l = min(w["start_s"], need * 0.5)
            w["start_s"] -= grow_l
            w["end_s"] += (need - grow_l)
            # Prevent overlap with previous window
            if idx > 0 and w["start_s"] < windows[idx - 1]["end_s"]:
                shift = windows[idx - 1]["end_s"] - w["start_s"]
                w["start_s"] = windows[idx - 1]["end_s"]
                w["end_s"] += shift

    # Final merge pass in case minimum-length expansion caused adjacent windows to touch
    merged = [windows[0]]
    for w in windows[1:]:
        if w["start_s"] <= merged[-1]["end_s"] + 0.1:
            merged[-1]["end_s"] = max(merged[-1]["end_s"], w["end_s"])
            merged[-1]["mutes"].extend(w["mutes"])
        else:
            merged.append(w)
    return merged


def _separate_stereo_pairs_batched(sep, pairs_44k_list, seg_samples, batch_size, use_fp16=True):
    """Separate multiple stereo 44.1 kHz arrays of equal length in ONE batched GPU pass!

    Returns list of (vocals (2, T), accomp (2, T)).
    """
    import numpy as np

    if not pairs_44k_list:
        return []
    T = pairs_44k_list[0].shape[1]
    if T <= seg_samples:
        pad = seg_samples - T
        inputs = []
        for arr in pairs_44k_list:
            if pad > 0:
                inputs.append(np.pad(arr, ((0, 0), (0, pad)), mode="reflect" if T > 1 else "constant"))
            else:
                inputs.append(arr)
        out_all = []
        for b0 in range(0, len(inputs), batch_size):
            out_all.extend(sep.separate_batch(inputs[b0 : b0 + batch_size], use_fp16=use_fp16))
        return [(voc[:, :T].copy(), acc[:, :T].copy()) for voc, acc in out_all]

    return [
        _separate_stereo_window(sep, arr, seg_samples, batch_size, use_fp16=use_fp16)
        for arr in pairs_44k_list
    ]


def _prepare_window_stems(
    block_ch_t,
    orig_sr,
    channels,
    layout_str,
    sep,
    model_sr,
    seg_samples,
    batch_size,
    use_fp16=True,
):
    """Run separator GPU inference + cross-channel Wiener suppression ONCE for a window."""
    import numpy as np

    T_orig = block_ch_t.shape[1]
    fc_idx, groups, _lfe_indices = _get_channel_groups(channels, layout_str)
    fc_vocal_guide = None
    hard_mute_fc = (fc_idx is not None and channels >= 3)
    fc_ci = None

    remaining_groups = []
    for kind, idxs in groups:
        if kind == "fc" and hard_mute_fc:
            import torch
            fc_ci = idxs[0]
            fc_orig = block_ch_t[fc_ci, :]
            fc_44k = _resample_np(fc_orig, orig_sr, model_sr) if orig_sr != model_sr else fc_orig
            if fc_44k.shape[-1] >= 512:
                win_h = torch.hann_window(2048, dtype=torch.float32)
                S_fc = torch.stft(
                    torch.from_numpy(np.ascontiguousarray(fc_44k, dtype=np.float32)),
                    n_fft=2048,
                    hop_length=512,
                    window=win_h,
                    return_complex=True,
                )
                fc_vocal_guide = (S_fc.real * S_fc.real + S_fc.imag * S_fc.imag).numpy()
        else:
            remaining_groups.append((kind, idxs))

    batch_inputs_44k = []
    group_origs = []
    for kind, idxs in remaining_groups:
        if kind == "pair":
            li, ri = idxs
            pair_orig = block_ch_t[[li, ri], :]
            pair_44k = _resample_np(pair_orig, orig_sr, model_sr) if orig_sr != model_sr else pair_orig
            batch_inputs_44k.append(pair_44k)
            group_origs.append(pair_orig)
        else:
            ci = idxs[0]
            mono_orig = block_ch_t[ci, :]
            mono_44k = _resample_np(mono_orig, orig_sr, model_sr) if orig_sr != model_sr else mono_orig
            batch_inputs_44k.append(np.vstack([mono_44k, mono_44k]))
            group_origs.append(mono_orig)

    separated_list = _separate_stereo_pairs_batched(
        sep, batch_inputs_44k, seg_samples, batch_size, use_fp16=use_fp16
    )

    entries = []
    for (kind, idxs), orig_sig, (voc_44k, acc_44k) in zip(remaining_groups, group_origs, separated_list):
        if kind == "pair":
            li, ri = idxs
            is_front = (li == 0 and ri == 1)
            if hard_mute_fc:
                g_w = 0.50 if is_front else 0.35
                alpha = 4.5 if is_front else 3.5
                pwr = 1.7
            else:
                g_w = 0.0
                alpha = 5.0
                pwr = 1.8

            clean_44k, _ = _wiener_vocal_suppress(
                acc_44k,
                voc_44k,
                sr=model_sr,
                alpha=alpha,
                power=pwr,
                guide_vocal_mag2=fc_vocal_guide,
                guide_weight=g_w if fc_vocal_guide is not None else 0.0,
            )
            clean_orig = _resample_np(clean_44k, model_sr, orig_sr, target_len=T_orig) if orig_sr != model_sr else clean_44k[:, :T_orig]
            entries.append(("pair", idxs, orig_sig, clean_orig, voc_44k))
        else:
            clean_44k, voc_mag2 = _wiener_vocal_suppress(
                acc_44k,
                voc_44k,
                sr=model_sr,
                alpha=5.0,
                power=1.8,
                guide_vocal_mag2=fc_vocal_guide,
                guide_weight=0.35 if fc_vocal_guide is not None else 0.0,
            )
            if kind == "fc" and voc_mag2 is not None:
                fc_vocal_guide = voc_mag2

            clean_mono_44k = clean_44k.mean(axis=0)
            clean_orig = _resample_np(clean_mono_44k, model_sr, orig_sr, target_len=T_orig) if orig_sr != model_sr else clean_mono_44k[:T_orig]
            entries.append((kind, idxs, orig_sig, clean_orig, voc_44k))

    return {
        "fc_idx": fc_idx,
        "hard_mute_fc": hard_mute_fc,
        "fc_ci": fc_ci,
        "model_sr": model_sr,
        "entries": entries,
    }


def _render_window_from_stems(
    block_ch_t,
    stems_cache,
    win_start_s,
    orig_sr,
    channels,
    local_mutes,
    fade_duration,
    mute_mode,
    bleep_style="1000hz",
    custom_bleep_wav=None,
):
    """Blend pre-separated HTDemucs stems with a track's mute envelope & effect (<1 ms CPU)."""
    import numpy as np

    T_orig = block_ch_t.shape[1]
    if T_orig <= 0 or not local_mutes:
        return block_ch_t

    out = block_ch_t.copy()
    env = _build_mute_envelope(T_orig, win_start_s, orig_sr, local_mutes, fade_duration)
    if float(env.max()) <= 0.0:
        return out

    fc_idx = stems_cache["fc_idx"]
    hard_mute_fc = stems_cache["hard_mute_fc"]
    fc_ci = stems_cache["fc_ci"]
    model_sr = stems_cache["model_sr"]

    if hard_mute_fc and fc_ci is not None:
        fc_orig = block_ch_t[fc_ci, :]
        if mute_mode == "ducking":
            target_fc = fc_orig * 0.12
        elif mute_mode == "muffle":
            target_fc = _lowpass_muffle(fc_orig, orig_sr, cutoff_hz=350.0)
        elif mute_mode == "reverse":
            target_fc = fc_orig.copy()
            for m_s, m_e, _ in local_mutes:
                i0 = max(0, int(round((m_s - win_start_s) * orig_sr)))
                i1 = min(T_orig, int(round((m_e - win_start_s) * orig_sr)))
                if i1 > i0:
                    target_fc[i0:i1] = fc_orig[i0:i1][::-1] * 0.65
        else:
            target_fc = np.zeros_like(fc_orig)
        out[fc_ci, :] = fc_orig * (1.0 - env) + target_fc * env

    for kind, idxs, orig_sig, clean_orig, voc_44k in stems_cache["entries"]:
        if kind == "pair":
            li, ri = idxs
            if mute_mode == "ducking":
                target_pair = clean_orig + 0.12 * (orig_sig - clean_orig)
            elif mute_mode == "muffle":
                target_pair = clean_orig + _lowpass_muffle(orig_sig - clean_orig, orig_sr, cutoff_hz=350.0)
            elif mute_mode == "reverse" and not hard_mute_fc:
                voc_orig = _resample_np(voc_44k, model_sr, orig_sr, target_len=T_orig) if orig_sr != model_sr else voc_44k[:, :T_orig]
                rev_voc = np.zeros_like(voc_orig)
                for m_s, m_e, _ in local_mutes:
                    i0 = max(0, int(round((m_s - win_start_s) * orig_sr)))
                    i1 = min(T_orig, int(round((m_e - win_start_s) * orig_sr)))
                    if i1 > i0:
                        rev_voc[:, i0:i1] = voc_orig[:, i0:i1][:, ::-1] * 0.65
                target_pair = clean_orig + rev_voc
            else:
                target_pair = clean_orig

            out[li, :] = orig_sig[0] * (1.0 - env) + target_pair[0] * env
            out[ri, :] = orig_sig[1] * (1.0 - env) + target_pair[1] * env
        else:
            ci = idxs[0]
            if mute_mode == "ducking":
                target_mono = clean_orig + 0.12 * (orig_sig - clean_orig)
            elif mute_mode == "muffle":
                target_mono = clean_orig + _lowpass_muffle(orig_sig - clean_orig, orig_sr, cutoff_hz=350.0)
            elif mute_mode == "reverse":
                voc_mono = (
                    _resample_np(voc_44k.mean(axis=0), model_sr, orig_sr, target_len=T_orig)
                    if orig_sr != model_sr
                    else voc_44k.mean(axis=0)[:T_orig]
                )
                rev_voc = np.zeros_like(voc_mono)
                for m_s, m_e, _ in local_mutes:
                    i0 = max(0, int(round((m_s - win_start_s) * orig_sr)))
                    i1 = min(T_orig, int(round((m_e - win_start_s) * orig_sr)))
                    if i1 > i0:
                        rev_voc[i0:i1] = voc_mono[i0:i1][::-1] * 0.65
                target_mono = clean_orig + rev_voc
            else:
                target_mono = clean_orig

            out[ci, :] = orig_sig * (1.0 - env) + target_mono * env

    if mute_mode == "bleep":
        bleep = _build_bleep_signal(
            T_orig, win_start_s, orig_sr, local_mutes,
            bleep_style=bleep_style, custom_bleep_wav=custom_bleep_wav,
        )
        if fc_idx is not None:
            out[fc_idx, :] = np.clip(out[fc_idx, :] + bleep, -1.0, 1.0)
        elif channels >= 2:
            out[0, :] = np.clip(out[0, :] + bleep, -1.0, 1.0)
            out[1, :] = np.clip(out[1, :] + bleep, -1.0, 1.0)
        else:
            out[0, :] = np.clip(out[0, :] + bleep, -1.0, 1.0)

    return np.clip(out, -1.0, 1.0)


def _process_multichannel_window(
    block_ch_t,
    win_start_s,
    orig_sr,
    channels,
    layout_str,
    local_mutes,
    fade_duration,
    mute_mode,
    sep,
    model_sr,
    seg_samples,
    batch_size,
    use_fp16=True,
    bleep_style="1000hz",
    custom_bleep_wav=None,
):
    """Surgically remove vocals inside local_mutes across ALL non-LFE channels of a window."""
    if block_ch_t.shape[1] <= 0 or not local_mutes:
        return block_ch_t
    stems_cache = _prepare_window_stems(
        block_ch_t, orig_sr, channels, layout_str,
        sep, model_sr, seg_samples, batch_size, use_fp16=use_fp16,
    )
    return _render_window_from_stems(
        block_ch_t, stems_cache, win_start_s, orig_sr, channels, local_mutes,
        fade_duration, mute_mode, bleep_style=bleep_style, custom_bleep_wav=custom_bleep_wav,
    )


def run_mute_vocals(cfg):
    """Stream-decode selected movie audio track ONCE, surgically vocal-mute ONLY the mute windows
    with the configured separation engine + cross-channel Wiener suppression, and encode 1 or N
    version tracks in parallel!
    """
    import numpy as np
    import torch

    input_media = cfg["input_media"]
    stream_index = int(cfg.get("stream_index", 0))
    channels = int(cfg.get("channels", 2))
    sample_rate = int(cfg.get("sample_rate", 48000))
    layout_str = (cfg.get("channel_layout") or "").strip()
    encoder = cfg.get("encoder", "aac")
    bitrate = cfg.get("bitrate")
    fade_duration = float(cfg.get("fade_duration", 0.15))
    mute_mode = (cfg.get("mute_mode") or "silence").strip().lower()
    bleep_style = (cfg.get("bleep_style") or "1000hz").strip().lower()
    custom_bleep_wav = cfg.get("custom_bleep_wav")
    total_duration = float(cfg.get("total_duration") or 0.0)
    prog_lo, prog_hi = cfg.get("progress_range", [75, 92])

    # Normalize single-track or multi-version output specs into one unified list
    output_tracks = cfg.get("output_tracks")
    if not output_tracks:
        output_tracks = [{
            "output_audio": cfg["output_audio"],
            "mute_regions": cfg.get("mute_regions") or [],
        }]

    union_regions = []
    for t_spec in output_tracks:
        for r in (t_spec.get("mute_regions") or []):
            union_regions.append(r)

    if not union_regions:
        print("INFO: No mute windows to process.", flush=True)
        return 0

    sep = _load_separator(cfg)
    dev = sep.device
    model_sr = int(sep.sample_rate)
    seg_samples = int(sep.segment_samples)
    batch_size = _choose_batch_size(dev, sep.engine_id)
    use_fp16 = dev.type == "cuda"
    eng_label = sep.display_name
    min_win_s = max(4.0, seg_samples / float(model_sr))

    windows = _cluster_mute_windows(union_regions, min_win_s=min_win_s)
    if not windows:
        print("INFO: No mute windows to process.", flush=True)
        return 0

    # Build per-window sample bounds & per-track local mutes
    win_specs = []
    for w in windows:
        s_idx = max(0, int(round(w["start_s"] * sample_rate)))
        e_idx = max(s_idx + 1, int(round(w["end_s"] * sample_rate)))
        w_s = s_idx / float(sample_rate)
        w_e = e_idx / float(sample_rate)
        per_track_mutes = []
        for t_spec in output_tracks:
            tm = [
                (float(ms), float(me), str(mp))
                for ms, me, mp in (t_spec.get("mute_regions") or [])
                if float(me) > w_s and float(ms) < w_e
            ]
            per_track_mutes.append(tm)
        win_specs.append({
            "s_idx": s_idx,
            "e_idx": e_idx,
            "start_s": w_s,
            "per_track_mutes": per_track_mutes,
        })

    print(
        f"{eng_label} Surgical Vocal Mute: {len(output_tracks)} track(s), {len(win_specs)} window(s) "
        f"({channels}ch {layout_str or 'default'} @ {sample_rate} Hz, mode={mute_mode}, encoder={encoder})...",
        flush=True,
    )

    ffmpeg_exe = cfg.get("ffmpeg_path") or shutil.which("ffmpeg") or "ffmpeg"

    dec_cmd = [
        ffmpeg_exe, "-v", "error", "-y",
        "-i", input_media,
        "-map", f"0:a:{stream_index}",
        "-vn", "-sn", "-dn",
        "-af", _build_aresample_filter(cfg.get("audio_start_time")),
        "-f", "f32le",
        "-acodec", "pcm_f32le",
        "-ar", str(sample_rate),
        "-ac", str(channels),
        "pipe:1",
    ]

    def _make_enc_cmd(out_path):
        cmd = [
            ffmpeg_exe, "-v", "error", "-y",
            "-f", "f32le",
            "-ar", str(sample_rate),
            "-ac", str(channels),
        ]
        if layout_str:
            cmd.extend(["-channel_layout", layout_str])
        cmd.extend(["-i", "pipe:0", "-c:a", encoder])
        if bitrate:
            cmd.extend(["-b:a", str(int(bitrate))])
        if encoder == "libopus" and channels > 2:
            cmd.extend(["-mapping_family", "1"])
        cmd.append(out_path)
        return cmd

    dec_proc = None
    enc_procs = []
    frame_bytes = channels * 4
    chunk_frames = sample_rate

    def _read_exact_frames(stream, n_frames):
        need = n_frames * frame_bytes
        buf = bytearray()
        while len(buf) < need:
            piece = stream.read(need - len(buf))
            if not piece:
                break
            buf.extend(piece)
        usable = (len(buf) // frame_bytes) * frame_bytes
        return bytes(buf[:usable]), usable // frame_bytes

    try:
        dec_proc = subprocess.Popen(
            dec_cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            creationflags=SUBPROCESS_FLAGS,
        )
        dec_err_drainer = _StderrDrainer(dec_proc.stderr)
        enc_err_drainers = []
        for t_spec in output_tracks:
            ep = subprocess.Popen(
                _make_enc_cmd(t_spec["output_audio"]),
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                creationflags=SUBPROCESS_FLAGS,
            )
            enc_procs.append(ep)
            enc_err_drainers.append(_StderrDrainer(ep.stderr))

        cur_frame = 0
        win_ptr = 0
        n_wins = len(win_specs)
        total_est_frames = int(total_duration * sample_rate) if total_duration > 0 else 0
        last_prog = prog_lo - 1

        while True:
            if win_ptr < n_wins:
                w = win_specs[win_ptr]
                if cur_frame < w["s_idx"]:
                    to_copy = min(chunk_frames, w["s_idx"] - cur_frame)
                    raw, got = _read_exact_frames(dec_proc.stdout, to_copy)
                    if got <= 0:
                        break
                    for ep in enc_procs:
                        ep.stdin.write(raw)
                    cur_frame += got
                else:
                    need_frames = max(1, w["e_idx"] - cur_frame)
                    raw, got = _read_exact_frames(dec_proc.stdout, need_frames)
                    if got <= 0:
                        break
                    arr = np.frombuffer(raw, dtype=np.float32).reshape(got, channels).T
                    win_s_actual = cur_frame / float(sample_rate)

                    # Separate stems ONCE per window on GPU, then blend per-track envelopes (<1 ms CPU)!
                    stems_cache = None
                    if any(w["per_track_mutes"]):
                        stems_cache = _prepare_window_stems(
                            arr,
                            sample_rate,
                            channels,
                            layout_str,
                            sep,
                            model_sr,
                            seg_samples,
                            batch_size,
                            use_fp16=use_fp16,
                        )
                    rendered_cache = {}
                    for t_idx, ep in enumerate(enc_procs):
                        tm = w["per_track_mutes"][t_idx]
                        if not tm or stems_cache is None:
                            ep.stdin.write(raw)
                            continue
                        cache_key = tuple((round(ms, 3), round(me, 3)) for ms, me, _ in tm)
                        if cache_key not in rendered_cache:
                            proc_arr = _render_window_from_stems(
                                arr,
                                stems_cache,
                                win_s_actual,
                                sample_rate,
                                channels,
                                tm,
                                fade_duration,
                                mute_mode,
                                bleep_style=bleep_style,
                                custom_bleep_wav=custom_bleep_wav,
                            )
                            rendered_cache[cache_key] = np.ascontiguousarray(proc_arr.T, dtype=np.float32).tobytes()
                        ep.stdin.write(rendered_cache[cache_key])

                    cur_frame += got
                    win_ptr += 1
                    print(
                        f"{eng_label} vocal-muted window {win_ptr}/{n_wins} ({w['start_s']:.1f}s)",
                        flush=True,
                    )
            else:
                raw, got = _read_exact_frames(dec_proc.stdout, chunk_frames * 2)
                if got <= 0:
                    break
                for ep in enc_procs:
                    ep.stdin.write(raw)
                cur_frame += got

            if total_est_frames > 0:
                frac = min(1.0, cur_frame / float(total_est_frames))
                prog = prog_lo + int(frac * (prog_hi - prog_lo))
                if prog > last_prog:
                    last_prog = prog
                    print(f"[PROGRESS] {prog}", flush=True)

        for ep in enc_procs:
            ep.stdin.close()
        dec_rc = dec_proc.wait()
        dec_stderr = dec_err_drainer.finish()
        enc_rcs = []
        for ep, dr in zip(enc_procs, enc_err_drainers):
            erc = ep.wait()
            e_err = dr.finish()
            enc_rcs.append((erc, e_err))

        if dec_rc != 0:
            print(f"ERROR: FFmpeg audio decode failed (code {dec_rc}): {dec_stderr[-400:]}", flush=True)
            return 1
        for erc, e_err in enc_rcs:
            if erc != 0:
                print(f"ERROR: FFmpeg audio encode failed (code {erc}): {e_err[-400:]}", flush=True)
                return 1

        print(f"{eng_label} surgical vocal muting complete ({cur_frame / float(sample_rate):.1f}s processed).", flush=True)
        return 0
    finally:
        for p in ([dec_proc] + enc_procs):
            if p is not None and p.poll() is None:
                try:
                    p.terminate()
                    p.wait(timeout=3)
                except Exception:
                    try:
                        p.kill()
                    except Exception:
                        pass
        del sep
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        gc.collect()


def _write_stereo_pcm16_wav(wf_out, arr_2ch):
    import numpy as np

    if arr_2ch.shape[1] == 0:
        return
    clipped = np.clip(arr_2ch.T, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype("<i2")
    wf_out.writeframes(pcm.tobytes())


def run_separate_stems(cfg):
    """Export stereo 44.1 kHz dialogue_wav and accompaniment bed_wav (windowed optional)."""
    import numpy as np
    import torch

    input_media = cfg["input_media"]
    stream_index = int(cfg.get("stream_index", 0))
    dialogue_wav = cfg["dialogue_wav"]
    bed_wav = cfg["bed_wav"]
    start_sec = cfg.get("start_sec")
    end_sec = cfg.get("end_sec")
    audio_start_time = cfg.get("audio_start_time")
    total_duration = float(cfg.get("total_duration") or 0.0)
    prog_lo, prog_hi = cfg.get("progress_range", [5, 35])
    ffmpeg_exe = cfg.get("ffmpeg_path") or shutil.which("ffmpeg") or "ffmpeg"

    sep = _load_separator(cfg)
    dev = sep.device
    model_sr = int(sep.sample_rate)
    seg_samples = int(sep.segment_samples)
    ovl_samples = min(44100, seg_samples // 6)
    step_samples = seg_samples - ovl_samples
    batch_size = _choose_batch_size(dev, sep.engine_id)
    use_fp16 = dev.type == "cuda"

    dec_cmd = [ffmpeg_exe, "-nostdin", "-protocol_whitelist", "file,pipe", "-v", "error", "-y"]
    est_dur = total_duration
    if start_sec is not None and float(start_sec) > 0:
        dec_cmd.extend(["-ss", f"{float(start_sec):.3f}"])
        if end_sec is None and total_duration > float(start_sec):
            est_dur = total_duration - float(start_sec)
    dec_cmd.extend(["-i", input_media])
    if end_sec is not None:
        s0 = max(0.0, float(start_sec or 0.0))
        win_dur = max(0.1, float(end_sec) - s0)
        dec_cmd.extend(["-t", f"{win_dur:.3f}"])
        est_dur = win_dur
    dec_cmd.extend([
        "-map", f"0:a:{stream_index}",
        "-vn", "-sn", "-dn",
        "-af", _build_aresample_filter(None if start_sec else audio_start_time),
        "-f", "f32le", "-acodec", "pcm_f32le", "-ar", str(model_sr), "-ac", "2", "pipe:1",
    ])

    d_stem, d_ext = os.path.splitext(dialogue_wav)
    b_stem, b_ext = os.path.splitext(bed_wav)
    tmp_dlg = f"{d_stem}.tmp{d_ext or '.wav'}"
    tmp_bed = f"{b_stem}.tmp{b_ext or '.wav'}"
    frame_bytes = 2 * 4
    est_frames = int(est_dur * model_sr) if est_dur > 0 else 0
    dec_proc = None
    dec_err_drainer = None

    def _read_f32_frames(stream, n_frames):
        need = n_frames * frame_bytes
        buf = bytearray()
        while len(buf) < need:
            piece = stream.read(need - len(buf))
            if not piece:
                break
            buf.extend(piece)
        usable = (len(buf) // frame_bytes) * frame_bytes
        if usable <= 0:
            return np.zeros((2, 0), dtype=np.float32)
        return np.frombuffer(buf[:usable], dtype="<f4").reshape(-1, 2).T.copy()

    print(f"{sep.display_name} stem export started (sr={model_sr}, batch={batch_size})...", flush=True)
    try:
        dec_proc = subprocess.Popen(
            dec_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=SUBPROCESS_FLAGS
        )
        dec_err_drainer = _StderrDrainer(dec_proc.stderr)
        fade_in = 0.5 - 0.5 * np.cos(np.linspace(0.0, math.pi, ovl_samples, dtype=np.float32))
        fade_out = 1.0 - fade_in
        prev_dlg_tail = None
        prev_bed_tail = None
        carry = np.zeros((2, 0), dtype=np.float32)
        frames_done = 0
        last_pct = -10

        with wave.open(tmp_dlg, "wb") as wf_d, wave.open(tmp_bed, "wb") as wf_b:
            for wf in (wf_d, wf_b):
                wf.setnchannels(2)
                wf.setsampwidth(2)
                wf.setframerate(model_sr)

            eof = False
            while not eof:
                need = max(0, seg_samples - carry.shape[1])
                raw = _read_f32_frames(dec_proc.stdout, need) if need > 0 else np.zeros((2, 0), dtype=np.float32)
                if raw.shape[1] < need:
                    eof = True
                block = raw if carry.shape[1] == 0 else np.concatenate([carry, raw], axis=1)
                valid_len = block.shape[1]
                if valid_len == 0:
                    break
                inp = block if valid_len == seg_samples else np.pad(block, ((0, 0), (0, seg_samples - valid_len)))
                voc, acc = sep.separate_batch([inp], use_fp16=use_fp16)[0]
                voc = voc[:, :valid_len]
                acc = acc[:, :valid_len]

                if prev_dlg_tail is not None and prev_bed_tail is not None and valid_len >= ovl_samples:
                    voc_ovl = prev_dlg_tail * fade_out + voc[:, :ovl_samples] * fade_in
                    acc_ovl = prev_bed_tail * fade_out + acc[:, :ovl_samples] * fade_in
                    _write_stereo_pcm16_wav(wf_d, voc_ovl)
                    _write_stereo_pcm16_wav(wf_b, acc_ovl)
                    body_start = ovl_samples
                else:
                    body_start = 0

                if eof or valid_len <= ovl_samples:
                    _write_stereo_pcm16_wav(wf_d, voc[:, body_start:])
                    _write_stereo_pcm16_wav(wf_b, acc[:, body_start:])
                    prev_dlg_tail = None
                    prev_bed_tail = None
                    carry = np.zeros((2, 0), dtype=np.float32)
                else:
                    body_end = valid_len - ovl_samples
                    _write_stereo_pcm16_wav(wf_d, voc[:, body_start:body_end])
                    _write_stereo_pcm16_wav(wf_b, acc[:, body_start:body_end])
                    prev_dlg_tail = voc[:, body_end:].copy()
                    prev_bed_tail = acc[:, body_end:].copy()
                    carry = block[:, step_samples:].copy()

                frames_done += valid_len if eof else step_samples
                if est_frames > 0:
                    pct = prog_lo + int(min(1.0, frames_done / float(est_frames)) * (prog_hi - prog_lo))
                    if pct >= last_pct + 4:
                        last_pct = pct
                        print(f"[PROGRESS] {max(prog_lo, min(prog_hi, pct))}", flush=True)

        rc = dec_proc.wait()
        err_txt = dec_err_drainer.finish() if dec_err_drainer else ""
        if rc != 0:
            print(f"ERROR: Stem separation decode failed (code {rc}): {err_txt[-400:]}", flush=True)
            return 1
        os.replace(tmp_dlg, dialogue_wav)
        os.replace(tmp_bed, bed_wav)
        print(f"{sep.display_name} stem export complete.", flush=True)
        return 0
    finally:
        if dec_proc is not None and dec_proc.poll() is None:
            dec_proc.terminate()
            try:
                dec_proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                dec_proc.kill()
        for tp in (tmp_dlg, tmp_bed):
            if os.path.exists(tp):
                try:
                    os.remove(tp)
                except OSError:
                    pass
        del sep
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        gc.collect()


def main():
    if len(sys.argv) < 2:
        print("Usage: demucs_worker.py <job_config.json>", flush=True)
        return 2
    cfg_path = sys.argv[1]
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    mode = (cfg.get("mode") or "").strip().lower()
    if mode == "extract_vocals":
        return run_extract_vocals(cfg)
    if mode == "extract_vocals_stream":
        return run_extract_vocals_stream(cfg)
    if mode == "mute_vocals":
        return run_mute_vocals(cfg)
    if mode == "separate_stems":
        return run_separate_stems(cfg)
    print(f"ERROR: Unknown demucs_worker mode: {mode}", flush=True)
    return 2


if __name__ == "__main__":
    sys.exit(main())
