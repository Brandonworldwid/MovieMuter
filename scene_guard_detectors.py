"""Pure NumPy detectors, NMS, strobe analysis, and scene merging for Visual Scene Guard.

Zero FFmpeg or ONNX Runtime imports so all math and boundary rules are fast and
unit-testable anywhere NumPy is available.
"""

from __future__ import annotations

from typing import Any

import numpy as np

NUDENET_CLASSES: tuple[str, ...] = (
    "FEMALE_GENITALIA_COVERED", "FACE_FEMALE", "BUTTOCKS_EXPOSED", "FEMALE_BREAST_EXPOSED",
    "FEMALE_GENITALIA_EXPOSED", "MALE_BREAST_EXPOSED", "ANUS_EXPOSED", "FEET_EXPOSED",
    "BELLY_COVERED", "FEET_COVERED", "ARMPITS_COVERED", "ARMPITS_EXPOSED",
    "FACE_MALE", "BELLY_EXPOSED", "MALE_GENITALIA_EXPOSED", "ANUS_COVERED",
    "FEMALE_BREAST_COVERED", "BUTTOCKS_COVERED",
)

_EXPOSED_EXPLICIT = frozenset({
    "FEMALE_GENITALIA_EXPOSED", "MALE_GENITALIA_EXPOSED", "FEMALE_BREAST_EXPOSED",
    "BUTTOCKS_EXPOSED", "ANUS_EXPOSED",
})

_STRICT_CLASSES = _EXPOSED_EXPLICIT | frozenset({
    "FEMALE_GENITALIA_COVERED", "FEMALE_BREAST_COVERED", "BUTTOCKS_COVERED", "ANUS_COVERED",
})

SENSITIVITY_PRESETS: dict[str, dict[str, Any]] = {
    "strict": {
        "nudity_conf": 0.35,
        "violence_conf": 0.60,
        "strobe_flashes_per_sec": 3,
        "nudity_classes": _STRICT_CLASSES,
        "min_consecutive_hits": 1,
    },
    "balanced": {
        "nudity_conf": 0.50,
        "violence_conf": 0.72,
        "strobe_flashes_per_sec": 3,
        "nudity_classes": _EXPOSED_EXPLICIT,
        "min_consecutive_hits": 1,
    },
    "mild": {
        "nudity_conf": 0.65,
        "violence_conf": 0.85,
        "strobe_flashes_per_sec": 4,
        "nudity_classes": _EXPOSED_EXPLICIT,
        "min_consecutive_hits": 2,
    },
}


def get_sensitivity_preset(name: str | None) -> dict[str, Any]:
    """Return a validated sensitivity preset config (defaults to 'balanced')."""
    key = (name or "balanced").strip().lower()
    return SENSITIVITY_PRESETS.get(key, SENSITIVITY_PRESETS["balanced"])


def _resize_rgb_bilinear(img: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """Fast vectorized bilinear resize for uint8/float HWC RGB arrays."""
    in_h, in_w = img.shape[:2]
    if in_h == out_h and in_w == out_w:
        return img.astype(np.float32, copy=False)
    y = np.linspace(0, max(in_h - 1, 0), out_h, dtype=np.float32)
    x = np.linspace(0, max(in_w - 1, 0), out_w, dtype=np.float32)
    y0 = np.floor(y).astype(np.int32)
    x0 = np.floor(x).astype(np.int32)
    y1 = np.minimum(y0 + 1, in_h - 1)
    x1 = np.minimum(x0 + 1, in_w - 1)
    wy = (y - y0)[:, None, None]
    wx = (x - x0)[None, :, None]
    src = img.astype(np.float32, copy=False)
    top = src[y0][:, x0] * (1.0 - wx) + src[y0][:, x1] * wx
    bot = src[y1][:, x0] * (1.0 - wx) + src[y1][:, x1] * wx
    return top * (1.0 - wy) + bot * wy


def preprocess_nudenet(rgb_hwc: np.ndarray, input_size: int = 320) -> tuple[np.ndarray, float, int, int]:
    """Letterbox RGB HWC image to square NCHW float32 [1, 3, S, S] in [0, 1]."""
    h, w = rgb_hwc.shape[:2]
    scale = min(input_size / float(w), input_size / float(h))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = _resize_rgb_bilinear(rgb_hwc, new_h, new_w)
    pad_x = (input_size - new_w) // 2
    pad_y = (input_size - new_h) // 2
    canvas = np.zeros((input_size, input_size, 3), dtype=np.float32)
    canvas[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = resized * (1.0 / 255.0)
    tensor = np.transpose(canvas, (2, 0, 1))[None, ...].astype(np.float32, copy=False)
    return tensor, scale, pad_x, pad_y


def _box_iou_xywh(a: list[float], b: list[float]) -> float:
    ax1, ay1 = a[0], a[1]
    ax2, ay2 = ax1 + a[2], ay1 + a[3]
    bx1, by1 = b[0], b[1]
    bx2, by2 = bx1 + b[2], by1 + b[3]
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    union = max(a[2] * a[3] + b[2] * b[3] - inter, 1e-9)
    return inter / union


def _class_aware_nms(dets: list[dict[str, Any]], iou_thresh: float) -> list[dict[str, Any]]:
    kept: list[dict[str, Any]] = []
    by_label: dict[str, list[dict[str, Any]]] = {}
    for d in dets:
        by_label.setdefault(d["label"], []).append(d)
    for items in by_label.values():
        items.sort(key=lambda x: x["score"], reverse=True)
        chosen: list[dict[str, Any]] = []
        for cand in items:
            if all(_box_iou_xywh(cand["box"], prev["box"]) < iou_thresh for prev in chosen):
                chosen.append(cand)
        kept.extend(chosen)
    kept.sort(key=lambda x: x["score"], reverse=True)
    return kept


def decode_nudenet_output(
    raw_out: np.ndarray,
    orig_w: int,
    orig_h: int,
    input_size: int,
    scale: float,
    pad_x: int,
    pad_y: int,
    allowed_classes: set[str] | frozenset[str],
    conf_thresh: float,
    iou_thresh: float = 0.45,
) -> list[dict[str, Any]]:
    """Decode NudeNet YOLOv8 [1, 22, N] output into normalized [x, y, w, h] boxes."""
    arr = np.asarray(raw_out, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[0]
    if arr.ndim != 2:
        return []
    n_attrs = 4 + len(NUDENET_CLASSES)
    if arr.shape[0] == n_attrs:
        preds = arr.T
    elif arr.shape[1] == n_attrs:
        preds = arr
    else:
        return []

    scores = preds[:, 4:]
    cls_ids = np.argmax(scores, axis=1)
    max_scores = scores[np.arange(len(preds)), cls_ids]
    keep_idx = np.flatnonzero(max_scores >= float(conf_thresh))
    if keep_idx.size == 0:
        return []

    inv_scale = 1.0 / max(float(scale), 1e-6)
    dets: list[dict[str, Any]] = []
    for idx in keep_idx:
        label = NUDENET_CLASSES[int(cls_ids[idx])]
        if label not in allowed_classes:
            continue
        cx, cy, bw, bh = preds[idx, :4]
        x1 = max(0.0, min(float(orig_w), (float(cx - bw * 0.5) - pad_x) * inv_scale))
        y1 = max(0.0, min(float(orig_h), (float(cy - bh * 0.5) - pad_y) * inv_scale))
        x2 = max(0.0, min(float(orig_w), (float(cx + bw * 0.5) - pad_x) * inv_scale))
        y2 = max(0.0, min(float(orig_h), (float(cy + bh * 0.5) - pad_y) * inv_scale))
        nw, nh = (x2 - x1) / max(float(orig_w), 1.0), (y2 - y1) / max(float(orig_h), 1.0)
        if nw <= 0.005 or nh <= 0.005:
            continue
        dets.append({
            "label": label,
            "score": round(float(max_scores[idx]), 4),
            "box": [round(x1 / max(float(orig_w), 1.0), 4), round(y1 / max(float(orig_h), 1.0), 4), round(nw, 4), round(nh, 4)],
        })
    return _class_aware_nms(dets, float(iou_thresh))


def preprocess_vit_violence(rgb_hwc: np.ndarray, size: int = 224) -> np.ndarray:
    """Resize RGB HWC image to [1, 3, size, size] float32 normalized to [-1, 1]."""
    resized = _resize_rgb_bilinear(rgb_hwc, size, size)
    normed = (resized * (1.0 / 255.0) - 0.5) / 0.5
    return np.transpose(normed, (2, 0, 1))[None, ...].astype(np.float32, copy=False)


def decode_vit_violence_output(logits: np.ndarray, violence_idx: int = 1) -> float:
    """Apply numerically stable softmax to ViT logits and return violence probability."""
    vec = np.asarray(logits, dtype=np.float64).reshape(-1)
    if vec.size <= violence_idx:
        return 0.0
    shifted = vec - np.max(vec)
    exps = np.exp(shifted)
    denom = float(np.sum(exps))
    if denom <= 0.0 or not np.isfinite(denom):
        return 0.0
    return round(float(exps[violence_idx] / denom), 4)


def _relative_luma_and_red(rgb_hwc: np.ndarray) -> tuple[float, float]:
    """Compute ITU-R BT.1702 / sRGB mean relative luminance and saturated red metric."""
    rgb = np.clip(rgb_hwc.astype(np.float32) * (1.0 / 255.0), 0.0, 1.0)
    lin = np.where(rgb <= 0.04045, rgb / 12.92, np.power((rgb + 0.055) / 1.055, 2.4))
    luma = 0.2126 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.0722 * lin[..., 2]
    r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]
    denom = np.maximum(r + g + b, 1e-6)
    sat_red = np.where((r / denom) >= 0.80, np.maximum(0.0, r - g - b) * 3.2, 0.0)
    return float(np.mean(luma)), float(np.mean(sat_red))


def detect_strobe_events(
    frames_rgb_small: list[tuple[float, np.ndarray]],
    flash_luma_delta: float = 0.10,
    red_delta: float = 0.20,
    min_flashes_per_sec: int = 3,
) -> list[dict[str, Any]]:
    """Detect WCAG 2.3.1 / BT.1702 luminance and saturated-red flashes (>=N/sec)."""
    if len(frames_rgb_small) < 4:
        return []
    stats = [(float(t), *_relative_luma_and_red(f)) for t, f in frames_rgb_small]
    flash_times: list[tuple[float, float]] = []
    luma_dir = 0
    red_dir = 0
    for i in range(1, len(stats)):
        t_cur, l_cur, r_cur = stats[i]
        _, l_prev, r_prev = stats[i - 1]
        dl = l_cur - l_prev
        dr = r_cur - r_prev
        low_luma_ok = min(l_cur, l_prev) < 0.80
        triggered = False
        strength = 0.0
        if abs(dl) >= flash_luma_delta and low_luma_ok:
            cur_dir = 1 if dl > 0 else -1
            if luma_dir != 0 and cur_dir != luma_dir:
                triggered = True
                strength = max(strength, min(1.0, abs(dl) / max(flash_luma_delta * 3.0, 1e-6)))
            luma_dir = cur_dir
        if abs(dr) >= red_delta:
            cur_rdir = 1 if dr > 0 else -1
            if red_dir != 0 and cur_rdir != red_dir:
                triggered = True
                strength = max(strength, min(1.0, abs(dr) / max(red_delta * 2.5, 1e-6)))
            red_dir = cur_rdir
        if triggered:
            flash_times.append((t_cur, round(max(0.55, strength), 3)))

    events: list[dict[str, Any]] = []
    left = 0
    for right in range(len(flash_times)):
        while flash_times[right][0] - flash_times[left][0] > 1.0:
            left += 1
        # A flash = pair of opposing transitions; N flashes ~= 2*N - 1 reversals
        if (right - left + 1) >= max(2, int(min_flashes_per_sec) * 2 - 1):
            t_cur = flash_times[right][0]
            conf = max(c for _, c in flash_times[left : right + 1])
            events.append({
                "time": round(t_cur, 2),
                "category": "strobe",
                "label": "FLASHING_STROBE",
                "confidence": round(float(conf), 3),
                "boxes": [],
            })
    return events


def _union_padded_box(boxes: list[list[float]], margin_frac: float = 0.12) -> list[float] | None:
    if not boxes:
        return None
    x1 = min(b[0] for b in boxes)
    y1 = min(b[1] for b in boxes)
    x2 = max(b[0] + b[2] for b in boxes)
    y2 = max(b[1] + b[3] for b in boxes)
    pad_x = max(0.02, (x2 - x1) * margin_frac)
    pad_y = max(0.02, (y2 - y1) * margin_frac)
    ux1, uy1 = max(0.0, x1 - pad_x), max(0.0, y1 - pad_y)
    ux2, uy2 = min(1.0, x2 + pad_x), min(1.0, y2 + pad_y)
    return [round(ux1, 4), round(uy1, 4), round(max(0.01, ux2 - ux1), 4), round(max(0.01, uy2 - uy1), 4)]


def merge_frame_hits_to_scenes(
    hits: list[dict[str, Any]],
    merge_gap_sec: float = 3.0,
    pad_before: float = 1.0,
    pad_after: float = 1.5,
    duration: float = 0.0,
    default_action: str = "auto",
) -> list[dict[str, Any]]:
    """Group frame hits by category into padded scene records with union boxes."""
    if not hits:
        return []
    grouped: dict[str, list[dict[str, Any]]] = {}
    for h in hits:
        grouped.setdefault(str(h["category"]), []).append(h)

    raw_scenes: list[dict[str, Any]] = []
    for cat, items in grouped.items():
        items.sort(key=lambda x: float(x["time"]))
        clusters: list[list[dict[str, Any]]] = [[items[0]]]
        for item in items[1:]:
            if float(item["time"]) - float(clusters[-1][-1]["time"]) <= float(merge_gap_sec):
                clusters[-1].append(item)
            else:
                clusters.append([item])
        for cluster in clusters:
            peak = max(cluster, key=lambda x: float(x.get("confidence", 0.0)))
            all_boxes = [b for it in cluster for b in (it.get("boxes") or [])]
            union = _union_padded_box(all_boxes)
            start = max(0.0, float(cluster[0]["time"]) - float(pad_before))
            end = float(cluster[-1]["time"]) + float(pad_after)
            if duration > 0.0:
                end = min(float(duration), max(start + 0.5, end))
            if default_action == "auto":
                action = "box_blur" if (cat == "nudity" and union is not None) else "full_blur"
            elif default_action == "box_blur" and union is None:
                action = "full_blur"
            else:
                action = default_action
            raw_scenes.append({
                "category": cat,
                "label": str(peak.get("label") or cat.upper()),
                "start": round(start, 2),
                "end": round(end, 2),
                "peak_time": round(float(peak["time"]), 2),
                "confidence": round(float(peak.get("confidence", 0.0)), 3),
                "boxes": [union] if union is not None else [],
                "thumb_file": "",
                "action": action,
                "mute_audio": action == "blackout",
            })

    raw_scenes.sort(key=lambda s: (s["start"], s["category"]))
    for idx, sc in enumerate(raw_scenes, start=1):
        sc["id"] = f"sg_{idx:03d}"
    return raw_scenes
