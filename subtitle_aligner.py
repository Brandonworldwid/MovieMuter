"""
Subtitle Aligner for MovieMuter Pro (v3.2.0).

Supports:
  1. Automatic RANSAC alignment of an out-of-sync .srt/.vtt subtitle file against a
     movie's Whisper word-timestamp transcript (handles both constant time offsets
     AND 23.976 <-> 25.0 fps PAL/NTSC speed drift!).
  2. Manual offset shift (seconds) and standard FPS conversion presets.
  3. Live Before/After cue preview and clean UTF-8 .srt export.
"""

import json
import os
import random
import re
from collections import defaultdict

import engine_shared
import subtitle_censor


FPS_PRESETS = [
    ("No FPS Stretch (1.0000×)", 1.0),
    ("23.976 → 25.000 fps (PAL speedup, 0.9590×)", 23.976 / 25.0),
    ("25.000 → 23.976 fps (NTSC slowdown, 1.0427×)", 25.0 / 23.976),
    ("23.976 → 24.000 fps (True 24p, 0.9990×)", 23.976 / 24.0),
    ("24.000 → 23.976 fps (Film, 1.0010×)", 24.0 / 23.976),
]


def _clean_tokens(text):
    plain = re.sub(r"<[^>]+>|\{[^}]+\}", " ", text or "")
    return [t for t in re.findall(r"[a-z0-9]+", plain.lower()) if len(t) >= 4]


def find_cached_transcript_for_movie(movie_path):
    """Return path to an existing Whisper timestamp JSON for movie_path, or None."""
    if not movie_path or not os.path.isfile(movie_path):
        return None
    movie_id = engine_shared.get_movie_id(movie_path)
    if not movie_id:
        return None
    tdir = engine_shared.get_timestamps_dir()
    base = os.path.join(tdir, f"{movie_id}.json")
    if os.path.isfile(base):
        return base
    for fn in sorted(os.listdir(tdir)):
        if fn.startswith(movie_id + "_track") and fn.endswith(".json"):
            return os.path.join(tdir, fn)
    return None


def estimate_alignment_from_transcript(srt_segments, whisper_words, allow_scale=True):
    """Estimate (scale, offset_sec, inliers, total_anchors) mapping t_audio = scale * t_sub + offset.

    Uses distinctive word/bigram anchor pairs + deterministic RANSAC with least-squares refinement.
    """
    if not srt_segments or not whisper_words:
        return 1.0, 0.0, 0, 0

    sub_index = defaultdict(list)
    for seg in srt_segments:
        toks = _clean_tokens(seg.get("text", ""))
        if not toks:
            continue
        t_mid = 0.5 * (float(seg["start"]) + float(seg["end"]))
        for k in range(len(toks)):
            if len(toks[k]) >= 6:
                sub_index[toks[k]].append(t_mid)
            if k + 1 < len(toks):
                sub_index[(toks[k], toks[k + 1])].append(t_mid)

    wh_tokens = []
    for w in whisper_words:
        toks = _clean_tokens(w.get("word", ""))
        if toks:
            t_mid = 0.5 * (float(w.get("start", 0.0)) + float(w.get("end", 0.0)))
            wh_tokens.append((toks[0], t_mid))

    wh_index = defaultdict(list)
    for k in range(len(wh_tokens)):
        w0, t0 = wh_tokens[k]
        if len(w0) >= 6:
            wh_index[w0].append(t0)
        if k + 1 < len(wh_tokens):
            w1, t1 = wh_tokens[k + 1]
            if abs(t1 - t0) <= 2.5:
                wh_index[(w0, w1)].append(0.5 * (t0 + t1))

    # Build anchor pairs from rare keys (appear <= 4 times in both timelines -> high precision)
    anchors = []
    for key, s_times in sub_index.items():
        if len(s_times) > 4:
            continue
        w_times = wh_index.get(key)
        if not w_times or len(w_times) > 4:
            continue
        for ts in s_times:
            for tw in w_times:
                anchors.append((ts, tw))

    if not anchors:
        return 1.0, 0.0, 0, 0

    tol = 0.75
    best_inliers = []
    best_scale = 1.0
    best_offset = 0.0

    # 1. Pure-offset candidates (scale = 1.0)
    rng = random.Random(42)
    sample_anchors = anchors if len(anchors) <= 250 else rng.sample(anchors, 250)
    for ts, tw in sample_anchors:
        off = tw - ts
        inl = [a for a in anchors if abs((a[0] + off) - a[1]) <= tol]
        if len(inl) > len(best_inliers):
            best_inliers = inl
            best_scale = 1.0
            best_offset = off

    # 2. 2-point RANSAC with scale in [0.93, 1.07] (handles PAL/NTSC speed drift)
    if allow_scale and len(anchors) >= 6:
        n_a = len(anchors)
        for _ in range(min(400, n_a * 3)):
            a1 = anchors[rng.randrange(n_a)]
            a2 = anchors[rng.randrange(n_a)]
            dt = a2[0] - a1[0]
            if abs(dt) < 30.0:
                continue
            sc = (a2[1] - a1[1]) / dt
            if not (0.93 <= sc <= 1.07):
                continue
            off = a1[1] - sc * a1[0]
            inl = [a for a in anchors if abs((sc * a[0] + off) - a[1]) <= tol]
            # Prefer scale != 1.0 only if it adds meaningfully more inliers than pure offset
            if len(inl) > len(best_inliers) + 2:
                best_inliers = inl
                best_scale = sc
                best_offset = off

    # 3. Least-squares refinement on winning inliers
    if len(best_inliers) >= 2:
        if abs(best_scale - 1.0) < 0.0004 or not allow_scale:
            best_scale = 1.0
            best_offset = sum(tw - ts for ts, tw in best_inliers) / len(best_inliers)
        else:
            mx = sum(a[0] for a in best_inliers) / len(best_inliers)
            my = sum(a[1] for a in best_inliers) / len(best_inliers)
            num = sum((a[0] - mx) * (a[1] - my) for a in best_inliers)
            den = sum((a[0] - mx) ** 2 for a in best_inliers)
            if den > 1e-6:
                sc_ref = num / den
                if 0.93 <= sc_ref <= 1.07:
                    best_scale = sc_ref
                    best_offset = my - best_scale * mx

    return round(float(best_scale), 6), round(float(best_offset), 3), len(best_inliers), len(anchors)


def apply_alignment(segments, offset_sec=0.0, scale=1.0):
    """Return a new list of subtitle segments with timestamps transformed by t' = scale*t + offset."""
    out = []
    sc = float(scale) if scale else 1.0
    off = float(offset_sec or 0.0)
    for seg in segments:
        s = max(0.0, float(seg["start"]) * sc + off)
        e = max(s + 0.1, float(seg["end"]) * sc + off)
        new_seg = dict(seg)
        new_seg["start"] = round(s, 3)
        new_seg["end"] = round(e, 3)
        out.append(new_seg)
    return out


def _fmt_ts(sec):
    s = max(0.0, float(sec))
    m, s = divmod(s, 60.0)
    h, m = divmod(m, 60.0)
    return f"{int(h):02d}:{int(m):02d}:{s:06.3f}"


try:
    from PyQt5.QtWidgets import (
        QDialog, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QLineEdit,
        QDoubleSpinBox, QComboBox, QFileDialog, QTableWidget, QTableWidgetItem,
        QHeaderView, QMessageBox, QFrame,
    )
except Exception:
    QDialog = None


if QDialog is not None:
    class SubtitleAlignerDialog(QDialog):
        """Interactive Subtitle Aligner dialog supporting auto Whisper-sync and manual shift/FPS."""

        def __init__(self, initial_movie="", parent=None):
            super().__init__(parent)
            self.setWindowTitle("📐 Subtitle Aligner — MovieMuter Pro")
            self.resize(840, 620)
            self.setStyleSheet("""
                QDialog { background-color: #121214; color: #f5f5f7; font-family: 'Segoe UI', sans-serif; }
                QLabel { color: #f5f5f7; background: transparent; }
                QLineEdit, QDoubleSpinBox, QComboBox {
                    background-color: #1c1c1e; color: #f5f5f7; border: 1px solid #2c2c30;
                    border-radius: 6px; padding: 6px 8px; font-size: 12px;
                }
                QPushButton {
                    background-color: #0a84ff; color: white; border: none;
                    border-radius: 7px; padding: 7px 14px; font-weight: bold; font-size: 12px;
                }
                QPushButton:hover { background-color: #0070e0; }
                QPushButton#Secondary { background-color: #2c2c30; color: #f5f5f7; }
                QPushButton#Secondary:hover { background-color: #3a3a3e; }
                QPushButton#Success { background-color: #30d158; color: #0a0a0c; }
                QPushButton#Success:hover { background-color: #28b840; }
                QTableWidget {
                    background-color: #161618; color: #f5f5f7; gridline-color: #26262a;
                    border: 1px solid #2c2c30; border-radius: 8px; font-size: 12px;
                }
                QHeaderView::section {
                    background-color: #202024; color: #a1a1a6; padding: 6px; border: none; font-weight: bold;
                }
            """)

            self.segments = []
            self.sub_path = ""

            root = QVBoxLayout(self)
            root.setContentsMargins(16, 16, 16, 16)
            root.setSpacing(10)

            hdr = QLabel("📐 Subtitle Aligner (Auto Whisper Sync + Manual Shift / FPS)")
            hdr.setStyleSheet("font-size: 15px; font-weight: bold; color: #0a84ff;")
            root.addWidget(hdr)

            # Subtitle file row
            r_sub = QHBoxLayout()
            r_sub.addWidget(QLabel("Subtitle (.srt/.vtt):"))
            self.sub_edit = QLineEdit()
            self.sub_edit.setPlaceholderText("Select an out-of-sync .srt or .vtt subtitle file...")
            btn_sub = QPushButton("Browse...")
            btn_sub.setObjectName("Secondary")
            btn_sub.clicked.connect(self._browse_sub)
            r_sub.addWidget(self.sub_edit, stretch=1)
            r_sub.addWidget(btn_sub)
            root.addLayout(r_sub)

            # Movie file row (for automatic Whisper transcript alignment)
            r_mov = QHBoxLayout()
            r_mov.addWidget(QLabel("Reference Movie:"))
            self.movie_edit = QLineEdit(initial_movie or "")
            self.movie_edit.setPlaceholderText("Optional: select analyzed movie to auto-align from Whisper timestamps...")
            btn_mov = QPushButton("Browse...")
            btn_mov.setObjectName("Secondary")
            btn_mov.clicked.connect(self._browse_movie)
            self.btn_auto = QPushButton("⚡ Auto-Align with Whisper")
            self.btn_auto.clicked.connect(self._auto_align)
            r_mov.addWidget(self.movie_edit, stretch=1)
            r_mov.addWidget(btn_mov)
            r_mov.addWidget(self.btn_auto)
            root.addLayout(r_mov)

            # Manual offset + FPS controls
            ctrl_frame = QFrame()
            ctrl_frame.setStyleSheet("QFrame { background-color: #1a1a1d; border: 1px solid #2c2c30; border-radius: 8px; }")
            c_lay = QHBoxLayout(ctrl_frame)
            c_lay.setContentsMargins(10, 8, 10, 8)
            c_lay.setSpacing(10)

            c_lay.addWidget(QLabel("Offset (sec):"))
            self.offset_spin = QDoubleSpinBox()
            self.offset_spin.setRange(-3600.0, 3600.0)
            self.offset_spin.setDecimals(3)
            self.offset_spin.setSingleStep(0.10)
            self.offset_spin.setValue(0.0)
            self.offset_spin.valueChanged.connect(self._refresh_preview)
            c_lay.addWidget(self.offset_spin)

            c_lay.addWidget(QLabel("FPS Stretch:"))
            self.fps_combo = QComboBox()
            for label, val in FPS_PRESETS:
                self.fps_combo.addItem(label, val)
            self.fps_combo.currentIndexChanged.connect(self._on_fps_preset_changed)
            c_lay.addWidget(self.fps_combo, stretch=1)

            c_lay.addWidget(QLabel("Scale:"))
            self.scale_spin = QDoubleSpinBox()
            self.scale_spin.setRange(0.90, 1.10)
            self.scale_spin.setDecimals(6)
            self.scale_spin.setSingleStep(0.0005)
            self.scale_spin.setValue(1.0)
            self.scale_spin.valueChanged.connect(self._refresh_preview)
            c_lay.addWidget(self.scale_spin)
            root.addWidget(ctrl_frame)

            self.status_lbl = QLabel("Load a subtitle file to preview timing adjustments.")
            self.status_lbl.setStyleSheet("color: #a1a1a6; font-size: 12px;")
            root.addWidget(self.status_lbl)

            # Live Preview Table
            self.table = QTableWidget(0, 4)
            self.table.setHorizontalHeaderLabels(["#", "Original Time", "Aligned Time", "Subtitle Text"])
            self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
            self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
            self.table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeToContents)
            self.table.horizontalHeader().setSectionResizeMode(3, QHeaderView.Stretch)
            self.table.setEditTriggers(QTableWidget.NoEditTriggers)
            root.addWidget(self.table, stretch=1)

            # Bottom actions
            bot = QHBoxLayout()
            btn_close = QPushButton("Close")
            btn_close.setObjectName("Secondary")
            btn_close.clicked.connect(self.reject)
            self.btn_save = QPushButton("💾 Save Aligned .SRT")
            self.btn_save.setObjectName("Success")
            self.btn_save.clicked.connect(self._save_aligned)
            bot.addWidget(btn_close)
            bot.addStretch()
            bot.addWidget(self.btn_save)
            root.addLayout(bot)

        def _browse_sub(self):
            p, _ = QFileDialog.getOpenFileName(
                self, "Select Subtitle File", "", "Subtitles (*.srt *.vtt);;All Files (*.*)"
            )
            if p:
                self._load_subtitle(p)

        def _browse_movie(self):
            p, _ = QFileDialog.getOpenFileName(
                self, "Select Reference Movie", "", "Video Files (*.mp4 *.mkv *.avi *.mov *.ts)"
            )
            if p:
                self.movie_edit.setText(p)

        def _load_subtitle(self, path):
            try:
                raw = subtitle_censor.read_text_auto(path)
                if path.lower().endswith(".vtt"):
                    segs = subtitle_censor.parse_vtt(raw)
                else:
                    segs = subtitle_censor.parse_srt(raw)
                if not segs:
                    QMessageBox.warning(self, "Empty Subtitle", "No subtitle cues were parsed from that file.")
                    return
                self.sub_path = path
                self.sub_edit.setText(path)
                self.segments = segs
                self.status_lbl.setText(f"Loaded {len(segs)} subtitle cues from {os.path.basename(path)}.")
                self._refresh_preview()
            except Exception as e:
                QMessageBox.critical(self, "Load Error", f"Failed to load subtitle:\n{e}")

        def _on_fps_preset_changed(self, _idx):
            val = self.fps_combo.currentData()
            if val:
                self.scale_spin.blockSignals(True)
                self.scale_spin.setValue(float(val))
                self.scale_spin.blockSignals(False)
                self._refresh_preview()

        def _auto_align(self):
            if not self.segments:
                QMessageBox.information(self, "Select Subtitle", "Please load a .srt/.vtt subtitle file first.")
                return
            movie_path = self.movie_edit.text().strip()
            t_json = find_cached_transcript_for_movie(movie_path)
            if not t_json:
                QMessageBox.information(
                    self,
                    "No Cached Transcript",
                    "No cached Whisper transcript was found for that movie yet.\n\n"
                    "Analyze the movie once on the main Muting tab first (timestamps are cached automatically), "
                    "or adjust Offset & FPS Stretch manually below.",
                )
                return
            try:
                with open(t_json, "r", encoding="utf-8") as f:
                    raw = json.load(f)
                words = raw.get("words", []) if isinstance(raw, dict) else raw
                sc, off, inl, total = estimate_alignment_from_transcript(self.segments, words, allow_scale=True)
                if inl < 3:
                    QMessageBox.warning(
                        self,
                        "Weak Match",
                        f"Only {inl} matching anchor word(s) found between subtitle and Whisper transcript.\n"
                        "Check that the subtitle matches this movie's language, or adjust manually.",
                    )
                    return
                self.scale_spin.blockSignals(True)
                self.offset_spin.blockSignals(True)
                self.scale_spin.setValue(sc)
                self.offset_spin.setValue(off)
                self.scale_spin.blockSignals(False)
                self.offset_spin.blockSignals(False)
                self.status_lbl.setText(
                    f"✅ Auto-aligned via RANSAC ({inl}/{total} anchors matched): "
                    f"offset = {off:+.3f}s, scale = {sc:.6f}×"
                )
                self.status_lbl.setStyleSheet("color: #32d74b; font-size: 12px; font-weight: bold;")
                self._refresh_preview()
            except Exception as e:
                QMessageBox.critical(self, "Auto-Align Error", f"Alignment failed:\n{e}")

        def _refresh_preview(self):
            if not self.segments:
                return
            aligned = apply_alignment(self.segments, self.offset_spin.value(), self.scale_spin.value())
            # Show up to 150 evenly sampled cues for instant rendering
            step = max(1, len(aligned) // 150)
            indices = list(range(0, len(aligned), step))[:150]
            self.table.setRowCount(len(indices))
            for r, idx in enumerate(indices):
                orig = self.segments[idx]
                new = aligned[idx]
                self.table.setItem(r, 0, QTableWidgetItem(str(idx + 1)))
                self.table.setItem(r, 1, QTableWidgetItem(f"{_fmt_ts(orig['start'])} → {_fmt_ts(orig['end'])}"))
                self.table.setItem(r, 2, QTableWidgetItem(f"{_fmt_ts(new['start'])} → {_fmt_ts(new['end'])}"))
                txt = (orig.get("text") or "").replace("\n", " / ")
                self.table.setItem(r, 3, QTableWidgetItem(txt))

        def _save_aligned(self):
            if not self.segments:
                QMessageBox.information(self, "Nothing to Save", "Load a subtitle file first.")
                return
            aligned = apply_alignment(self.segments, self.offset_spin.value(), self.scale_spin.value())
            default_out = (
                os.path.splitext(self.sub_path)[0] + "_aligned.srt"
                if self.sub_path
                else "aligned.srt"
            )
            out_path, _ = QFileDialog.getSaveFileName(
                self, "Save Aligned Subtitle", default_out, "SubRip (*.srt);;WebVTT (*.vtt)"
            )
            if not out_path:
                return
            try:
                fmt = "vtt" if out_path.lower().endswith(".vtt") else "srt"
                subtitle_censor.write_subtitle_file(aligned, out_path, fmt=fmt)
                QMessageBox.information(
                    self,
                    "Saved",
                    f"Aligned subtitle saved ({len(aligned)} cues):\n{out_path}",
                )
            except Exception as e:
                QMessageBox.critical(self, "Save Error", f"Could not save subtitle:\n{e}")
