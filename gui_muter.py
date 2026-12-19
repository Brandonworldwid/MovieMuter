import sys
import os
import faulthandler
import subprocess
import json
import re
import threading
import time
import traceback
from PyQt5.QtWidgets import (QApplication, QWidget, QVBoxLayout, QPushButton,
                             QLabel, QFileDialog, QTextEdit, QPlainTextEdit, QHBoxLayout, QFrame,
                             QProgressBar, QProgressDialog, QDialog, QCheckBox, QMessageBox,
                             QListWidget, QListWidgetItem, QAbstractItemView, QComboBox,
                             QLineEdit, QSpinBox, QDoubleSpinBox, QGroupBox, QGridLayout, QTableWidget, QTableWidgetItem, QHeaderView,
                             QInputDialog, QStackedWidget, QScrollArea, QSizePolicy)
from PyQt5.QtCore import Qt, QThread, pyqtSignal, QObject, QPropertyAnimation, QEasingCurve, QTimer

import update_checker
from main_muter import process_movie
import engine_shared
import cuda_manager
import smart_renamer
import vocal_separator
import subtitle_aligner
import watch_folder
from subtitle_ui import SubtitlesTabUI
from subtitle_censor_ui import SubtitleCensorUI

def get_app_root():
    """ Returns the root folder of the application (where the exe or script is). """
    if getattr(sys, 'frozen', False):
        return os.path.dirname(sys.executable)
    return os.path.dirname(os.path.abspath(__file__))

# Use path helpers from engine_shared
get_settings_path = engine_shared.get_settings_path

def get_media_technical_info(file_path):
    """
    Extracts video resolution, video codec, audio codec, and audio channels via ffprobe.
    """
    info = {
        "video_res": "Unknown",
        "video_codec": "Unknown",
        "audio_codec": "Unknown",
        "audio_channels": "Unknown",
        "duration_str": "Unknown",
        "size_mb": 0.0
    }
    if not file_path or not os.path.exists(file_path):
        return info

    try:
        size_bytes = os.path.getsize(file_path)
        info["size_mb"] = round(size_bytes / (1024 * 1024), 1)
    except Exception:
        pass

    try:
        cmd = [
            engine_shared.resolve_ffprobe(), "-v", "error",
            "-show_entries", "stream=codec_type,codec_name,width,height,channels,channel_layout:format=duration",
            "-of", "json",
            file_path
        ]
        res = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=20,
            creationflags=engine_shared.SUBPROCESS_FLAGS,
        )
        if res.returncode == 0 and res.stdout:
            data = json.loads(res.stdout)
            streams = data.get("streams", [])
            for s in streams:
                ctype = s.get("codec_type")
                if ctype == "video" and info["video_res"] == "Unknown":
                    w = s.get("width")
                    h = s.get("height")
                    cname = s.get("codec_name", "").upper()
                    info["video_codec"] = cname if cname else "Unknown"
                    if w and h:
                        if w >= 3800 or h >= 2100:
                            info["video_res"] = f"4K UHD ({w}x{h})"
                        elif w >= 1900 or h >= 1000:
                            info["video_res"] = f"1080p FHD ({w}x{h})"
                        elif w >= 1200 or h >= 700:
                            info["video_res"] = f"720p HD ({w}x{h})"
                        else:
                            info["video_res"] = f"SD ({w}x{h})"
                elif ctype == "audio" and info["audio_codec"] == "Unknown":
                    acname = s.get("codec_name", "").upper()
                    channels = s.get("channels", 2)
                    layout = s.get("channel_layout", "")
                    info["audio_codec"] = acname if acname else "AAC"
                    if channels == 6 or "5.1" in layout:
                        info["audio_channels"] = "5.1 Surround"
                    elif channels == 8 or "7.1" in layout:
                        info["audio_channels"] = "7.1 Surround"
                    elif channels == 1 or "mono" in layout:
                        info["audio_channels"] = "Mono (1.0)"
                    else:
                        info["audio_channels"] = f"Stereo ({channels}ch)"

            dur_sec = float(data.get("format", {}).get("duration", 0))
            if dur_sec > 0:
                hrs, mins, secs = int(dur_sec // 3600), int((dur_sec % 3600) // 60), int(dur_sec % 60)
                info["duration_str"] = f"{hrs}h {mins}m {secs}s" if hrs > 0 else f"{mins}m {secs}s"
    except Exception as e:
        print(f"DEBUG: Error extracting media info: {e}")

    return info

# --- LOG REDIRECTION HELPERS ---
class StdoutRedirector(QObject):
    """Thread-safe line-buffered stdout/stderr redirector to a Qt signal + live disk log.

    Mirroring every line immediately to %LOCALAPPDATA%\\MovieMuter\\Logs\\last_session.log
    guarantees full diagnostics survive even a sudden crash or power loss.
    """
    text_written = pyqtSignal(str)
    encoding = "utf-8"
    errors = "replace"

    def __init__(self, parent=None):
        super().__init__(parent)
        self._lock = threading.Lock()
        self._buf = ""
        self._live_log_path = None
        try:
            self._live_log_path = os.path.join(engine_shared.get_logs_dir(), "last_session.log")
        except Exception:
            self._live_log_path = None

    def reset_live_log(self, header=""):
        if not self._live_log_path:
            return
        with self._lock:
            try:
                with open(self._live_log_path, "w", encoding="utf-8", errors="replace") as lf:
                    lf.write(f"=== MovieMuter v{update_checker.CURRENT_VERSION} Session Log ({time.strftime('%Y-%m-%d %H:%M:%S')}) ===\n")
                    if header:
                        lf.write(f"{header}\n")
                    lf.flush()
            except Exception:
                pass

    def _append_live_lines(self, lines):
        if not self._live_log_path or not lines:
            return
        try:
            with open(self._live_log_path, "a", encoding="utf-8", errors="replace") as lf:
                for ln in lines:
                    if not ln.startswith(("[PROGRESS]", "[CURRENT_SIZE]", "[OUT_TIME]")):
                        lf.write(ln + "\n")
                lf.flush()
        except Exception:
            pass

    def isatty(self):
        return False

    def write(self, text):
        if not text:
            return 0
        lines_to_emit = []
        with self._lock:
            self._buf += str(text)
            while "\n" in self._buf:
                line, self._buf = self._buf.split("\n", 1)
                stripped = line.rstrip("\r")
                if stripped.strip():
                    lines_to_emit.append(stripped.strip())
            if lines_to_emit:
                self._append_live_lines(lines_to_emit)
        for ln in lines_to_emit:
            try:
                self.text_written.emit(ln)
            except RuntimeError:
                pass
        return len(text)

    def flush(self):
        remainder = ""
        with self._lock:
            if self._buf.strip():
                remainder = self._buf.strip()
            self._buf = ""
            if remainder:
                self._append_live_lines([remainder])
        if remainder:
            try:
                self.text_written.emit(remainder)
            except RuntimeError:
                pass


class MediaProbeWorker(QThread):
    """Runs ffprobe + poster lookup off the main GUI thread so the UI never freezes."""
    probe_ready = pyqtSignal(str, dict, list)
    poster_ready = pyqtSignal(str, bytes)

    def __init__(self, file_path, clean_title, parent=None):
        super().__init__(parent)
        self.file_path = file_path
        self.clean_title = clean_title

    def run(self):
        try:
            media = engine_shared.probe_media(self.file_path)
            tracks = media.get("audio_tracks") or []
            tech = {
                "video_res": "Unknown",
                "video_codec": "Unknown",
                "audio_codec": "Unknown",
                "audio_channels": "Unknown",
                "duration_str": "Unknown",
                "size_mb": 0.0,
            }
            try:
                tech["size_mb"] = round(os.path.getsize(self.file_path) / (1024 * 1024), 1)
            except Exception:
                pass

            v_streams = media.get("video_streams") or []
            if v_streams:
                vs = v_streams[0]
                w, h = vs.get("width"), vs.get("height")
                tech["video_codec"] = (vs.get("codec_name") or "Unknown").upper()
                if w and h:
                    if w >= 3800 or h >= 2100:
                        tech["video_res"] = f"4K UHD ({w}x{h})"
                    elif w >= 1900 or h >= 1000:
                        tech["video_res"] = f"1080p FHD ({w}x{h})"
                    elif w >= 1200 or h >= 700:
                        tech["video_res"] = f"720p HD ({w}x{h})"
                    else:
                        tech["video_res"] = f"SD ({w}x{h})"
            if tracks:
                tech["audio_codec"] = tracks[0].get("codec") or "AAC"
                tech["audio_channels"] = tracks[0].get("channels_desc") or "Stereo"
            dur_sec = float(media.get("duration") or 0.0)
            if dur_sec > 0:
                hrs, mins, secs = int(dur_sec // 3600), int((dur_sec % 3600) // 60), int(dur_sec % 60)
                tech["duration_str"] = f"{hrs}h {mins}m {secs}s" if hrs > 0 else f"{mins}m {secs}s"

            if not self.isInterruptionRequested():
                self.probe_ready.emit(self.file_path, tech, tracks)

            if self.isInterruptionRequested() or not self.clean_title:
                return
            matched = smart_renamer.search_movie(self.clean_title)
            if matched and matched[0].get("poster") and not self.isInterruptionRequested():
                import urllib.request
                req = urllib.request.Request(
                    matched[0]["poster"],
                    headers={"User-Agent": f"MovieMuter/{update_checker.CURRENT_VERSION}"},
                )
                with urllib.request.urlopen(req, timeout=2.5) as resp:
                    p_data = resp.read()
                if p_data and not self.isInterruptionRequested():
                    self.poster_ready.emit(self.file_path, p_data)
        except Exception:
            pass

class ProcessingThread(QThread):
    """
    Runs the MovieMuter engine in a background thread.
    Can run in 'analyze' mode (transcription only) or 'mute' mode (applying silence).
    Uses 'job_finished' instead of shadowing Qt's built-in QThread.finished() signal.
    """
    job_finished = pyqtSignal(int)

    def __init__(self, file_path, mode="full", custom_words=None, edition=None, whisper_model="base.en", custom_mutes=None, audio_track_index=0, version_tracks=None, backup_audio=False, parent=None):
        super().__init__(parent)
        self.file_path = file_path
        self.mode = mode
        self.custom_words = custom_words
        self.edition = edition
        self.whisper_model = whisper_model
        self.custom_mutes = custom_mutes
        self.audio_track_index = audio_track_index
        self.version_tracks = version_tracks
        self.backup_audio = backup_audio

    def run(self):
        try:
            print(f"DEBUG: ProcessingThread starting for: {self.file_path}", flush=True)
            result = process_movie(
                self.file_path,
                mode=self.mode,
                custom_words=self.custom_words,
                edition=self.edition,
                whisper_model=self.whisper_model,
                custom_mutes=self.custom_mutes,
                audio_track_index=self.audio_track_index,
                version_tracks=self.version_tracks,
                backup_audio=self.backup_audio,
            )
            self.job_finished.emit(0 if result else 1)
        except Exception as e:
            print(f"THREAD ERROR: {e}", flush=True)
            traceback.print_exc()
            self.job_finished.emit(1)

class BatchProcessingThread(QThread):
    """
    Runs multiple movies sequentially in 'full' mode.
    Optional version_tracks render several muted audio tracks into ONE output file.
    Uses 'job_finished' instead of shadowing Qt's built-in QThread.finished() signal.
    """
    job_finished = pyqtSignal(int)
    file_started = pyqtSignal(str, int)
    file_finished = pyqtSignal(str, int)
    version_started = pyqtSignal(str, int, int)

    def __init__(self, file_list, custom_words=None, edition=None, whisper_model="base.en", series_info=None, version_tracks=None, audio_track_index=0, backup_audio=False, parent=None):
        super().__init__(parent)
        # Snapshot immutable copies so main-thread UI mutations cannot race
        self.file_list = list(file_list)
        self.custom_words = list(custom_words) if custom_words else None
        self.edition = edition
        self.whisper_model = whisper_model
        self.series_info = dict(series_info) if series_info else None
        self.version_tracks = list(version_tracks) if version_tracks else None
        self.audio_track_index = audio_track_index
        self.backup_audio = backup_audio

    def run(self):
        try:
            # Keep original queue index paired with each file_path so sorting never desyncs UI rows!
            indexed_files = list(enumerate(self.file_list))
            episode_mapping = []
            series_cfg = dict(self.series_info) if self.series_info else None
            if series_cfg:
                show_info = smart_renamer.search_tv_show(series_cfg["name"])
                if show_info:
                    year_str = f" ({show_info['year']})" if show_info.get("year") else ""
                    series_cfg["name"] = f"{show_info['name']}{year_str}"
                # Check explicit SxxExx and NxNN BEFORE bounded ep/episode/e (avoids matching "The 100")
                ep_pattern = re.compile(
                    r"s\d+e0*(\d+)|\b\d{1,2}x0*(\d+)\b|\b(?:ep|episode|e)[\s\-._]*0*(\d+)\b",
                    re.IGNORECASE,
                )
                needs_fallback = False
                for orig_idx, file_path in indexed_files:
                    base = os.path.basename(file_path)
                    match = ep_pattern.search(base)
                    if match:
                        ep_num = int(next(g for g in match.groups() if g is not None))
                        episode_mapping.append((orig_idx, file_path, ep_num))
                    else:
                        needs_fallback = True
                        break
                if needs_fallback:
                    sorted_indexed = sorted(indexed_files, key=lambda pair: os.path.basename(pair[1]).lower())
                    episode_mapping = [(orig_idx, f, ep_i + 1) for ep_i, (orig_idx, f) in enumerate(sorted_indexed)]
            else:
                episode_mapping = [(orig_idx, f, None) for orig_idx, f in indexed_files]

            total_success = True
            success_count = 0
            for step_num, (orig_idx, file_path, ep_num) in enumerate(episode_mapping):
                if engine_shared.is_cancelled() or self.isInterruptionRequested():
                    total_success = False
                    break
                self.file_started.emit(os.path.basename(file_path), orig_idx)
                print(f"\n{'='*40}", flush=True)
                print(f"Processing {step_num + 1}/{len(self.file_list)}", flush=True)
                print(f"FILE: {os.path.basename(file_path)}", flush=True)
                if series_cfg and ep_num is not None:
                    print(f"SERIES: Season {series_cfg['season']}, Episode {ep_num}", flush=True)
                print(f"{'='*40}\n", flush=True)

                current_series_info = None
                if series_cfg:
                    current_series_info = dict(series_cfg)
                    current_series_info["episode"] = ep_num

                # Clamp track index per file for heterogeneous batches
                file_tracks = engine_shared.probe_audio_tracks(file_path)
                trk_idx = self.audio_track_index if (file_tracks and self.audio_track_index < len(file_tracks)) else 0

                result = process_movie(
                    file_path,
                    mode="full",
                    custom_words=self.custom_words,
                    edition=self.edition,
                    whisper_model=self.whisper_model,
                    series_info=current_series_info,
                    audio_track_index=trk_idx,
                    version_tracks=self.version_tracks,
                    backup_audio=self.backup_audio,
                )
                if result:
                    success_count += 1
                    self.file_finished.emit(os.path.basename(file_path), orig_idx)
                if engine_shared.is_cancelled() or self.isInterruptionRequested():
                    total_success = False
                    break

            if success_count != len(self.file_list):
                total_success = False

            self.job_finished.emit(0 if total_success else 1)
        except Exception as e:
            print(f"BATCH THREAD ERROR: {e}", flush=True)
            traceback.print_exc()
            self.job_finished.emit(1)

class MuteWaveformWidget(QWidget):
    """Compact interactive waveform strip showing clip audio amplitude + red mute region."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(58)
        self._peaks = []
        self._mute_frac = (0.0, 0.0)
        self._label = "Select a mute and press Play to view its waveform"

    def set_waveform_from_wav(self, wav_path, clip_start, clip_dur, mute_start, mute_end):
        self._peaks = []
        self._mute_frac = (
            max(0.0, min(1.0, (mute_start - clip_start) / max(0.05, clip_dur))),
            max(0.0, min(1.0, (mute_end - clip_start) / max(0.05, clip_dur))),
        )
        self._label = f"Mute window: {mute_start:.2f}s – {mute_end:.2f}s"
        try:
            import wave
            import numpy as np
            with wave.open(wav_path, "rb") as wf:
                n_ch = wf.getnchannels()
                raw = wf.readframes(wf.getnframes())
            if raw:
                arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
                if n_ch > 1:
                    arr = arr.reshape(-1, n_ch).mean(axis=1)
                n_bars = 120
                step = max(1, len(arr) // n_bars)
                peaks = []
                for k in range(0, len(arr), step):
                    seg = arr[k : k + step]
                    if seg.size:
                        peaks.append(float(np.max(np.abs(seg))))
                mx = max(peaks) if peaks else 1.0
                if mx > 1e-4:
                    peaks = [min(1.0, p / mx) for p in peaks]
                self._peaks = peaks[:n_bars]
        except Exception:
            self._peaks = []
        self.update()

    def paintEvent(self, _event):
        from PyQt5.QtGui import QPainter, QColor, QPen
        p = QPainter(self)
        w, h = self.width(), self.height()
        p.fillRect(0, 0, w, h, QColor("#121214"))
        p.setPen(QPen(QColor("#2c2c30"), 1))
        p.drawRoundedRect(0, 0, w - 1, h - 1, 6, 6)

        # Highlight mute region
        f0, f1 = self._mute_frac
        if f1 > f0:
            x0, x1 = int(f0 * w), int(f1 * w)
            p.fillRect(x0, 2, max(2, x1 - x0), h - 4, QColor(255, 59, 48, 65))

        if self._peaks:
            n = len(self._peaks)
            mid = h / 2.0
            bar_w = max(1.0, (w - 8) / float(n))
            for i, amp in enumerate(self._peaks):
                frac = i / float(max(1, n - 1))
                in_mute = (f0 <= frac <= f1)
                color = QColor("#ff453a") if in_mute else QColor("#30d158")
                bar_h = max(2.0, amp * (h - 14))
                x = 4 + i * bar_w
                p.fillRect(int(x), int(mid - bar_h / 2.0), max(1, int(bar_w - 1)), int(bar_h), color)
        else:
            p.setPen(QColor("#8e8e93"))
            p.drawText(self.rect(), Qt.AlignCenter, self._label)
        p.end()


class ClipExtractWorker(QThread):
    """Extracts a short preview WAV off the main GUI thread so Verify Mutes never freezes."""
    clip_ready = pyqtSignal(int, str, float, float, float, float, str)

    def __init__(self, seq, target_path, track_idx, start, duration, mute_start, mute_end, temp_wav, parent=None):
        super().__init__(parent)
        self.seq = seq
        self.target_path = target_path
        self.track_idx = track_idx
        self.start = start
        self.duration = duration
        self.mute_start = mute_start
        self.mute_end = mute_end
        self.temp_wav = temp_wav

    def run(self):
        try:
            res = subprocess.run(
                [
                    engine_shared.resolve_ffmpeg(), "-y", "-v", "error",
                    "-ss", f"{self.start:.3f}",
                    "-t", f"{self.duration:.3f}",
                    "-i", self.target_path,
                    "-map", f"0:a:{self.track_idx}",
                    "-vn",
                    "-c:a", "pcm_s16le",
                    self.temp_wav,
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=15,
                creationflags=engine_shared.SUBPROCESS_FLAGS,
            )
            if self.isInterruptionRequested():
                return
            if res.returncode != 0 or not os.path.exists(self.temp_wav):
                self.clip_ready.emit(
                    self.seq, "", self.start, self.duration, self.mute_start, self.mute_end,
                    f"Error extracting audio sample for track {self.track_idx + 1}",
                )
                return
            self.clip_ready.emit(
                self.seq, self.temp_wav, self.start, self.duration, self.mute_start, self.mute_end, ""
            )
        except Exception as e:
            if not self.isInterruptionRequested():
                self.clip_ready.emit(
                    self.seq, "", self.start, self.duration, self.mute_start, self.mute_end, str(e)
                )


class VerifyMutesWindow(QDialog):
    def __init__(self, parent=None, mutes=None, movie_path="", queue_idx=None, audio_track_index=0, original_movie_path=""):
        super().__init__(parent)
        self.setWindowTitle("Verify Mutes")
        self.resize(620, 680)
        self.setMinimumSize(500, 520)
        self.setStyleSheet("background-color: #1c1c1e; color: #f5f5f7; font-family: '-apple-system', sans-serif;")
        self.mutes = [dict(m) for m in (mutes or [])]
        self.movie_path = movie_path
        self.original_movie_path = original_movie_path or ""
        self.queue_idx = queue_idx
        self.audio_track_index = audio_track_index or 0
        self.active_player = None
        self._clip_worker = None
        self._retiring_clip_workers = []
        self._preview_wavs = []
        self._preview_seq = 0
        # Resolve actual stream index on the OUTPUT movie (0 if other audio tracks were stripped!)
        self._output_track_index = self._resolve_output_audio_index()

        layout = QVBoxLayout(self)

        info = QLabel(
            f"Successfully muted {len(self.mutes)} words. Uncheck false positives, add manual mutes, "
            f"or compare Muted vs Original audio:"
        )
        info.setStyleSheet("font-size: 12px; margin-bottom: 4px; color: #d1d1d6;")
        info.setWordWrap(True)
        layout.addWidget(info)

        self.list_widget = QListWidget()
        self.list_widget.setStyleSheet("background-color: #2c2c2e; border-radius: 8px; padding: 5px; font-size: 13px;")

        for mute in self.mutes:
            self._append_mute_item(mute)

        self.list_widget.currentItemChanged.connect(self._on_current_item_changed)
        self.list_widget.itemDoubleClicked.connect(lambda it: self.play_selection(it, use_original=False))
        layout.addWidget(self.list_widget, stretch=1)

        # Mini Waveform Strip
        self.waveform = MuteWaveformWidget(self)
        layout.addWidget(self.waveform)

        # Timing Adjustment + A/B Playback + Manual Add controls
        adjust_group = QGroupBox("Adjust Timings & A/B Preview (Selected Item)")
        adjust_group.setStyleSheet("QGroupBox { font-weight: bold; color: #a1a1a6; border: 1px solid #3a3a3c; border-radius: 8px; margin-top: 4px; padding: 10px; }")
        adjust_v = QVBoxLayout(adjust_group)
        adjust_layout = QHBoxLayout()

        self.lbl_start = QLabel("Start (s):")
        self.lbl_start.setStyleSheet("color: #f5f5f7; text-transform: none; font-size: 12px;")
        self.start_spin = QDoubleSpinBox()
        self.start_spin.setRange(0.0, 99999.0)
        self.start_spin.setSingleStep(0.05)
        self.start_spin.setDecimals(2)
        self.start_spin.setEnabled(False)
        self.start_spin.setStyleSheet("background-color: #2c2c2e; color: #f5f5f7; border: 1px solid #3a3a3c; border-radius: 4px; padding: 4px;")

        self.lbl_end = QLabel("End (s):")
        self.lbl_end.setStyleSheet("color: #f5f5f7; text-transform: none; font-size: 12px;")
        self.end_spin = QDoubleSpinBox()
        self.end_spin.setRange(0.0, 99999.0)
        self.end_spin.setSingleStep(0.05)
        self.end_spin.setDecimals(2)
        self.end_spin.setEnabled(False)
        self.end_spin.setStyleSheet("background-color: #2c2c2e; color: #f5f5f7; border: 1px solid #3a3a3c; border-radius: 4px; padding: 4px;")

        self.btn_play_clip = QPushButton("🔇 Play Muted")
        self.btn_play_clip.setEnabled(False)
        self.btn_play_clip.setCursor(Qt.PointingHandCursor)
        self.btn_play_clip.setStyleSheet("background-color: #0a84ff; color: white; font-weight: bold; border-radius: 6px; padding: 6px 10px;")
        self.btn_play_clip.clicked.connect(lambda: self.list_widget.currentItem() and self.play_selection(self.list_widget.currentItem(), use_original=False))

        self.btn_play_orig = QPushButton("🎬 Play Original")
        self.btn_play_orig.setEnabled(False)
        self.btn_play_orig.setCursor(Qt.PointingHandCursor)
        self.btn_play_orig.setStyleSheet("background-color: #3a3a3e; color: #f5f5f7; font-weight: bold; border-radius: 6px; padding: 6px 10px;")
        self.btn_play_orig.clicked.connect(lambda: self.list_widget.currentItem() and self.play_selection(self.list_widget.currentItem(), use_original=True))
        if not (self.original_movie_path and os.path.exists(self.original_movie_path)):
            self.btn_play_orig.hide()

        self.btn_add_mute = QPushButton("➕ Add Mute")
        self.btn_add_mute.setCursor(Qt.PointingHandCursor)
        self.btn_add_mute.setStyleSheet("background-color: #5e5ce6; color: white; font-weight: bold; border-radius: 6px; padding: 6px 10px;")
        self.btn_add_mute.clicked.connect(self.add_manual_mute)

        self.start_spin.valueChanged.connect(self.on_time_changed)
        self.end_spin.valueChanged.connect(self.on_time_changed)

        adjust_layout.addWidget(self.lbl_start)
        adjust_layout.addWidget(self.start_spin)
        adjust_layout.addWidget(self.lbl_end)
        adjust_layout.addWidget(self.end_spin)
        adjust_v.addLayout(adjust_layout)

        play_row = QHBoxLayout()
        play_row.addWidget(self.btn_play_clip)
        play_row.addWidget(self.btn_play_orig)
        play_row.addStretch()
        play_row.addWidget(self.btn_add_mute)
        adjust_v.addLayout(play_row)

        layout.addWidget(adjust_group)

        # Bottom Buttons
        btn_layout = QHBoxLayout()

        self.btn_close = QPushButton("Cancel")
        self.btn_close.setStyleSheet("background-color: #3a3a3c; color: white; border-radius: 8px; padding: 10px;")
        self.btn_close.clicked.connect(self.reject)

        self.btn_approve = QPushButton("✓ Approve & Remove")
        self.btn_approve.setStyleSheet("background-color: #0a84ff; color: white; font-weight: bold; border-radius: 8px; padding: 10px;")
        self.btn_approve.clicked.connect(self.approve_mutes_clicked)

        self.btn_reapply = QPushButton("⚡ Re-Apply Mutes")
        self.btn_reapply.setStyleSheet("background-color: #32d74b; color: black; font-weight: bold; border-radius: 8px; padding: 10px;")
        self.btn_reapply.clicked.connect(self.reapply_mutes_clicked)

        btn_layout.addWidget(self.btn_close)
        btn_layout.addStretch()
        btn_layout.addWidget(self.btn_approve)
        btn_layout.addWidget(self.btn_reapply)

        if self.queue_idx is None:
            self.btn_approve.hide()

        layout.addLayout(btn_layout)

        self.updating_from_item = False

    def _resolve_output_audio_index(self):
        """Return safe audio stream index on self.movie_path (fixes 0-track mismatch when other tracks were stripped)."""
        if not self.movie_path or not os.path.exists(self.movie_path):
            return 0
        try:
            tracks = engine_shared.probe_audio_tracks(self.movie_path)
            if not tracks:
                return 0
            if 0 <= self.audio_track_index < len(tracks):
                return self.audio_track_index
            return 0
        except Exception:
            return 0

    def _append_mute_item(self, mute):
        mute["start"] = round(float(mute["start"]), 2)
        mute["end"] = round(float(mute["end"]), 2)
        if "original_start" not in mute:
            mute["original_start"] = mute["start"]
        if "original_end" not in mute:
            mute["original_end"] = mute["end"]
        item = QListWidgetItem(f"{mute['start']:.2f}s - '{mute['word']}'")
        item.setData(Qt.UserRole, mute)
        item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
        item.setCheckState(Qt.Checked)
        self.list_widget.addItem(item)
        return item

    def add_manual_mute(self):
        text, ok = QInputDialog.getText(
            self,
            "Add Manual Mute",
            "Enter start, end (seconds), and optional label\n(e.g. '125.4, 126.1, custom' or '01:02:05, 01:02:06, word'):",
        )
        if not ok or not text.strip():
            return
        parts = [p.strip() for p in text.split(",")]
        if len(parts) < 2:
            QMessageBox.warning(self, "Invalid Format", "Please enter at least start and end times separated by a comma.")
            return
        def _parse_t(tok):
            if ":" in tok:
                bits = [float(b) for b in tok.split(":")]
                if len(bits) == 3:
                    return bits[0] * 3600 + bits[1] * 60 + bits[2]
                if len(bits) == 2:
                    return bits[0] * 60 + bits[1]
            return float(tok)
        try:
            s_v = max(0.0, _parse_t(parts[0]))
            e_v = max(s_v + 0.1, _parse_t(parts[1]))
            lbl = parts[2] if len(parts) >= 3 and parts[2] else "manual"
        except Exception:
            QMessageBox.warning(self, "Invalid Time", "Could not parse start/end timestamps.")
            return
        item = self._append_mute_item({"start": s_v, "end": e_v, "word": lbl})
        self.list_widget.setCurrentItem(item)

    def _on_current_item_changed(self, item, _prev):
        if not item:
            self.start_spin.setEnabled(False)
            self.end_spin.setEnabled(False)
            self.btn_play_clip.setEnabled(False)
            self.btn_play_orig.setEnabled(False)
            return
        mute = item.data(Qt.UserRole)
        self.updating_from_item = True
        self.start_spin.setEnabled(True)
        self.end_spin.setEnabled(True)
        self.btn_play_clip.setEnabled(True)
        self.btn_play_orig.setEnabled(True)
        self.start_spin.setValue(mute["start"])
        self.end_spin.setValue(mute["end"])
        self.updating_from_item = False

    def item_selected(self, item):
        self._on_current_item_changed(item, None)
        self.play_selection(item)

    def on_time_changed(self):
        if self.updating_from_item:
            return
        item = self.list_widget.currentItem()
        if not item:
            return

        s_val = round(self.start_spin.value(), 2)
        e_val = round(self.end_spin.value(), 2)
        # Clamp start < end (minimum 0.05s duration)
        if e_val <= s_val:
            e_val = round(s_val + 0.05, 2)
            self.updating_from_item = True
            self.end_spin.setValue(e_val)
            self.updating_from_item = False

        mute = item.data(Qt.UserRole)
        mute["start"] = s_val
        mute["end"] = e_val
        item.setData(Qt.UserRole, mute)

        is_modified = (
            abs(mute["start"] - mute["original_start"]) > 0.005
            or abs(mute["end"] - mute["original_end"]) > 0.005
        )
        mod_tag = " (Modified)" if is_modified else ""
        item.setText(f"{mute['start']:.2f}s - '{mute['word']}'{mod_tag}")

    def play_selection(self, item, use_original=False):
        mute = item.data(Qt.UserRole)
        start = max(0.0, mute["start"] - 1.0)
        end = mute["end"] + 1.0
        duration = max(0.2, end - start)

        if self.active_player:
            try:
                self.active_player.terminate()
                self.active_player.wait(timeout=1)
            except Exception:
                pass
            self.active_player = None

        target_path = (
            self.original_movie_path
            if (use_original and self.original_movie_path and os.path.exists(self.original_movie_path))
            else self.movie_path
        )
        track_idx = self.audio_track_index if use_original else self._output_track_index

        if not target_path or not os.path.exists(target_path):
            print(f"Error playing audio: file not found: {target_path}")
            return

        try:
            import tempfile
            self._preview_seq += 1
            seq = self._preview_seq
            temp_wav = os.path.join(
                tempfile.gettempdir(),
                f"moviemuter_preview_{os.getpid()}_{seq}.wav",
            )
            # Retire any prior in-flight clip extractor cleanly (never block main GUI thread!)
            if self._clip_worker is not None:
                old = self._clip_worker
                self._clip_worker = None
                try:
                    old.clip_ready.disconnect()
                except Exception:
                    pass
                old.requestInterruption()
                if old.isRunning():
                    self._retiring_clip_workers.append(old)
                    old.finished.connect(
                        lambda w=old: (
                            self._retiring_clip_workers.remove(w) if w in self._retiring_clip_workers else None,
                            w.deleteLater(),
                        )
                    )
                else:
                    old.deleteLater()

            self.waveform._peaks = []
            self.waveform._label = "Loading audio preview..."
            self.waveform.update()

            self._clip_worker = ClipExtractWorker(
                seq, target_path, track_idx, start, duration, mute["start"], mute["end"], temp_wav, parent=self
            )
            self._clip_worker.clip_ready.connect(self._on_clip_ready)
            self._clip_worker.start()
        except Exception as e:
            print(f"Error playing audio: {e}")

    def _on_clip_ready(self, seq, temp_wav, start, duration, mute_start, mute_end, err_msg):
        if temp_wav:
            self._preview_wavs.append(temp_wav)
        if seq != self._preview_seq:
            return
        if err_msg or not temp_wav or not os.path.exists(temp_wav):
            self.waveform._label = err_msg or "Preview unavailable"
            self.waveform.update()
            if err_msg:
                print(err_msg)
            return
        try:
            self.waveform.set_waveform_from_wav(temp_wav, start, duration, mute_start, mute_end)
            self.active_player = subprocess.Popen(
                [engine_shared.resolve_ffplay(), "-nodisp", "-autoexit", "-loglevel", "quiet", temp_wav],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=engine_shared.SUBPROCESS_FLAGS,
            )
        except Exception as e:
            print(f"Error playing audio: {e}")

    def _stop_and_cleanup(self):
        self._preview_seq += 1
        for w in ([self._clip_worker] + list(self._retiring_clip_workers)):
            if w is not None:
                try:
                    w.requestInterruption()
                    if w.isRunning():
                        w.wait(2000)
                except RuntimeError:
                    pass
        self._clip_worker = None
        self._retiring_clip_workers = []
        if self.active_player:
            try:
                self.active_player.terminate()
                self.active_player.wait(timeout=2)
            except Exception:
                try:
                    self.active_player.kill()
                except Exception:
                    pass
            self.active_player = None
        for wav in self._preview_wavs:
            try:
                if os.path.exists(wav):
                    os.remove(wav)
            except Exception:
                pass
        self._preview_wavs = []

    def approve_mutes_clicked(self):
        self._stop_and_cleanup()
        if self.queue_idx is not None and self.parent():
            self.parent().approve_queue_item(self.queue_idx)
        self.accept()

    def reapply_mutes_clicked(self):
        custom_mutes = []
        for i in range(self.list_widget.count()):
            item = self.list_widget.item(i)
            if item.checkState() == Qt.Checked:
                mute = item.data(Qt.UserRole)
                if mute["end"] > mute["start"]:
                    custom_mutes.append((mute["start"], mute["end"], mute["word"]))

        if not custom_mutes:
            QMessageBox.warning(
                self,
                "No Mutes Selected",
                "Please keep at least one mute checked to re-apply, or click Cancel.",
            )
            return

        self._stop_and_cleanup()

        if self.parent():
            if self.queue_idx is not None:
                self.parent().reapply_mutes_for_queue_item(self.queue_idx, custom_mutes)
            else:
                self.parent().reapply_mutes(custom_mutes)

        self.accept()

    def done(self, result):
        self._stop_and_cleanup()
        super().done(result)

    def closeEvent(self, event):
        self._stop_and_cleanup()
        super().closeEvent(event)

class SearchThread(QThread):
    search_finished = pyqtSignal(object)
    def __init__(self, query, is_movie=False, parent=None):
        super().__init__(parent)
        self.query = query
        self.is_movie = is_movie
        
    def run(self):
        try:
            if self.is_movie:
                movies = smart_renamer.search_movie(self.query)
                if movies:
                    movie = movies[0]
                    poster_data = None
                    if movie.get("poster"):
                        try:
                            import urllib.request
                            req = urllib.request.Request(movie["poster"], headers={"User-Agent": f"MovieMuter/{update_checker.CURRENT_VERSION}"})
                            with urllib.request.urlopen(req, timeout=5) as resp:
                                poster_data = resp.read()
                        except Exception as e:
                            print("Error downloading poster:", e)
                    self.search_finished.emit({"movie": movie, "poster_data": poster_data, "all_matches": movies})
                else:
                    self.search_finished.emit(None)
            else:
                show = smart_renamer.search_tv_show(self.query)
                if show:
                    episodes = smart_renamer.get_episodes(show.get("tvmaze_id") or show["id"])
                    poster_data = None
                    if show.get("poster"):
                        try:
                            import urllib.request
                            req = urllib.request.Request(show["poster"], headers={"User-Agent": f"MovieMuter/{update_checker.CURRENT_VERSION}"})
                            with urllib.request.urlopen(req, timeout=5) as resp:
                                poster_data = resp.read()
                        except Exception as e:
                            print("Error downloading poster:", e)
                    self.search_finished.emit({"show": show, "episodes": episodes, "poster_data": poster_data})
                else:
                    self.search_finished.emit(None)
        except Exception as e:
            print(f"SearchThread error: {e}")
            self.search_finished.emit(None)

class MovieAutoMatchThread(QThread):
    progress = pyqtSignal(str, str, object, bytes)  # stable file_path, proposed_name, movie_info, poster_bytes
    match_finished = pyqtSignal()

    def __init__(self, files_to_match, parent=None):
        super().__init__(parent)
        self.files_to_match = [dict(x) for x in files_to_match]

    def run(self):
        try:
            for item in self.files_to_match:
                if self.isInterruptionRequested():
                    break
                path = item["path"]
                filename = os.path.basename(path)
                clean_title, year = smart_renamer.clean_movie_filename_for_search(filename)

                search_query = f"{clean_title} {year}".strip() if year else clean_title
                movies = smart_renamer.search_movie(search_query)
                best_match = None
                if movies:
                    if year:
                        for m in movies:
                            if m.get("year") == year:
                                best_match = m
                                break
                    if not best_match:
                        best_match = movies[0]

                if best_match:
                    proposed = smart_renamer.generate_new_name(path, best_match, is_movie=True)
                    poster_data = None
                    if best_match.get("poster"):
                        try:
                            import urllib.request
                            req = urllib.request.Request(best_match["poster"], headers={"User-Agent": f"MovieMuter/{update_checker.CURRENT_VERSION}"})
                            with urllib.request.urlopen(req, timeout=5) as resp:
                                poster_data = resp.read()
                        except Exception as e:
                            print("Error downloading poster in thread:", e)
                    self.progress.emit(path, proposed, best_match, poster_data or b"")
                else:
                    self.progress.emit(path, "", None, b"")
        except Exception as e:
            print(f"MovieAutoMatchThread error: {e}")
        finally:
            self.match_finished.emit()

class MovieApprovalItemWidget(QFrame):
    """ Card widget showing File Name, Poster, API Title & Search bar to correct movie matches """
    changed = pyqtSignal(dict, bytes) # emitted when user changes/searches movie
    
    def __init__(self, original_path, matched_movie=None, poster_bytes=b"", parent=None):
        super().__init__(parent)
        self.original_path = original_path
        self.matched_movie = matched_movie or {"name": "Unknown", "year": "", "id": ""}
        self.poster_bytes = poster_bytes
        self.search_thread = None
        
        self.setStyleSheet("""
            QFrame {
                background-color: #1c1c1e;
                border: 1px solid #2c2c2e;
                border-radius: 10px;
            }
            QLabel { color: #f5f5f7; }
        """)
        
        layout = QHBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(15)
        
        # Poster
        self.poster_label = QLabel()
        self.poster_label.setFixedSize(70, 100)
        self.poster_label.setStyleSheet("border: 1px solid #3a3a3c; border-radius: 6px; background-color: #121214;")
        self.poster_label.setAlignment(Qt.AlignCenter)
        self.update_poster_ui()
        layout.addWidget(self.poster_label)
        
        # Content layout
        info_layout = QVBoxLayout()
        info_layout.setSpacing(6)
        
        # File name (above title as requested)
        file_name = os.path.basename(original_path)
        self.lbl_file = QLabel(f"📄 File: {file_name}")
        self.lbl_file.setStyleSheet("color: #a1a1a6; font-size: 11px; font-weight: bold;")
        info_layout.addWidget(self.lbl_file)
        
        # API Title & Year
        title_str = self.matched_movie.get("name", "Unknown Movie")
        year_str = f" ({self.matched_movie['year']})" if self.matched_movie.get("year") else ""
        self.lbl_title = QLabel(f"🎬 {title_str}{year_str}")
        self.lbl_title.setStyleSheet("color: #32d74b; font-size: 15px; font-weight: bold;")
        info_layout.addWidget(self.lbl_title)
        
        # Search / Correction bar
        search_box = QHBoxLayout()
        search_box.setSpacing(6)
        self.search_input = QLineEdit()
        self.search_input.setPlaceholderText("Wrong movie? Search correct title here...")
        self.search_input.setStyleSheet("font-size: 12px; padding: 6px;")
        
        self.btn_search = QPushButton("🔍 Fix Movie")
        self.btn_search.setStyleSheet("font-size: 12px; padding: 6px 12px; background-color: #0a84ff;")
        self.btn_search.clicked.connect(self.do_search)
        
        search_box.addWidget(self.search_input, stretch=1)
        search_box.addWidget(self.btn_search)
        info_layout.addLayout(search_box)
        
        layout.addLayout(info_layout, stretch=1)

    def update_poster_ui(self):
        if self.poster_bytes:
            from PyQt5.QtGui import QPixmap
            pixmap = QPixmap()
            pixmap.loadFromData(self.poster_bytes)
            if not pixmap.isNull():
                self.poster_label.setPixmap(pixmap.scaled(70, 100, Qt.KeepAspectRatio, Qt.SmoothTransformation))
                return
        self.poster_label.setText("No Image")

    def do_search(self):
        query = self.search_input.text().strip()
        if not query:
            return
        self.btn_search.setEnabled(False)
        self.btn_search.setText("Searching...")
        self.search_thread = SearchThread(query, is_movie=True, parent=self)
        self.search_thread.search_finished.connect(self.on_search_finished)
        self.search_thread.start()

    def on_search_finished(self, result):
        self.btn_search.setEnabled(True)
        self.btn_search.setText("🔍 Fix Movie")
        if result and result.get("movie"):
            movie = result["movie"]
            poster_data = result.get("poster_data") or b""
            self.matched_movie = movie
            self.poster_bytes = poster_data
            
            title_str = movie.get("name", "Unknown Movie")
            year_str = f" ({movie['year']})" if movie.get("year") else ""
            self.lbl_title.setText(f"🎬 {title_str}{year_str}")
            self.update_poster_ui()
            self.changed.emit(movie, poster_data)


class BatchMovieApprovalDialog(QDialog):
    """ Shows all uploaded movies with original filename, API movie title, poster, and search bar before processing """
    def __init__(self, files_list, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Approve Movie Metadata API Matches")
        self.resize(750, 550)
        self.setStyleSheet("""
            QDialog { background-color: #121214; color: #f5f5f7; }
            QLabel { color: #f5f5f7; }
            QPushButton { background-color: #0a84ff; color: white; border-radius: 8px; padding: 10px 18px; font-weight: bold; }
        """)
        
        self.files_list = files_list
        self.approved_matches = []
        
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(15, 15, 15, 15)
        main_layout.setSpacing(12)
        
        header = QLabel("Verify Movie Matches Before Processing")
        header.setStyleSheet("font-size: 16px; font-weight: bold; color: #32d74b;")
        main_layout.addWidget(header)
        
        sub = QLabel("Check the auto-matched movie title & poster for each file below. Use the search bar on any file if it needs correction.")
        sub.setStyleSheet("color: #a1a1a6; font-size: 12px;")
        sub.setWordWrap(True)
        main_layout.addWidget(sub)
        
        # Scroll Area for movie cards
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setStyleSheet("QScrollArea { border: none; background-color: transparent; }")
        
        scroll_content = QWidget()
        self.cards_layout = QVBoxLayout(scroll_content)
        self.cards_layout.setSpacing(10)
        
        self.status_lbl = QLabel("Fetching movie posters & metadata from IMDb API...")
        self.status_lbl.setStyleSheet("color: #ff9f0a; font-weight: bold; font-size: 13px;")
        self.cards_layout.addWidget(self.status_lbl)
        
        scroll.setWidget(scroll_content)
        main_layout.addWidget(scroll, stretch=1)
        
        # Bottom Buttons
        btn_layout = QHBoxLayout()
        self.btn_cancel = QPushButton("Cancel")
        self.btn_cancel.setStyleSheet("background-color: #2c2c2e; color: #ff3b30;")
        self.btn_cancel.clicked.connect(self.reject)
        
        self.btn_approve = QPushButton("✅ Approve & Process All Movies")
        self.btn_approve.setStyleSheet("background-color: #30d158; color: black;")
        self.btn_approve.clicked.connect(self.accept)
        
        btn_layout.addWidget(self.btn_cancel)
        btn_layout.addStretch()
        btn_layout.addWidget(self.btn_approve)
        main_layout.addLayout(btn_layout)
        
        # Start background lookup for all files
        self.auto_thread = MovieAutoMatchThread([{"path": p} for p in files_list], parent=self)
        self.auto_thread.progress.connect(self.on_file_matched)
        self.auto_thread.match_finished.connect(self.on_all_matched)
        self.auto_thread.start()
        
        self.file_widgets = []

    def on_file_matched(self, idx, proposed_name, movie_info, poster_bytes):
        if idx < len(self.files_list):
            file_path = self.files_list[idx]
            card = MovieApprovalItemWidget(file_path, movie_info, poster_bytes)
            self.file_widgets.append(card)
            self.cards_layout.addWidget(card)

    def on_all_matched(self):
        self.status_lbl.hide()

class SmartRenamerUI(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Smart Renamer")
        self.resize(900, 650)
        self.setStyleSheet("""
            QDialog {
                background-color: #121214;
                color: #f5f5f7;
                font-family: '-apple-system', 'Segoe UI', sans-serif;
            }
            QLabel {
                color: #f5f5f7;
            }
            QLineEdit {
                background-color: #1c1c1e;
                color: #f5f5f7;
                border: 1px solid #2c2c2e;
                border-radius: 8px;
                padding: 10px;
                font-size: 13px;
            }
            QLineEdit:focus {
                border: 1px solid #0a84ff;
                background-color: #242426;
            }
            QSpinBox {
                background-color: #1c1c1e;
                color: #f5f5f7;
                border: 1px solid #2c2c2e;
                border-radius: 8px;
                padding: 8px;
                font-size: 13px;
            }
            QPushButton {
                background-color: #2c2c2e;
                color: #f5f5f7;
                border-radius: 8px;
                padding: 10px 18px;
                font-weight: bold;
                font-size: 13px;
                border: none;
            }
            QPushButton:hover {
                background-color: #3a3a3c;
            }
            QTableWidget {
                background-color: #1c1c1e;
                gridline-color: #2c2c2e;
                color: #f5f5f7;
                border: 1px solid #2c2c2e;
                border-radius: 10px;
                font-size: 13px;
            }
            QTableWidget::item {
                padding: 8px;
            }
            QTableWidget::item:selected {
                background-color: #0a84ff;
                color: white;
            }
            QHeaderView::section {
                background-color: #2c2c2e;
                color: #a1a1a6;
                font-weight: bold;
                padding: 6px;
                border: none;
                font-size: 12px;
            }
        """)
        self.setAcceptDrops(True)
        
        self.is_movie_mode = False
        self.current_show = None
        self.episodes_map = {}
        self.files_to_rename = [] # list of dicts: {"path": path, "proposed": name, "status": status, "matched_movie": movie_info, "poster_data": bytes}
        self.auto_match_thread = None
        
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(20, 20, 20, 20)
        main_layout.setSpacing(15)
        
        # --- Mode Toggle Bar (Segmented Control style) ---
        toggle_container = QHBoxLayout()
        toggle_container.setSpacing(0)
        toggle_container.setAlignment(Qt.AlignCenter)
        
        self.btn_tv_mode = QPushButton("📺 TV Shows")
        self.btn_tv_mode.setCursor(Qt.PointingHandCursor)
        self.btn_movie_mode = QPushButton("🎬 Movies")
        self.btn_movie_mode.setCursor(Qt.PointingHandCursor)
        
        # Set initial styles
        self.update_mode_toggle_styles()
        
        self.btn_tv_mode.clicked.connect(lambda: self.change_mode(False))
        self.btn_movie_mode.clicked.connect(lambda: self.change_mode(True))
        
        toggle_container.addWidget(self.btn_tv_mode)
        toggle_container.addWidget(self.btn_movie_mode)
        main_layout.addLayout(toggle_container)
        
        # --- Search & Controls Bar ---
        search_layout = QHBoxLayout()
        search_layout.setSpacing(10)
        
        self.search_input = QLineEdit()
        self.search_input.setPlaceholderText("Search TV Show (e.g. Game of Thrones)")
        
        self.season_spin = QSpinBox()
        self.season_spin.setPrefix("Season ")
        self.season_spin.setMinimum(1)
        self.season_spin.setFixedWidth(110)
        self.season_spin.valueChanged.connect(self.refresh_table)
        
        self.btn_search = QPushButton("🔍 Search")
        self.btn_search.setStyleSheet("background-color: #0a84ff; color: white;")
        self.btn_search.clicked.connect(self.search_item)
        
        search_layout.addWidget(self.search_input, stretch=1)
        search_layout.addWidget(self.season_spin)
        search_layout.addWidget(self.btn_search)
        main_layout.addLayout(search_layout)
        
        # --- Info Card (Poster + Status) ---
        self.info_card = QFrame()
        self.info_card.setStyleSheet("QFrame { background-color: #1c1c1e; border: 1px solid #2c2c2e; border-radius: 12px; }")
        info_card_layout = QHBoxLayout(self.info_card)
        info_card_layout.setContentsMargins(15, 15, 15, 15)
        info_card_layout.setSpacing(20)
        
        self.poster_label = QLabel()
        self.poster_label.setFixedSize(90, 130)
        self.poster_label.setStyleSheet("border: 1px solid #3a3a3c; border-radius: 6px; background-color: #121214;")
        self.poster_label.setAlignment(Qt.AlignCenter)
        self.poster_label.setText("No Poster")
        self.poster_label.hide()
        info_card_layout.addWidget(self.poster_label)
        
        self.status_label = QLabel("Search for a show, then drop video files below.")
        self.status_label.setStyleSheet("color: #ff9f0a; font-weight: bold; font-size: 14px;")
        self.status_label.setWordWrap(True)
        info_card_layout.addWidget(self.status_label, stretch=1)
        main_layout.addWidget(self.info_card)
        
        # --- Table ---
        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["Original File", "Proposed Name", "Status"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.itemSelectionChanged.connect(self.on_row_selected)
        main_layout.addWidget(self.table)
        
        # --- Bottom Control Buttons ---
        bottom_layout = QHBoxLayout()
        self.btn_clear = QPushButton("Clear List")
        self.btn_clear.clicked.connect(self.clear_list)
        self.btn_clear.setStyleSheet("background-color: #2c2c2e; color: #ff3b30;")
        
        self.btn_apply = QPushButton("Apply Renames")
        self.btn_apply.setStyleSheet("background-color: #30d158; color: black; font-weight: bold;")
        self.btn_apply.clicked.connect(self.apply_renames)
        self.btn_apply.setEnabled(False)
        
        bottom_layout.addWidget(self.btn_clear)
        bottom_layout.addStretch()
        bottom_layout.addWidget(self.btn_apply)
        main_layout.addLayout(bottom_layout)

    def update_mode_toggle_styles(self):
        if not self.is_movie_mode:
            self.btn_tv_mode.setStyleSheet("""
                QPushButton {
                    background-color: #0a84ff;
                    color: white;
                    border-top-left-radius: 8px;
                    border-bottom-left-radius: 8px;
                    border-top-right-radius: 0px;
                    border-bottom-right-radius: 0px;
                    padding: 8px 24px;
                    font-weight: bold;
                }
            """)
            self.btn_movie_mode.setStyleSheet("""
                QPushButton {
                    background-color: #1c1c1e;
                    color: #8e8e93;
                    border: 1px solid #2c2c2e;
                    border-top-right-radius: 8px;
                    border-bottom-right-radius: 8px;
                    border-top-left-radius: 0px;
                    border-bottom-left-radius: 0px;
                    padding: 8px 24px;
                }
            """)
        else:
            self.btn_tv_mode.setStyleSheet("""
                QPushButton {
                    background-color: #1c1c1e;
                    color: #8e8e93;
                    border: 1px solid #2c2c2e;
                    border-top-left-radius: 8px;
                    border-bottom-left-radius: 8px;
                    border-top-right-radius: 0px;
                    border-bottom-right-radius: 0px;
                    padding: 8px 24px;
                }
            """)
            self.btn_movie_mode.setStyleSheet("""
                QPushButton {
                    background-color: #5e5ce6;
                    color: white;
                    border-top-right-radius: 8px;
                    border-bottom-right-radius: 8px;
                    border-top-left-radius: 0px;
                    border-bottom-left-radius: 0px;
                    padding: 8px 24px;
                    font-weight: bold;
                }
            """)

    def change_mode(self, is_movie):
        if self.is_movie_mode == is_movie:
            return
        self.is_movie_mode = is_movie
        self.update_mode_toggle_styles()
        
        # Clear state
        self.current_show = None
        self.episodes_map = {}
        self.files_to_rename = []
        self.table.setRowCount(0)
        self.poster_label.hide()
        self.btn_apply.setEnabled(False)
        
        if self.is_movie_mode:
            self.season_spin.hide()
            self.search_input.setPlaceholderText("Search Movie to match selected row (e.g. Inception)")
            self.status_label.setText("Drop movie files below. They will be auto-matched to movie metadata.")
        else:
            self.season_spin.show()
            self.search_input.setPlaceholderText("Search TV Show (e.g. Game of Thrones)")
            self.status_label.setText("Search for a show, then drop video files below.")

    def search_item(self):
        query = self.search_input.text().strip()
        if not query:
            return
            
        if self.is_movie_mode:
            # Movie mode: search overrides selected row's movie match
            selected_row = self.table.currentRow()
            if selected_row < 0:
                QMessageBox.warning(self, "No Row Selected", "Please select a row in the table first to manually match a movie.")
                return
            
            self.status_label.setText(f"Searching movie: '{query}'...")
            self.btn_search.setEnabled(False)
            
            self.search_thread = SearchThread(query, is_movie=True, parent=self)
            self.search_thread.search_finished.connect(lambda res: self.on_movie_search_finished(res, selected_row))
            self.search_thread.start()
        else:
            # TV mode: global search for show
            self.status_label.setText("Searching show...")
            self.btn_search.setEnabled(False)
            
            self.search_thread = SearchThread(query, is_movie=False, parent=self)
            self.search_thread.search_finished.connect(self.on_tv_search_finished)
            self.search_thread.start()

    def on_tv_search_finished(self, result):
        from PyQt5.QtGui import QPixmap
        self.btn_search.setEnabled(True)
        if not result:
            self.status_label.setText("Show not found! Try another name.")
            self.poster_label.hide()
            return
            
        self.current_show = result['show']
        self.episodes_map = result['episodes']
        
        if result.get("poster_data"):
            pixmap = QPixmap()
            pixmap.loadFromData(result["poster_data"])
            self.poster_label.setPixmap(pixmap.scaled(90, 130, Qt.KeepAspectRatio, Qt.SmoothTransformation))
            self.poster_label.show()
        else:
            self.poster_label.setText("No Poster")
            self.poster_label.show()
            
        folder_name = smart_renamer.generate_folder_name(self.current_show, is_movie=False)
        self.status_label.setText(f"Found: {self.current_show['name']} ({len(self.episodes_map)} episodes).\nFolder Name: {folder_name}")
        self.refresh_table()
        
    def on_movie_search_finished(self, result, row_index):
        self.btn_search.setEnabled(True)
        if not result or row_index >= len(self.files_to_rename):
            self.status_label.setText("Movie not found! Try another search query.")
            return
            
        movie = result['movie']
        item = self.files_to_rename[row_index]
        item["matched_movie"] = movie
        item["poster_data"] = result.get("poster_data") or b""
        
        proposed = smart_renamer.generate_new_name(item["path"], movie, is_movie=True)
        item["proposed"] = proposed
        item["status"] = "Ready" if proposed else "Match Failed"
        
        self.refresh_table()
        self.table.selectRow(row_index)

    def on_row_selected(self):
        from PyQt5.QtGui import QPixmap
        row = self.table.currentRow()
        if row < 0 or row >= len(self.files_to_rename):
            return
            
        item = self.files_to_rename[row]
        
        if self.is_movie_mode:
            movie = item.get("matched_movie")
            if movie:
                folder_name = smart_renamer.generate_folder_name(movie, is_movie=True)
                self.status_label.setText(f"Matched: {movie['name']} ({movie['year']})\nFolder Name: {folder_name}")
                poster_data = item.get("poster_data")
                if poster_data:
                    pixmap = QPixmap()
                    pixmap.loadFromData(poster_data)
                    self.poster_label.setPixmap(pixmap.scaled(90, 130, Qt.KeepAspectRatio, Qt.SmoothTransformation))
                    self.poster_label.show()
                else:
                    self.poster_label.setText("No Poster")
                    self.poster_label.show()
            else:
                self.status_label.setText("No match found for this file. Click Search above to match manually.")
                self.poster_label.hide()

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
            
    def dropEvent(self, event):
        if not self.is_movie_mode and not self.current_show:
            QMessageBox.warning(self, "No Show", "Please search for a TV show first before dropping files.")
            return

        video_exts = (".mp4", ".mkv", ".avi", ".mov", ".wmv", ".ts")
        dropped_files = []
        for url in event.mimeData().urls():
            path = url.toLocalFile()
            if os.path.isfile(path) and path.lower().endswith(video_exts):
                dropped_files.append(path)
            elif os.path.isdir(path):
                for root, _, files in os.walk(path):
                    for file in files:
                        if file.lower().endswith(video_exts):
                            dropped_files.append(os.path.join(root, file))

        for path in dropped_files:
            self.add_file(path, defer_match=True)
        if dropped_files:
            self.refresh_table()
            if self.is_movie_mode:
                self.trigger_auto_matching()

    def add_file(self, path, defer_match=False):
        if any(f["path"] == path for f in self.files_to_rename):
            return

        if self.is_movie_mode:
            self.files_to_rename.append({
                "path": path,
                "proposed": "",
                "status": "Matching...",
                "matched_movie": None,
                "poster_data": b"",
            })
            if not defer_match:
                self.refresh_table()
                self.trigger_auto_matching()
        else:
            new_name = smart_renamer.generate_new_name(path, self.current_show, self.episodes_map, self.season_spin.value())
            self.files_to_rename.append({
                "path": path,
                "proposed": new_name,
                "status": "Ready" if new_name else "Match Failed",
                "matched_movie": None,
                "poster_data": b"",
            })
            if not defer_match:
                self.refresh_table()

    def trigger_auto_matching(self):
        if self.auto_match_thread and self.auto_match_thread.isRunning():
            return

        matching_items = [f for f in self.files_to_rename if f["status"] == "Matching..."]
        if not matching_items:
            return

        self.status_label.setText(f"Auto-matching {len(matching_items)} movie files...")
        self.auto_match_thread = MovieAutoMatchThread(matching_items, parent=self)
        self.auto_match_thread.progress.connect(self.on_auto_match_progress)
        self.auto_match_thread.match_finished.connect(self.on_auto_match_finished)
        self.auto_match_thread.start()

    def on_auto_match_progress(self, file_path, proposed_name, movie_info, poster_bytes):
        item = next((f for f in self.files_to_rename if f["path"] == file_path), None)
        if item is not None:
            if movie_info:
                item["proposed"] = proposed_name
                item["status"] = "Ready"
                item["matched_movie"] = movie_info
                item["poster_data"] = poster_bytes
            else:
                item["status"] = "Match Failed"
            self.refresh_table()

    def on_auto_match_finished(self):
        # If more files were dropped while the previous batch was matching, pick them up now
        if any(f["status"] == "Matching..." for f in self.files_to_rename):
            self.trigger_auto_matching()
            return
        self.status_label.setText("Auto-matching complete! Select a row to preview poster or search manually.")
        self.refresh_table()

    def refresh_table(self):
        self.table.blockSignals(True)
        self.table.setRowCount(len(self.files_to_rename))
        can_apply = False
        
        for i, item in enumerate(self.files_to_rename):
            filename_item = QTableWidgetItem(os.path.basename(item["path"]))
            filename_item.setForeground(Qt.white if item["status"] != "Renamed" else Qt.gray)
            self.table.setItem(i, 0, filename_item)
            
            if not self.is_movie_mode and self.current_show and item["status"] != "Renamed":
                item["proposed"] = smart_renamer.generate_new_name(item["path"], self.current_show, self.episodes_map, self.season_spin.value())
                if item["proposed"]:
                    item["status"] = "Ready"
                else:
                    item["status"] = "Match Failed"
            
            proposed_item = QTableWidgetItem(item["proposed"] or "Unknown")
            proposed_item.setForeground(Qt.white if item["status"] != "Renamed" else Qt.gray)
            self.table.setItem(i, 1, proposed_item)
            
            status_item = QTableWidgetItem(item["status"])
            if item["status"] == "Ready":
                status_item.setForeground(Qt.green)
                can_apply = True
            elif item["status"] == "Renamed":
                status_item.setForeground(Qt.gray)
            elif item["status"] == "Matching...":
                status_item.setForeground(Qt.yellow)
            else:
                status_item.setForeground(Qt.red)
            self.table.setItem(i, 2, status_item)
            
        self.btn_apply.setEnabled(can_apply)
        self.table.blockSignals(False)

    def clear_list(self):
        self.files_to_rename = []
        self.table.setRowCount(0)
        self.poster_label.hide()
        if self.is_movie_mode:
            self.status_label.setText("Drop movie files below. They will be auto-matched to movie metadata.")
        else:
            self.status_label.setText("Search for a show, then drop video files below.")
        self.refresh_table()
        
    def apply_renames(self):
        success_count = 0
        for item in self.files_to_rename:
            if item["status"] == "Ready" and item["proposed"]:
                try:
                    directory = os.path.dirname(item["path"])
                    new_path = os.path.join(directory, item["proposed"])
                    if os.path.normcase(os.path.abspath(item["path"])) == os.path.normcase(os.path.abspath(new_path)):
                        item["status"] = "Renamed"
                        continue
                    if os.path.exists(new_path):
                        item["status"] = "Skipped (target exists)"
                        continue
                    os.rename(item["path"], new_path)
                    item["status"] = "Renamed"
                    item["path"] = new_path
                    success_count += 1
                except Exception as e:
                    item["status"] = f"Error: {e}"

        self.refresh_table()
        QMessageBox.information(self, "Done", f"Successfully renamed {success_count} files!")

    def done(self, result):
        for t in (getattr(self, "auto_match_thread", None), getattr(self, "search_thread", None)):
            if t and t.isRunning():
                t.requestInterruption()
                t.wait(2000)
        super().done(result)


class FirstRunWizardDialog(QDialog):
    """ 3-step setup wizard for first launch (Word lists -> AI model & Language -> Hardware & View Mode) """
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Welcome to MovieMuter — Quick Setup")
        self.setFixedSize(620, 440)
        self.setStyleSheet("""
            QDialog { background-color: #121214; color: #f5f5f7; font-family: -apple-system, sans-serif; }
            QLabel { color: #f5f5f7; }
            QPushButton { background-color: #0a84ff; color: white; border-radius: 8px; padding: 10px 20px; font-weight: bold; font-size: 13px; }
            QComboBox { background-color: #1c1c1e; color: #f5f5f7; border: 1px solid #2c2c2e; border-radius: 6px; padding: 8px; font-size: 13px; }
        """)
        
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 20, 24, 20)
        
        self.stacked = QStackedWidget()
        
        # Step 1: Word Lists
        step1 = QWidget()
        l1 = QVBoxLayout(step1)
        l1.setSpacing(12)
        title1 = QLabel("Step 1 of 3: Select Mute Preset Profile")
        title1.setStyleSheet("font-size: 16px; font-weight: bold; color: #32d74b;")
        l1.addWidget(title1)
        desc1 = QLabel("Choose which filter preset MovieMuter will use by default when cleaning movies:")
        desc1.setWordWrap(True)
        l1.addWidget(desc1)
        
        self.preset_choice = QComboBox()
        self.preset_choice.addItems(["Clean (Profanity & Blasphemy)", "DreamClean (All Mutes Included)"])
        l1.addWidget(self.preset_choice)
        l1.addStretch()
        self.stacked.addWidget(step1)
        
        # Step 2: Model & Language
        step2 = QWidget()
        l2 = QVBoxLayout(step2)
        l2.setSpacing(12)
        title2 = QLabel("Step 2 of 3: Whisper AI Model & Language")
        title2.setStyleSheet("font-size: 16px; font-weight: bold; color: #32d74b;")
        l2.addWidget(title2)
        
        l2.addWidget(QLabel("Whisper AI Model:"))
        self.model_choice = QComboBox()
        self.model_choice.addItems(["base.en (Fastest - Default)", "medium.en (High Accuracy)", "large-v3-turbo (Best Balance)"])
        self.model_choice.setCurrentIndex(0)
        l2.addWidget(self.model_choice)
        
        l2.addWidget(QLabel("Primary Movie Language:"))
        self.lang_choice = QComboBox()
        self.lang_choice.addItems(["English (en)", "Spanish (es)", "French (fr)", "German (de)", "Auto-Detect (auto)"])
        l2.addWidget(self.lang_choice)
        l2.addStretch()
        self.stacked.addWidget(step2)
        
        # Step 3: Hardware & View Mode
        step3 = QWidget()
        l3 = QVBoxLayout(step3)
        l3.setSpacing(12)
        title3 = QLabel("Step 3 of 3: Interface View Mode & Hardware")
        title3.setStyleSheet("font-size: 16px; font-weight: bold; color: #32d74b;")
        l3.addWidget(title3)
        
        l3.addWidget(QLabel("Select Interface View Mode:"))
        self.mode_choice = QComboBox()
        self.mode_choice.addItems(["Modern Mode (Sleek Visual Cards)", "Power User Mode (Detailed Console Grid)"])
        l3.addWidget(self.mode_choice)
        
        cuda_ready = cuda_manager.is_cuda_installed()
        self.hw_info = QLabel(
            "Hardware Check: NVIDIA CUDA drivers are installed & ready."
            if cuda_ready
            else "Hardware Check: CUDA drivers not installed yet (click GPU badge in main window to install)."
        )
        self.hw_info.setStyleSheet(
            "color: #32d74b; font-weight: bold; font-size: 13px;"
            if cuda_ready
            else "color: #ff9f0a; font-weight: bold; font-size: 13px;"
        )
        self.hw_info.setWordWrap(True)
        l3.addWidget(self.hw_info)
        l3.addStretch()
        self.stacked.addWidget(step3)
        
        layout.addWidget(self.stacked, stretch=1)
        
        # Buttons
        btn_layout = QHBoxLayout()
        self.btn_back = QPushButton("Back")
        self.btn_back.setStyleSheet("background-color: #2c2c2e; color: #f5f5f7;")
        self.btn_back.clicked.connect(self.go_back)
        self.btn_back.hide()
        
        self.btn_next = QPushButton("Next ➔")
        self.btn_next.clicked.connect(self.go_next)
        
        btn_layout.addWidget(self.btn_back)
        btn_layout.addStretch()
        btn_layout.addWidget(self.btn_next)
        layout.addLayout(btn_layout)
        
    def go_back(self):
        curr = self.stacked.currentIndex()
        if curr > 0:
            self.stacked.setCurrentIndex(curr - 1)
            self.btn_next.setText("Next ➔")
            if curr - 1 == 0:
                self.btn_back.hide()
                
    def go_next(self):
        curr = self.stacked.currentIndex()
        if curr < 2:
            self.stacked.setCurrentIndex(curr + 1)
            self.btn_back.show()
            if curr + 1 == 2:
                self.btn_next.setText("Finish Setup ✅")
        else:
            try:
                spath = get_settings_path()
                cfg = {}
                if os.path.exists(spath):
                    with open(spath, "r", encoding="utf-8") as f:
                        cfg = json.load(f)
                cfg["wizard_completed"] = True
                model_str = self.model_choice.currentText().split(" ")[0]
                cfg["whisper_model"] = model_str
                lang_code = self.lang_choice.currentText().split(" ")[-1].replace("(", "").replace(")", "")
                cfg["language"] = lang_code
                mode_code = "modern" if "Modern" in self.mode_choice.currentText() else "power_user"
                cfg["view_mode"] = mode_code
                with open(spath, "w", encoding="utf-8") as f:
                    json.dump(cfg, f, indent=4)
            except Exception as e:
                print("Wizard save error:", e)
            self.accept()


class DemucsStatusWorker(QThread):
    """Non-blocking background probe for HTDemucs runtime & cached model status."""
    status_ready = pyqtSignal(dict)

    def run(self):
        try:
            st = vocal_separator.get_status()
            self.status_ready.emit(st)
        except Exception:
            self.status_ready.emit({"available": False})


class MovieMuterUI(QWidget):
    def __init__(self):
        super().__init__()
        self.filter_words = []
        self.clean_words = []
        self.dreamclean_words = []
        self.word_counts = {}
        self.selected_words = set()
        self.current_movie_path = ""
        self.is_analyzed = False
        self.movie_just_finished = False
        self.current_edition = "Clean"
        self.processing_queue = []
        self.is_batch_mode = False
        self.original_size = 0.0
        self.current_size = 0.0
        self.whisper_model = "base.en"
        self.applied_mutes = []
        self.final_output_path = ""
        self.audio_tracks = []
        self.selected_audio_track_index = 0
        self.is_series_mode = False
        self._current_version_name = ""
        self.audio_backup_enabled = False
        self.audio_backup_dir = ""
        self.verification_queue = []
        self.rebuilding_queue_idx = -1
        self.thread = None
        self._probe_worker = None
        self._demucs_probe_worker = None
        self._demucs_status = None
        self._watch_worker = None
        self._demucs_install_thread = None
        self.cuda_thread = None
        self._retiring_threads = []
        self._watch_pending_queue = []
        self._media_duration = 0.0
        self._out_time_start = None
        self._single_used_versions = False
        self._active_run_mode = "full"
        self.load_settings()
        self.initUI()
        self.load_verification_queue()
        self.update_queue_ui()

        # ETA Countdown Timer
        self.eta_timer = QTimer(self)
        self.eta_timer.timeout.connect(self.tick_eta)
        self.remaining_seconds = 0
        self._eta_rate = None
        self._eta_last_prog = 0
        self._eta_last_time = None
        self._encode_start = None
        self._reopen_verify_after = False

        # Setup stdout redirection (save originals to restore in closeEvent)
        self._orig_stdout = sys.stdout
        self._orig_stderr = sys.stderr
        self.redirector = StdoutRedirector(self)
        self.redirector.text_written.connect(self.handle_log_line)
        sys.stdout = self.redirector
        sys.stderr = self.redirector

        # Preflight check for ffmpeg/ffprobe (skip offscreen tests)
        if QApplication.platformName() != "offscreen":
            QTimer.singleShot(250, self._check_ffmpeg_preflight)
            QTimer.singleShot(300, self._start_demucs_status_probe)
            QTimer.singleShot(450, self._sync_watch_folder_worker)

        self._apply_view_mode()

        # First run wizard check (delayed slightly so window initializes)
        if not getattr(self, "wizard_completed", True):
            QTimer.singleShot(400, self.check_first_run_wizard)

    def _apply_view_mode(self):
        """Apply Modern vs Power User interface view mode cleanly."""
        is_power = (getattr(self, "view_mode", "modern") == "power_user")
        if hasattr(self, "chk_show_zero_words"):
            self.chk_show_zero_words.setChecked(is_power)
        if hasattr(self, "log_box"):
            font_sz = "12px" if is_power else "11px"
            self.log_box.setMinimumHeight(200 if is_power else 140)
            self.log_box.setStyleSheet(
                f"QPlainTextEdit {{ background-color: #111113; color: #32d74b; "
                f"border: 1px solid #2a2a2e; border-radius: 8px; "
                f"padding: 8px; font-family: 'Consolas', monospace; font-size: {font_sz}; }}"
            )

    def _retire_thread(self, th):
        """Safely retire a QThread so Python never destroys it while isRunning() is True
        (preventing Qt5Core.dll qFatal 0xc0000409 crashes).
        """
        if th is None:
            return
        try:
            th.requestInterruption()
        except Exception:
            pass
        try:
            if not th.isRunning():
                th.deleteLater()
                return
        except RuntimeError:
            return
        if th not in self._retiring_threads:
            self._retiring_threads.append(th)

        def _cleanup(t=th):
            try:
                if t in self._retiring_threads:
                    self._retiring_threads.remove(t)
                t.deleteLater()
            except Exception:
                pass

        try:
            th.finished.connect(_cleanup)
        except Exception:
            pass

    def _sync_watch_folder_worker(self):
        """Start or stop WatchFolderThread to match current watch_folder_enabled setting."""
        if self._watch_worker is not None:
            if self._watch_worker.isRunning():
                self._watch_worker.requestInterruption()
                self._watch_worker.wait(1500)
            self._retire_thread(self._watch_worker)
            self._watch_worker = None
        if getattr(self, "watch_folder_enabled", False) and getattr(self, "watch_folder", ""):
            folder = self.watch_folder.strip()
            if os.path.isdir(folder):
                self._watch_worker = watch_folder.WatchFolderThread(folder, parent=self)
                self._watch_worker.new_file_ready.connect(self._on_watch_folder_file_ready)
                self._watch_worker.status_changed.connect(
                    lambda msg: self.log_box.appendPlainText(f"[Watch Folder] {msg}")
                )
                self._watch_worker.start()

    def _on_watch_folder_file_ready(self, file_path):
        """Auto-enqueue newly stabilized video from Watch Folder (skips already-cleaned files).

        If a job is currently busy, queues the file into _watch_pending_queue so it is
        automatically processed as soon as the active run completes (never silently dropped!).
        """
        if not file_path or not os.path.isfile(file_path):
            return
        if engine_shared.is_already_cleaned_filename(file_path):
            return
        self.log_box.appendPlainText(f"[Watch Folder] New file ready: {os.path.basename(file_path)}")
        if not self.selected_words:
            self.selected_words = set(self.clean_words or self.filter_words)
            self.current_edition = "Clean"
        if self._is_busy():
            if file_path not in self._watch_pending_queue:
                self._watch_pending_queue.append(file_path)
            self.log_box.appendPlainText(
                f"[Watch Folder] Queued behind active job ({len(self._watch_pending_queue)} waiting)."
            )
            return
        self.processing_queue = [file_path]
        self.is_batch_mode = True
        self.update_queue_ui()
        self.start_batch(force_auto_track=True)

    def _drain_watch_pending_queue(self):
        """Kick off any Watch Folder files that arrived while another job was running."""
        if self._is_busy() or not self._watch_pending_queue:
            return
        pending = [p for p in self._watch_pending_queue if os.path.isfile(p)]
        self._watch_pending_queue = []
        if not pending:
            return
        self.log_box.appendPlainText(f"[Watch Folder] Starting {len(pending)} queued file(s)...")
        if not self.selected_words:
            self.selected_words = set(self.clean_words or self.filter_words)
            self.current_edition = "Clean"
        self.processing_queue = pending
        self.is_batch_mode = True
        self.update_queue_ui()
        self.start_batch(force_auto_track=True)

    def _start_demucs_status_probe(self):
        if self._demucs_probe_worker and self._demucs_probe_worker.isRunning():
            return
        self._demucs_probe_worker = DemucsStatusWorker(self)
        self._demucs_probe_worker.status_ready.connect(self._on_demucs_status_ready)
        self._demucs_probe_worker.start()

    def _on_demucs_status_ready(self, st):
        self._demucs_status = st or {"available": False}
        if not hasattr(self, "demucs_pill"):
            return
        if self._demucs_status.get("available"):
            gpu = (self._demucs_status.get("gpu_name") or "").replace("NVIDIA GeForce ", "").strip()
            if self._demucs_status.get("has_cuda") and gpu:
                self.demucs_pill.setText(f"⚡ HTDemucs • {gpu}")
            elif self._demucs_status.get("has_cuda"):
                self.demucs_pill.setText("⚡ HTDemucs • CUDA")
            else:
                self.demucs_pill.setText("✓ HTDemucs • CPU")
            self.demucs_pill.setStyleSheet(
                "background-color: #16301d; color: #32d74b; border: 1px solid #245c32; "
                "border-radius: 10px; padding: 2px 8px; font-size: 10px; font-weight: bold;"
            )
            self.chk_htdemucs_front.setEnabled(True)
        else:
            self.demucs_pill.setText("HTDemucs Not Found")
            self.demucs_pill.setStyleSheet(
                "background-color: #2b2214; color: #ff9f0a; border: 1px solid #5c4318; "
                "border-radius: 10px; padding: 2px 8px; font-size: 10px; font-weight: bold;"
            )

    def _is_busy(self):
        return bool(self.thread and self.thread.isRunning())

    def _check_ffmpeg_preflight(self):
        ff, fp = engine_shared.check_ffmpeg_available()
        if not ff or not fp:
            missing = " and ".join(x for x, p in (("ffmpeg", ff), ("ffprobe", fp)) if not p)
            QMessageBox.warning(
                self,
                "FFmpeg Not Found",
                f"{missing} was not found on your system PATH.\n\n"
                "MovieMuter requires FFmpeg to extract and remux movie audio.\n"
                "Please install FFmpeg (e.g. via winget install Gyan.FFmpeg) and restart MovieMuter.",
            )

    def _update_pipeline_step(self, active_step):
        """Update the 4-step visual pipeline indicator (1=Extract, 2=Whisper, 3=Mute, 4=Verify/Done)."""
        steps = [
            (1, self.step_1_lbl, "1. Extract Audio"),
            (2, self.step_2_lbl, "2. AI Whisper"),
            (3, self.step_3_lbl, "3. Mute & Remux"),
            (4, self.step_4_lbl, "4. Verify & Save"),
        ]
        for num, lbl, text in steps:
            if active_step <= 0:
                lbl.setText(f"[ ] {text}")
                lbl.setStyleSheet("color: #636366;")
            elif num < active_step or active_step >= 5:
                lbl.setText(f"[✓] {text}")
                lbl.setStyleSheet("color: #32d74b;")
            elif num == active_step:
                lbl.setText(f"[●] {text}")
                lbl.setStyleSheet("color: #0a84ff; font-weight: bold;")
            else:
                lbl.setText(f"[ ] {text}")
                lbl.setStyleSheet("color: #636366;")

    def check_first_run_wizard(self):
        if not getattr(self, 'wizard_completed', True):
            dlg = FirstRunWizardDialog(self)
            if dlg.exec_() == QDialog.Accepted:
                self.load_settings()

    def load_settings(self, preserve_counts=False):
        # Default settings
        default_filter = ["jesus christ", "oh my god", "jesus", "christ", "god", "goddamn"]
        default_clean = ["jesus christ", "goddamn"]
        default_dream = ["jesus", "christ", "god", "oh my god"]
        prev_counts = dict(self.word_counts) if preserve_counts else {}

        path = get_settings_path()
        try:
            if not os.path.exists(path):
                with open(path, "w", encoding="utf-8") as f:
                    json.dump({
                        "filter_words": default_filter,
                        "clean_words": default_clean,
                        "dreamclean_words": default_dream,
                        "custom_presets": {},
                        "start_padding": 0.15,
                        "end_padding": 0.3,
                        "fade_duration": 0.15,
                        "wizard_completed": False,
                        "log_format": "txt",
                        "view_mode": "modern",
                        "language": "en"
                    }, f, indent=4)

            with open(path, "r", encoding="utf-8") as f:
                config = json.load(f)
                if not isinstance(config, dict):
                    config = {}
                self.filter_words = config.get("filter_words", default_filter)
                self.clean_words = config.get("clean_words", default_clean)
                self.dreamclean_words = config.get("dreamclean_words", default_dream)
                self.custom_presets = config.get("custom_presets", {})
                self.whisper_model = config.get("whisper_model", "base.en")
                self.model_cache_dir = config.get("model_cache_dir", "")
                self.discord_webhook_url = config.get("discord_webhook", "")
                self.start_padding = config.get("start_padding", 0.15)
                self.end_padding = config.get("end_padding", 0.3)
                self.fade_duration = config.get("fade_duration", 0.15)
                self.initial_prompt = config.get("initial_prompt", "This audio contains uncensored dialogue with profanity.")
                self.fuzzy_matching = config.get("fuzzy_matching", True)
                self.fuzzy_threshold = config.get("fuzzy_threshold", 0.82)
                self.speech_capture_mode = config.get("speech_capture_mode", "balanced")
                self.dialogue_boost = config.get("dialogue_boost", False)
                self.vocal_separation = config.get("vocal_separation", True)
                self.vocal_only_mute = config.get("vocal_only_mute", True)
                self.center_only_mute = config.get("center_only_mute", False)
                self.htdemucs_cache_dir = config.get("htdemucs_cache_dir", "")
                self.log_format = config.get("log_format", "txt")
                self.view_mode = config.get("view_mode", "modern")
                self.theme_name = config.get("theme", "dark_gray")
                self.language = config.get("language", "en")
                self.watch_folder = config.get("watch_folder", "")
                self.watch_folder_enabled = config.get("watch_folder_enabled", False)
                self.wizard_completed = config.get("wizard_completed", True)
                self.audio_backup_enabled = config.get("audio_backup_enabled", False)
                self.audio_backup_dir = config.get("audio_backup_dir", "")
        except Exception as e:
            print(f"DEBUG: Error loading settings: {e}")
            self.filter_words = default_filter
            self.clean_words = default_clean
            self.dreamclean_words = default_dream
            self.custom_presets = {}
            self.whisper_model = "base.en"
            self.model_cache_dir = ""
            self.discord_webhook_url = ""
            self.start_padding = 0.15
            self.end_padding = 0.3
            self.fade_duration = 0.15
            self.initial_prompt = "This audio contains uncensored dialogue with profanity."
            self.fuzzy_matching = True
            self.fuzzy_threshold = 0.82
            self.speech_capture_mode = "balanced"
            self.dialogue_boost = False
            self.vocal_separation = True
            self.vocal_only_mute = True
            self.center_only_mute = False
            self.htdemucs_cache_dir = ""
            self.log_format = "txt"
            self.view_mode = "modern"
            self.theme_name = "dark_gray"
            self.language = "en"
            self.watch_folder = ""
            self.watch_folder_enabled = False
            self.wizard_completed = True
            self.audio_backup_enabled = False
            self.audio_backup_dir = ""

        # Build active presets dictionary
        self.presets = {
            "Clean": self.clean_words,
            "DreamClean": self.dreamclean_words
        }
        for name, words in self.custom_presets.items():
            self.presets[name] = words

        preset_words_flat = []
        for p in self.presets.values():
            preset_words_flat.extend(p)
        self.all_possible_words = list(set(self.filter_words + preset_words_flat))
        self.word_counts = {word: prev_counts.get(word, 0) for word in self.all_possible_words}

    def get_theme_stylesheet(self):
        theme = getattr(self, "theme_name", "dark_gray")
        if theme == "oled_black":
            bg_base = "#000000"
            bg_panel = "#0d0d0d"
            bg_card = "#141414"
            bg_border = "#262626"
            accent = "#0a84ff"
            accent_green = "#30d158"
        elif theme == "midnight":
            # Deep Slate Dark Gray (no blue/purple saturation)
            bg_base = "#141517"
            bg_panel = "#1c1d20"
            bg_card = "#242528"
            bg_border = "#323438"
            accent = "#0a84ff"
            accent_green = "#32d74b"
        else:
            # Dark Gray (Default - clean neutral matte dark gray)
            bg_base = "#18181a"
            bg_panel = "#202023"
            bg_card = "#28282b"
            bg_border = "#38383c"
            accent = "#0a84ff"
            accent_green = "#32d74b"

        return f"""
            QWidget {{ color: #f5f5f7; font-family: '-apple-system', 'Segoe UI', sans-serif; }}
            MovieMuterUI {{ background-color: {bg_base}; }}
            
            QDialog, QMessageBox, QProgressDialog, QInputDialog {{
                background-color: {bg_panel};
                color: #f5f5f7;
            }}
            QDialog QLabel, QMessageBox QLabel, QProgressDialog QLabel, QInputDialog QLabel {{
                color: #f5f5f7;
                background-color: transparent;
            }}
            QDialog QPushButton, QMessageBox QPushButton, QProgressDialog QPushButton, QInputDialog QPushButton {{
                background-color: {accent};
                color: #ffffff;
                border-radius: 6px;
                padding: 6px 18px;
                font-weight: bold;
                font-size: 13px;
                min-width: 65px;
                min-height: 24px;
                border: none;
            }}
            QDialog QPushButton:hover, QMessageBox QPushButton:hover, QProgressDialog QPushButton:hover, QInputDialog QPushButton:hover {{
                background-color: #0070e0;
            }}
            QDialog QPushButton:disabled, QMessageBox QPushButton:disabled, QProgressDialog QPushButton:disabled, QInputDialog QPushButton:disabled {{
                background-color: {bg_card};
                color: #636366;
            }}
            QDialog QLineEdit, QMessageBox QLineEdit, QInputDialog QLineEdit {{
                background-color: {bg_base};
                color: #f5f5f7;
                border: 1px solid {bg_border};
                border-radius: 6px;
                padding: 6px;
            }}
            QComboBox {{
                background-color: {bg_panel};
                color: #f5f5f7;
                border: 1px solid {bg_border};
                border-radius: 8px;
                padding: 8px 12px;
                font-size: 13px;
            }}
            QComboBox:focus, QComboBox:on {{
                border: 1px solid {accent};
            }}
            QComboBox QAbstractItemView {{
                background-color: {bg_panel};
                color: #f5f5f7;
                selection-background-color: {accent};
                selection-color: #ffffff;
                border: 1px solid {bg_border};
                outline: none;
                padding: 4px;
            }}
            QComboBox::drop-down {{
                border: none;
                padding-right: 8px;
            }}
            QProgressDialog QProgressBar {{
                border: 1px solid {bg_border};
                background-color: {bg_base};
                border-radius: 6px;
                text-align: center;
                color: #f5f5f7;
                height: 20px;
            }}
            QProgressDialog QProgressBar::chunk {{
                background-color: {accent};
                border-radius: 5px;
            }}

            QTextEdit {{ background-color: {bg_base}; color: {accent_green}; border: 1px solid {bg_border}; border-radius: 8px; padding: 10px; font-family: 'Consolas', monospace; font-size: 12px; }}
            QPushButton {{ background-color: {accent}; color: white; border-radius: 10px; padding: 10px 18px; font-weight: bold; font-size: 13px; border: none; }}
            QPushButton:hover {{ background-color: #0070e0; }}
            QPushButton:disabled {{ background-color: {bg_panel}; color: #636366; }}
            
            QPushButton#DropZone {{ background-color: {bg_panel}; border: 2px dashed {bg_border}; border-radius: 12px; padding: 14px 18px; font-size: 13px; color: #f5f5f7; }}
            QPushButton#DropZone:hover {{ border-color: {accent}; background-color: {bg_card}; }}
            QPushButton#DropZone[state="ready"] {{ background-color: {accent}; border: none; border-radius: 10px; padding: 11px 18px; font-size: 14px; color: #ffffff; }}
            QPushButton#DropZone[state="ready"]:hover {{ background-color: #0070e0; }}
            QPushButton#DropZone[state="mute"] {{ background-color: {accent_green}; border: none; border-radius: 10px; padding: 11px 18px; font-size: 14px; color: #0a0a0c; }}
            QPushButton#DropZone[state="mute"]:hover {{ background-color: #28b840; }}
            QPushButton#DropZone:disabled {{ background-color: {bg_card}; border: 1px solid {bg_border}; color: #8e8e93; }}
            
            QPushButton#WordBadge {{ background-color: {bg_panel}; color: #f5f5f7; border-radius: 6px; padding: 5px 10px; font-weight: 600; font-size: 11px; border: 1px solid {bg_border}; text-align: center; }}
            QPushButton#WordBadge[selected="true"] {{ background-color: {accent}; color: #ffffff; border-color: #30d1ff; }}
            QPushButton#WordBadge:hover {{ background-color: {bg_card}; }}
            QPushButton#WordBadge[selected="true"]:hover {{ background-color: #0070e0; }}
            
            QPushButton#PresetBtn {{ background-color: {accent_green}; color: black; border-radius: 8px; padding: 8px 12px; font-weight: bold; font-size: 13px; }}
            QPushButton#PresetBtn:hover {{ background-color: #28b840; }}
            
            QLabel#CountBadge {{ color: #ff9f0a; font-weight: bold; }}
            
            QPushButton#GPUIndicator {{ background-color: {bg_panel}; color: #f5f5f7; border-radius: 12px; padding: 4px 10px; font-weight: bold; font-size: 11px; border: 1px solid {bg_border}; }}
            QPushButton#GPUIndicator[ready="true"] {{ background-color: {accent_green}; color: black; border: none; }}
            QPushButton#GPUIndicator[ready="false"] {{ background-color: #ff9f0a; color: black; border: none; }}
            
            QFrame#NavBar {{ background-color: #1a1a1c; border-bottom: 1px solid #2a2a2e; }}
            QPushButton#NavBtn {{ background-color: transparent; color: #a1a1a6; border-radius: 8px; padding: 7px 13px; font-weight: bold; font-size: 12px; border: none; }}
            QPushButton#NavBtn:hover {{ background-color: #2c2c2e; color: #f5f5f7; }}
            QPushButton#NavBtn[active="true"] {{ background-color: #0a84ff; color: white; }}
            QPushButton#SubNavBtn {{ background-color: transparent; color: #a1a1a6; border-radius: 6px; padding: 5px 11px; font-weight: 600; font-size: 11px; border: none; }}
            QPushButton#SubNavBtn:hover {{ background-color: #38383c; color: #f5f5f7; }}
            QPushButton#SubNavBtn[active="true"] {{ background-color: #2c2c2e; color: #f5f5f7; border: 1px solid #0a84ff; }}
            QTextEdit#LogBox {{ background-color: #111113; color: #32d74b; border: 1px solid {bg_border}; border-radius: 8px; padding: 10px; font-family: 'Consolas', monospace; font-size: 12px; }}
        """

    def _set_nav_active(self, active_top, active_sub=None):
        """Update visual state of the top-bar nav and optional sub-tabs."""
        for btn_name, btn in [
            ("muting", self.btn_nav_muting),
            ("subtitles", self.btn_nav_subtitles),
            ("renamer", self.btn_nav_renamer),
        ]:
            btn.setProperty("active", "true" if btn_name == active_top else "false")
            btn.style().unpolish(btn)
            btn.style().polish(btn)

        # Show/hide sub-tab bars (layouts have no setVisible — use their container widgets)
        self.muting_sub_bar_widget.setVisible(active_top == "muting")
        self.subtitles_sub_bar_widget.setVisible(active_top == "subtitles")

        if active_sub and active_top == "muting":
            for btn_name, btn in [("movie", self.btn_sub_movie), ("series", self.btn_sub_series)]:
                btn.setProperty("active", "true" if btn_name == active_sub else "false")
                btn.style().unpolish(btn)
                btn.style().polish(btn)

        if active_sub and active_top == "subtitles":
            for btn_name, btn in [
                ("censor", self.btn_sub_censor),
                ("gen", self.btn_sub_gen),
                ("align", self.btn_sub_align),
            ]:
                btn.setProperty("active", "true" if btn_name == active_sub else "false")
                btn.style().unpolish(btn)
                btn.style().polish(btn)

    def initUI(self):
        self.setWindowTitle('MovieMuter - Pro')
        self.resize(750, 580)
        self.setAcceptDrops(True)

        self.setStyleSheet(self.get_theme_stylesheet())

        # --- ROOT LAYOUT ---
        root_vbox = QVBoxLayout(self)
        root_vbox.setContentsMargins(0, 0, 0, 0)
        root_vbox.setSpacing(0)

        # ════════════════════════════════════════════
        # TOP NAVIGATION BAR  (dark gray frame)
        # ════════════════════════════════════════════
        nav_frame = QFrame()
        nav_frame.setObjectName("NavBar")
        nav_frame.setFixedHeight(100)          # room for 2 rows
        nav_frame_layout = QVBoxLayout(nav_frame)
        nav_frame_layout.setContentsMargins(12, 6, 12, 4)
        nav_frame_layout.setSpacing(4)

        # ── Row 1: logo  |  main tabs  |  GPU badge  |  settings ──
        row1 = QHBoxLayout()
        row1.setSpacing(8)

        app_title = QLabel("🎬 MovieMuter Pro")
        app_title.setStyleSheet("font-size: 15px; font-weight: bold; color: #f5f5f7; padding-right: 10px;")
        row1.addWidget(app_title)

        # Main tabs
        self.btn_nav_muting = QPushButton("🔇 Muting")
        self.btn_nav_muting.setObjectName("NavBtn")
        self.btn_nav_muting.setCursor(Qt.PointingHandCursor)
        self.btn_nav_muting.setProperty("active", "true")
        self.btn_nav_muting.clicked.connect(self._on_nav_muting)

        self.btn_nav_subtitles = QPushButton("💬 Subtitles")
        self.btn_nav_subtitles.setObjectName("NavBtn")
        self.btn_nav_subtitles.setCursor(Qt.PointingHandCursor)
        self.btn_nav_subtitles.setProperty("active", "false")
        self.btn_nav_subtitles.clicked.connect(self._on_nav_subtitles)

        self.btn_nav_renamer = QPushButton("✨ Renamer")
        self.btn_nav_renamer.setObjectName("NavBtn")
        self.btn_nav_renamer.setCursor(Qt.PointingHandCursor)
        self.btn_nav_renamer.setProperty("active", "false")
        self.btn_nav_renamer.clicked.connect(self._on_nav_renamer)

        for b in (self.btn_nav_muting, self.btn_nav_subtitles, self.btn_nav_renamer):
            row1.addWidget(b)

        row1.addStretch()

        self.gpu_badge = QPushButton("GPU CHECK")
        self.gpu_badge.setObjectName("GPUIndicator")
        self.gpu_badge.setCursor(Qt.PointingHandCursor)
        self.gpu_badge.clicked.connect(self.open_cuda_installer)
        row1.addWidget(self.gpu_badge)

        self.settings_btn = QPushButton("⚙")
        self.settings_btn.setStyleSheet(
            "QPushButton { background-color: transparent; color: #a1a1a6; font-size: 16px; "
            "border: 1px solid #3a3a3e; border-radius: 8px; font-weight: bold; padding: 5px 11px; } "
            "QPushButton:hover { color: #f5f5f7; border-color: #0a84ff; }"
        )
        self.settings_btn.setCursor(Qt.PointingHandCursor)
        self.settings_btn.clicked.connect(self.open_settings)
        row1.addWidget(self.settings_btn)

        nav_frame_layout.addLayout(row1)

        # ── Row 2: Muting sub-tabs (Movie / Series) ──
        self.muting_sub_bar = QHBoxLayout()
        self.muting_sub_bar_widget = QWidget()
        self.muting_sub_bar_widget.setLayout(self.muting_sub_bar)
        self.muting_sub_bar.setSpacing(4)
        self.muting_sub_bar.setContentsMargins(4, 0, 0, 0)

        self.btn_sub_movie = QPushButton("🎬 Movie")
        self.btn_sub_movie.setObjectName("SubNavBtn")
        self.btn_sub_movie.setCursor(Qt.PointingHandCursor)
        self.btn_sub_movie.setProperty("active", "true")
        self.btn_sub_movie.clicked.connect(lambda: self._on_sub_muting("movie"))

        self.btn_sub_series = QPushButton("📺 Series")
        self.btn_sub_series.setObjectName("SubNavBtn")
        self.btn_sub_series.setCursor(Qt.PointingHandCursor)
        self.btn_sub_series.setProperty("active", "false")
        self.btn_sub_series.clicked.connect(lambda: self._on_sub_muting("series"))

        self.muting_sub_bar.addWidget(self.btn_sub_movie)
        self.muting_sub_bar.addWidget(self.btn_sub_series)
        self.muting_sub_bar.addStretch()
        nav_frame_layout.addWidget(self.muting_sub_bar_widget)

        # ── Row 2b: Subtitles sub-tabs (Censor / Gen / Align) ──
        self.subtitles_sub_bar = QHBoxLayout()
        self.subtitles_sub_bar_widget = QWidget()
        self.subtitles_sub_bar_widget.setLayout(self.subtitles_sub_bar)
        self.subtitles_sub_bar.setSpacing(4)
        self.subtitles_sub_bar.setContentsMargins(4, 0, 0, 0)

        self.btn_sub_censor = QPushButton("🚫 Censor Subs")
        self.btn_sub_censor.setObjectName("SubNavBtn")
        self.btn_sub_censor.setCursor(Qt.PointingHandCursor)
        self.btn_sub_censor.setProperty("active", "false")
        self.btn_sub_censor.clicked.connect(lambda: self._on_sub_subtitles("censor"))

        self.btn_sub_gen = QPushButton("📝 Gen Subtitles")
        self.btn_sub_gen.setObjectName("SubNavBtn")
        self.btn_sub_gen.setCursor(Qt.PointingHandCursor)
        self.btn_sub_gen.setProperty("active", "false")
        self.btn_sub_gen.clicked.connect(lambda: self._on_sub_subtitles("gen"))

        self.btn_sub_align = QPushButton("📐 Align Subs")
        self.btn_sub_align.setObjectName("SubNavBtn")
        self.btn_sub_align.setCursor(Qt.PointingHandCursor)
        self.btn_sub_align.setProperty("active", "false")
        self.btn_sub_align.clicked.connect(lambda: self._on_sub_subtitles("align"))

        for b in (self.btn_sub_censor, self.btn_sub_gen, self.btn_sub_align):
            self.subtitles_sub_bar.addWidget(b)
        self.subtitles_sub_bar.addStretch()
        nav_frame_layout.addWidget(self.subtitles_sub_bar_widget)
        self.subtitles_sub_bar_widget.setVisible(False)   # hidden until Subtitles tab active

        # Keep old aliases for backward compatibility
        self.btn_movie_mode = self.btn_sub_movie
        self.btn_series_mode = self.btn_sub_series
        self.btn_subtitles = self.btn_nav_subtitles
        self.btn_censor_subs = self.btn_sub_censor

        root_vbox.addWidget(nav_frame)
        self.update_gpu_badge()

        # ── Content area with margins ──
        content_widget = QWidget()
        content_layout = QVBoxLayout(content_widget)
        content_layout.setContentsMargins(15, 10, 15, 15)
        content_layout.setSpacing(12)
        root_vbox.addWidget(content_widget)

        # --- TWO-COLUMN WORKSPACE ---
        two_col_layout = QHBoxLayout()
        two_col_layout.setSpacing(16)
        root_vbox = content_layout  # redirect rest of initUI to inner content_layout

        # ==========================================
        # LEFT PANEL: Status, Compact Pipeline, Audio Mode, Drop/Media, Log
        # ==========================================
        left_side = QVBoxLayout()
        left_side.setSpacing(8)

        # Status & ETA Header (compact single block — zero dead vertical space)
        status_box = QHBoxLayout()
        status_box.setContentsMargins(0, 0, 0, 0)
        status_box_v = QVBoxLayout()
        status_box_v.setSpacing(2)
        self.status_label = QLabel("Ready to process")
        self.status_label.setStyleSheet("font-size: 14px; font-weight: 700; color: #f5f5f7;")

        self.duration_label = QLabel("")
        self.duration_label.setStyleSheet("font-size: 11px; font-weight: 500; color: #ff9f0a;")

        self.size_label = QLabel("")
        self.size_label.setStyleSheet("font-size: 11px; font-weight: bold; color: #32d74b;")

        status_box_v.addWidget(self.status_label)
        status_sub = QHBoxLayout()
        status_sub.setSpacing(10)
        status_sub.addWidget(self.duration_label)
        status_sub.addWidget(self.size_label)
        status_sub.addStretch()
        status_box_v.addLayout(status_sub)
        status_box.addLayout(status_box_v)
        left_side.addLayout(status_box)

        # Compact Step-by-Step Pipeline Strip (ID-scoped CSS so child QLabels never get boxes!)
        self.step_container = QFrame()
        self.step_container.setObjectName("StepBar")
        self.step_container.setFixedHeight(32)
        self.step_container.setStyleSheet("""
            QFrame#StepBar {
                background-color: #1c1c1f;
                border: 1px solid #2c2c30;
                border-radius: 7px;
            }
            QFrame#StepBar QLabel {
                background-color: transparent;
                border: none;
                padding: 0px;
                font-size: 11px;
                font-weight: 600;
                color: #7a7a80;
            }
        """)
        step_layout = QHBoxLayout(self.step_container)
        step_layout.setContentsMargins(10, 0, 10, 0)
        step_layout.setSpacing(6)

        self.step_1_lbl = QLabel("1. Extract")
        self.step_arrow_1 = QLabel("›")
        self.step_arrow_1.setStyleSheet("color: #48484d; border: none;")
        self.step_2_lbl = QLabel("2. Whisper AI")
        self.step_arrow_2 = QLabel("›")
        self.step_arrow_2.setStyleSheet("color: #48484d; border: none;")
        self.step_3_lbl = QLabel("3. Mute & Remux")
        self.step_arrow_3 = QLabel("›")
        self.step_arrow_3.setStyleSheet("color: #48484d; border: none;")
        self.step_4_lbl = QLabel("4. Verify & Save")

        for w in (
            self.step_1_lbl, self.step_arrow_1,
            self.step_2_lbl, self.step_arrow_2,
            self.step_3_lbl, self.step_arrow_3,
            self.step_4_lbl,
        ):
            step_layout.addWidget(w)
        step_layout.addStretch()
        left_side.addWidget(self.step_container)

        # Progress bar (sleek 8px bar)
        self.progress_bar = QProgressBar()
        self.progress_bar.setValue(0)
        self.progress_bar.setFixedHeight(8)
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setStyleSheet(
            "QProgressBar { border: none; background-color: #161618; border-radius: 4px; } "
            "QProgressBar::chunk { background-color: #0a84ff; border-radius: 4px; }"
        )
        left_side.addWidget(self.progress_bar)

        self.prog_anim = QPropertyAnimation(self.progress_bar, b"value")
        self.prog_anim.setDuration(600)
        self.prog_anim.setEasingCurve(QEasingCurve.OutCubic)

        # Compact Audio Protection Mode Bar (1-click HTDemucs Vocal Mute / Extract control)
        self.mode_strip = QFrame()
        self.mode_strip.setObjectName("ModeStrip")
        self.mode_strip.setFixedHeight(38)
        self.mode_strip.setStyleSheet("""
            QFrame#ModeStrip {
                background-color: #1c1c1f;
                border: 1px solid #2c2c30;
                border-radius: 7px;
            }
            QFrame#ModeStrip QLabel {
                background: transparent;
                border: none;
                color: #a1a1a6;
                font-size: 11px;
                font-weight: 600;
            }
        """)
        mode_layout = QHBoxLayout(self.mode_strip)
        mode_layout.setContentsMargins(10, 4, 8, 4)
        mode_layout.setSpacing(8)

        mode_lbl = QLabel("Mute Mode:")
        self.mute_mode_front_combo = QComboBox()
        self.mute_mode_front_combo.setCursor(Qt.PointingHandCursor)
        self.mute_mode_front_combo.addItem("🎙️ HTDemucs Vocal-Only (Keep Music)", "vocal_ai")
        self.mute_mode_front_combo.addItem("🔇 Full-Track Silence", "full")
        self.mute_mode_front_combo.addItem("🎯 Center-Only (5.1 Legacy)", "center_only")
        self.mute_mode_front_combo.setStyleSheet(
            "QComboBox { background-color: #242428; color: #f5f5f7; border: 1px solid #38383c; "
            "border-radius: 5px; padding: 3px 8px; font-size: 11px; font-weight: 600; } "
            "QComboBox:hover { border-color: #0a84ff; }"
        )
        self.mute_mode_front_combo.setToolTip(
            "HTDemucs Vocal-Only strips 100% of voice + L/R reverb during profanity while keeping music & SFX playing."
        )
        self.mute_mode_front_combo.currentIndexChanged.connect(self._on_front_audio_mode_changed)

        self.chk_htdemucs_front = QCheckBox("AI Vocal Extract")
        self.chk_htdemucs_front.setCursor(Qt.PointingHandCursor)
        self.chk_htdemucs_front.setStyleSheet("color: #f5f5f7; font-size: 11px; font-weight: 600;")
        self.chk_htdemucs_front.setToolTip(
            "Uses HTDemucs to separate clean vocals before Whisper analyzes the movie so music & explosions never hide swear words."
        )
        self.chk_htdemucs_front.toggled.connect(self._on_front_htdemucs_toggled)

        self.demucs_pill = QLabel("HTDemucs...")
        self.demucs_pill.setStyleSheet(
            "background-color: #242428; color: #a1a1a6; border: 1px solid #38383c; "
            "border-radius: 10px; padding: 2px 8px; font-size: 10px; font-weight: bold;"
        )

        mode_layout.addWidget(mode_lbl)
        mode_layout.addWidget(self.mute_mode_front_combo, stretch=1)
        mode_layout.addWidget(self.chk_htdemucs_front)
        mode_layout.addWidget(self.demucs_pill)
        left_side.addWidget(self.mode_strip)

        # Real-time Media Information Card (ID-scoped CSS -> zero nested label borders!)
        self.media_card = QFrame()
        self.media_card.setObjectName("MediaCard")
        self.media_card.setStyleSheet("""
            QFrame#MediaCard {
                background-color: #161618;
                border: 1px solid #2c2c2e;
                border-radius: 9px;
            }
            QFrame#MediaCard QLabel {
                background-color: transparent;
                border: none;
                padding: 0px;
            }
        """)
        self.media_card.hide()
        mc_layout = QHBoxLayout(self.media_card)
        mc_layout.setContentsMargins(10, 8, 10, 8)
        mc_layout.setSpacing(12)

        self.poster_preview = QLabel("🎬")
        self.poster_preview.setFixedSize(46, 68)
        self.poster_preview.setAlignment(Qt.AlignCenter)
        self.poster_preview.setStyleSheet("background-color: #1f1f22; border: 1px solid #3a3a3c; border-radius: 6px; font-size: 20px;")
        mc_layout.addWidget(self.poster_preview)

        mc_details = QVBoxLayout()
        mc_details.setSpacing(2)
        self.mc_title = QLabel("No Movie Selected")
        self.mc_title.setStyleSheet("font-size: 13px; font-weight: bold; color: #32d74b; border: none;")
        self.mc_specs = QLabel("Resolution: - | Codec: -")
        self.mc_specs.setStyleSheet("font-size: 11px; color: #a1a1a6; font-weight: 500; border: none;")
        self.mc_audio = QLabel("Audio: - | Duration: -")
        self.mc_audio.setStyleSheet("font-size: 11px; color: #0a84ff; font-weight: 600; border: none;")
        # Audio Track Selection for Multi-Audio Movies
        self.mc_track_row = QWidget()
        self.mc_track_row.setStyleSheet("background: transparent;")
        mc_track_layout = QHBoxLayout(self.mc_track_row)
        mc_track_layout.setContentsMargins(0, 3, 0, 0)
        mc_track_layout.setSpacing(6)

        self.mc_track_lbl = QLabel("🎯 Audio Track:")
        self.mc_track_lbl.setStyleSheet("font-size: 11px; color: #ff9f0a; font-weight: bold; border: none;")
        self.mc_track_combo = QComboBox()
        self.mc_track_combo.setCursor(Qt.PointingHandCursor)
        self.mc_track_combo.setStyleSheet("""
            QComboBox {
                background-color: #202024;
                color: #f5f5f7;
                border: 1px solid #3a3a3c;
                border-radius: 5px;
                padding: 2px 8px;
                font-size: 11px;
                font-weight: 600;
            }
            QComboBox:hover {
                border-color: #0a84ff;
            }
            QComboBox::drop-down {
                border: none;
            }
        """)
        self.mc_track_combo.currentIndexChanged.connect(self.on_audio_track_changed)
        mc_track_layout.addWidget(self.mc_track_lbl)
        mc_track_layout.addWidget(self.mc_track_combo, stretch=1)
        self.mc_track_row.hide()

        mc_details.addWidget(self.mc_title)
        mc_details.addWidget(self.mc_specs)
        mc_details.addWidget(self.mc_audio)
        mc_details.addWidget(self.mc_track_row)
        mc_layout.addLayout(mc_details, stretch=1)
        left_side.addWidget(self.media_card)

        # Primary Action / Drop Zone Button (compact, morphs from Drop Zone -> solid Action button)
        self.btn_run = QPushButton("📥 Drag && Drop Movie Here\nor Click to Browse")
        self.btn_run.setObjectName("DropZone")
        self.btn_run.setProperty("state", "idle")
        self.btn_run.setMinimumHeight(68)
        self.btn_run.setMaximumHeight(82)
        self.btn_run.setCursor(Qt.PointingHandCursor)
        self.btn_run.clicked.connect(self.handle_primary_action)
        left_side.addWidget(self.btn_run)

        # Action Buttons (Cancel / Verify / Reanalyze / Change Movie)
        act_row = QHBoxLayout()
        act_row.setSpacing(8)
        self.btn_cancel = QPushButton("🛑 Cancel")
        self.btn_cancel.setStyleSheet("background-color: #ff3b30; color: white; border-radius: 7px; padding: 7px 12px; font-weight: bold; font-size: 12px;")
        self.btn_cancel.setCursor(Qt.PointingHandCursor)
        self.btn_cancel.clicked.connect(self.handle_cancel)
        self.btn_cancel.hide()

        self.btn_verify = QPushButton("🎧 Verify Mutes")
        self.btn_verify.setStyleSheet("background-color: #5e5ce6; color: white; border-radius: 7px; padding: 7px 12px; font-weight: bold; font-size: 12px;")
        self.btn_verify.setCursor(Qt.PointingHandCursor)
        self.btn_verify.clicked.connect(self.open_verify_window)
        self.btn_verify.hide()

        self.btn_reanalyze = QPushButton("🔄 Reanalyze")
        self.btn_reanalyze.setStyleSheet("background-color: #323236; color: white; border-radius: 7px; padding: 7px 12px; font-weight: bold; font-size: 12px;")
        self.btn_reanalyze.setCursor(Qt.PointingHandCursor)
        self.btn_reanalyze.clicked.connect(self.reanalyze_movie)
        self.btn_reanalyze.hide()

        self.btn_change_movie = QPushButton("📂 Change Movie")
        self.btn_change_movie.setStyleSheet("background-color: #28282c; color: #d1d1d6; border: 1px solid #3a3a3e; border-radius: 7px; padding: 7px 12px; font-weight: 600; font-size: 12px;")
        self.btn_change_movie.setCursor(Qt.PointingHandCursor)
        self.btn_change_movie.clicked.connect(self.browse_file)
        self.btn_change_movie.hide()

        act_row.addWidget(self.btn_cancel)
        act_row.addWidget(self.btn_verify)
        act_row.addWidget(self.btn_reanalyze)
        act_row.addWidget(self.btn_change_movie)
        left_side.addLayout(act_row)

        # --- Series Mode UI Group ---
        self.series_group = QGroupBox("Series Configuration")
        self.series_group.setStyleSheet("QGroupBox { font-weight: bold; color: #0a84ff; border: 1px solid #3a3a3c; border-radius: 8px; padding-top: 15px; margin-top: 4px; }")
        self.series_group.hide()
        series_layout = QVBoxLayout(self.series_group)

        input_layout = QHBoxLayout()
        self.series_name_input = QLineEdit()
        self.series_name_input.setPlaceholderText("Series Name (e.g. The Last of Us)")
        self.series_name_input.setStyleSheet("background-color: #1a1a1a; color: #f5f5f7; border: 1px solid #3a3a3c; border-radius: 6px; padding: 7px;")

        self.season_spin = QSpinBox()
        self.season_spin.setPrefix("Season ")
        self.season_spin.setMinimum(1)
        self.season_spin.setStyleSheet("background-color: #1a1a1a; color: #f5f5f7; border: 1px solid #3a3a3c; border-radius: 6px; padding: 7px; width: 100px;")

        input_layout.addWidget(self.series_name_input, stretch=3)
        input_layout.addWidget(self.season_spin, stretch=1)
        series_layout.addLayout(input_layout)
        left_side.addWidget(self.series_group)

        # Log Console (expands smoothly to fill remaining bottom-left height!)
        self.log_box = QPlainTextEdit()
        self.log_box.setObjectName("LogBox")
        self.log_box.setReadOnly(True)
        self.log_box.setMaximumBlockCount(5000)
        self.log_box.setMinimumHeight(140)
        self.log_box.setPlaceholderText("Processing log will appear here...")
        self.log_box.setStyleSheet(
            "QPlainTextEdit { background-color: #111113; color: #32d74b; "
            "border: 1px solid #2a2a2e; border-radius: 8px; "
            "padding: 8px; font-family: 'Consolas', monospace; font-size: 11px; }"
        )
        left_side.addWidget(self.log_box, stretch=1)

        two_col_layout.addLayout(left_side, stretch=5)

        # ==========================================
        # RIGHT PANEL: Presets, Compact Version Tracks, Dark Scrollable Word Cloud
        # ==========================================
        right_panel = QVBoxLayout()
        right_panel.setSpacing(8)

        # Presets Header Bar (always available for fast preset selection!)
        self.preset_layout = QHBoxLayout()
        self.preset_layout.setSpacing(6)

        self.preset_label = QLabel("Preset:")
        self.preset_label.setStyleSheet("color: #a1a1a6; font-size: 12px; font-weight: bold;")

        self.preset_combo = QComboBox()
        self.preset_combo.setCursor(Qt.PointingHandCursor)
        self.preset_combo.setStyleSheet(
            "QComboBox { background-color: #202024; color: #f5f5f7; border: 1px solid #38383c; "
            "border-radius: 6px; padding: 5px 10px; font-size: 12px; }"
        )
        self.preset_combo.currentIndexChanged.connect(self.preset_combo_changed)

        self.btn_save_preset = QPushButton("💾 Save")
        self.btn_save_preset.setObjectName("PresetBtn")
        self.btn_save_preset.setStyleSheet("background-color: #0a84ff; color: white; border-radius: 6px; padding: 5px 10px; font-weight: bold; font-size: 11px;")
        self.btn_save_preset.setCursor(Qt.PointingHandCursor)
        self.btn_save_preset.clicked.connect(self.save_current_selection_as_preset)

        self.preset_layout.addWidget(self.preset_label)
        self.preset_layout.addWidget(self.preset_combo, stretch=1)
        self.preset_layout.addWidget(self.btn_save_preset)
        right_panel.addLayout(self.preset_layout)

        # --- Compact Version Audio Tracks (horizontal checkboxes -> half the height!) ---
        self.version_tracks_group = QGroupBox("Multi-Track Output (optional)")
        self.version_tracks_group.setStyleSheet(
            "QGroupBox { font-weight: bold; color: #0a84ff; font-size: 11px; border: 1px solid #2c2c30; "
            "border-radius: 8px; padding: 6px 8px 6px 8px; margin-top: 8px; background-color: #18181b; } "
            "QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 4px; }"
        )
        vt_layout = QVBoxLayout(self.version_tracks_group)
        vt_layout.setContentsMargins(6, 8, 6, 4)
        vt_layout.setSpacing(4)

        self._vt_checks_row = QHBoxLayout()
        self._vt_checks_row.setSpacing(12)
        vt_layout.addLayout(self._vt_checks_row)

        self.version_track_checks = {}
        self._refresh_version_track_checkboxes()

        self.chk_backup_audio = QCheckBox("Backup original audio before muting")
        self.chk_backup_audio.setCursor(Qt.PointingHandCursor)
        self.chk_backup_audio.setStyleSheet("color: #c7c7cc; font-size: 11px;")
        self.chk_backup_audio.setChecked(self.audio_backup_enabled)
        vt_layout.addWidget(self.chk_backup_audio)
        right_panel.addWidget(self.version_tracks_group)

        # Words Badge Cloud in Dark Scroll Area (fixes white box + squashed badges!)
        self.stats_group = QGroupBox("Detected Words to Mute")
        self.stats_group.setStyleSheet(
            "QGroupBox { font-weight: bold; color: #32d74b; font-size: 12px; border: 1px solid #2c2c30; "
            "border-radius: 9px; padding: 8px; margin-top: 8px; background-color: #18181b; } "
            "QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 4px; }"
        )
        stats_group_layout = QVBoxLayout(self.stats_group)
        stats_group_layout.setContentsMargins(4, 8, 4, 4)
        stats_group_layout.setSpacing(6)

        # Search + Show 0-hit toggle row
        search_bar_row = QHBoxLayout()
        search_bar_row.setSpacing(6)
        self.word_search_input = QLineEdit()
        self.word_search_input.setPlaceholderText("🔍 Filter words...")
        self.word_search_input.setStyleSheet(
            "background-color: #121214; color: #f5f5f7; border: 1px solid #2c2c30; "
            "border-radius: 6px; padding: 5px 8px; font-size: 12px;"
        )
        self.word_search_input.textChanged.connect(self.update_stats_ui)
        search_bar_row.addWidget(self.word_search_input, stretch=1)

        self.chk_show_zero_words = QCheckBox("Show 0-hit")
        self.chk_show_zero_words.setCursor(Qt.PointingHandCursor)
        self.chk_show_zero_words.setStyleSheet("color: #8e8e93; font-size: 11px;")
        self.chk_show_zero_words.setToolTip("Show words from your filter list that had 0 occurrences in this movie.")
        self.chk_show_zero_words.toggled.connect(self.update_stats_ui)
        search_bar_row.addWidget(self.chk_show_zero_words)
        stats_group_layout.addLayout(search_bar_row)

        # Dark Scroll Area for Badges (explicit dark background on scroll + viewport + container!)
        self.badges_scroll = QScrollArea()
        self.badges_scroll.setObjectName("BadgesScroll")
        self.badges_scroll.setWidgetResizable(True)
        self.badges_scroll.setFrameShape(QFrame.NoFrame)
        self.badges_scroll.setStyleSheet("""
            QScrollArea#BadgesScroll {
                border: 1px solid #242428;
                border-radius: 7px;
                background-color: #121214;
            }
            QScrollArea#BadgesScroll > QWidget > QWidget {
                background-color: #121214;
            }
            QScrollBar:vertical {
                background: #141416;
                width: 8px;
                border-radius: 4px;
            }
            QScrollBar::handle:vertical {
                background: #3a3a3e;
                border-radius: 4px;
                min-height: 24px;
            }
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
                height: 0px;
            }
        """)
        self.badges_scroll.viewport().setStyleSheet("background-color: #121214;")

        self.stats_container = QWidget()
        self.stats_container.setObjectName("StatsContainer")
        self.stats_container.setStyleSheet("QWidget#StatsContainer { background-color: #121214; }")
        self.stats_layout = QGridLayout(self.stats_container)
        self.stats_layout.setContentsMargins(8, 8, 8, 8)
        self.stats_layout.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        self.stats_layout.setSpacing(6)
        self.badges_scroll.setWidget(self.stats_container)
        stats_group_layout.addWidget(self.badges_scroll, stretch=1)

        right_panel.addWidget(self.stats_group, stretch=1)

        # Queue Panel Container (Build Queue & Verification Queue)
        self.queue_container = QFrame()
        self.queue_container.setStyleSheet("background-color: #161618; border: 1px solid #2c2c2e; border-radius: 10px; padding: 6px;")
        self.queue_container.hide()
        queue_layout = QVBoxLayout(self.queue_container)
        queue_layout.setContentsMargins(6, 6, 6, 6)
        queue_layout.setSpacing(6)

        self.proc_queue_container = QWidget()
        proc_layout = QVBoxLayout(self.proc_queue_container)
        proc_layout.setContentsMargins(0, 0, 0, 0)

        queue_header = QHBoxLayout()
        qh_label = QLabel("BATCH QUEUE")
        qh_label.setStyleSheet("font-weight: bold; color: #0a84ff; font-size: 11px; letter-spacing: 1px;")
        queue_header.addWidget(qh_label)
        queue_header.addStretch()

        self.btn_clear_queue = QPushButton("Clear")
        self.btn_clear_queue.setStyleSheet("background-color: #2c2c2e; font-size: 10px; padding: 4px 8px; border-radius: 4px;")
        self.btn_clear_queue.setCursor(Qt.PointingHandCursor)
        self.btn_clear_queue.clicked.connect(self.clear_queue)
        queue_header.addWidget(self.btn_clear_queue)
        proc_layout.addLayout(queue_header)

        self.queue_list = QListWidget()
        self.queue_list.setStyleSheet("background-color: #121214; border: 1px solid #2c2c2e; border-radius: 6px; color: #f5f5f7; font-size: 11px;")
        self.queue_list.setMaximumHeight(100)
        proc_layout.addWidget(self.queue_list)
        queue_layout.addWidget(self.proc_queue_container)

        self.verify_queue_container = QWidget()
        verify_layout = QVBoxLayout(self.verify_queue_container)
        verify_layout.setContentsMargins(0, 4, 0, 0)

        v_qh_label = QLabel("VERIFICATION QUEUE")
        v_qh_label.setStyleSheet("font-weight: bold; color: #32d74b; font-size: 11px; letter-spacing: 1px;")
        verify_layout.addWidget(v_qh_label)

        self.verify_queue_list = QListWidget()
        self.verify_queue_list.setStyleSheet("background-color: #121214; border: 1px solid #2c2c2e; border-radius: 6px; color: #f5f5f7; font-size: 11px;")
        self.verify_queue_list.setMaximumHeight(90)
        self.verify_queue_list.itemDoubleClicked.connect(self.verify_queue_item_clicked)
        verify_layout.addWidget(self.verify_queue_list)
        queue_layout.addWidget(self.verify_queue_container)

        right_panel.addWidget(self.queue_container)

        two_col_layout.addLayout(right_panel, stretch=4)
        root_vbox.addLayout(two_col_layout)

        self.setWindowTitle('MovieMuter Pro')
        self.resize(1080, 690)
        self.setAcceptDrops(True)
        self.populate_preset_combo()
        self._sync_front_audio_controls()
        self.update_stats_ui()

    def update_media_card(self, file_path):
        if not file_path or not os.path.exists(file_path):
            self.media_card.hide()
            return

        base_name = os.path.basename(file_path)
        clean_title, year = smart_renamer.clean_movie_filename_for_search(base_name)
        title_display = f"{clean_title} ({year})" if year else clean_title

        self.mc_title.setText(f"🎬 {title_display}")
        self.mc_specs.setText("📺 Probing media info...")
        self.mc_audio.setText("🔊 Scanning audio tracks...")
        self.poster_preview.setText("🎬")
        self.media_card.show()

        # Cancel any prior probe worker cleanly (keep alive in _retiring_threads until C++ thread exits!)
        if self._probe_worker is not None:
            try:
                self._probe_worker.probe_ready.disconnect()
            except Exception:
                pass
            try:
                self._probe_worker.poster_ready.disconnect()
            except Exception:
                pass
            self._retire_thread(self._probe_worker)
            self._probe_worker = None

        self._probe_worker = MediaProbeWorker(file_path, clean_title, self)
        self._probe_worker.probe_ready.connect(self._on_media_probe_ready)
        self._probe_worker.poster_ready.connect(self._on_media_poster_ready)
        self._probe_worker.start()

    def _on_media_probe_ready(self, file_path, tech, tracks):
        # Ignore stale results if the user already loaded a different movie
        if file_path != self.current_movie_path and (not self.processing_queue or file_path != self.processing_queue[0]):
            return
        self.mc_specs.setText(f"📺 {tech['video_res']}  •  Codec: {tech['video_codec']}  •  Size: {tech['size_mb']} MB")
        self.mc_audio.setText(f"🔊 Audio: {tech['audio_codec']} ({tech['audio_channels']})  •  Duration: {tech['duration_str']}")

        self.audio_tracks = tracks
        self.mc_track_combo.blockSignals(True)
        self.mc_track_combo.clear()
        if self.audio_tracks:
            for trk in self.audio_tracks:
                self.mc_track_combo.addItem(trk["display_label"], trk["audio_index"])
            default_idx = 0
            for idx, trk in enumerate(self.audio_tracks):
                if trk["lang_code"] in ("eng", "en") or trk.get("is_default", False):
                    default_idx = idx
                    if trk["lang_code"] in ("eng", "en"):
                        break
            self.mc_track_combo.setCurrentIndex(default_idx)
            self.selected_audio_track_index = self.audio_tracks[default_idx]["audio_index"]
            self.mc_track_row.show()
        else:
            self.audio_tracks = []
            self.selected_audio_track_index = 0
            self.mc_track_row.hide()
        self.mc_track_combo.blockSignals(False)

    def _on_media_poster_ready(self, file_path, p_data):
        if file_path != self.current_movie_path and (not self.processing_queue or file_path != self.processing_queue[0]):
            return
        try:
            from PyQt5.QtGui import QPixmap
            pm = QPixmap()
            pm.loadFromData(p_data)
            if not pm.isNull():
                self.poster_preview.setPixmap(pm.scaled(50, 75, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        except Exception:
            pass

    def on_audio_track_changed(self, index):
        if index >= 0 and self.audio_tracks and index < len(self.audio_tracks):
            self.selected_audio_track_index = self.audio_tracks[index]["audio_index"]
            track_name = self.audio_tracks[index]["display_label"]
            print(f"Selected audio track for muting: {track_name}")
            # If movie was already analyzed, inform user that changing track clears cached transcript
            if self.is_analyzed:
                self.is_analyzed = False
                self.btn_run.setText("Analyze Selected Audio Track")
                self.status_label.setText(f"Track switched to {self.audio_tracks[index]['lang_name']}. Ready to re-analyze.")

    def _on_nav_muting(self):
        self._set_nav_active("muting", "movie" if not self.is_series_mode else "series")

    def _on_nav_subtitles(self):
        self._set_nav_active("subtitles")

    def _on_nav_renamer(self):
        self._set_nav_active("renamer")
        self.open_smart_renamer()

    def _on_sub_muting(self, sub):
        self._set_nav_active("muting", sub)
        self.toggle_series_mode(sub == "series")

    def _on_sub_subtitles(self, sub):
        self._set_nav_active("subtitles", sub)
        if sub == "censor":
            self.open_censor_tab()
        elif sub == "gen":
            self.open_subtitles_tab()
        elif sub == "align":
            self.open_align_subs_tab()

    def toggle_series_mode(self, is_series):
        self.is_series_mode = is_series
        # Update sub-tab highlight
        self.btn_sub_series.setProperty("active", "true" if is_series else "false")
        self.btn_sub_movie.setProperty("active", "false" if is_series else "true")
        for b in (self.btn_sub_movie, self.btn_sub_series):
            b.style().unpolish(b)
            b.style().polish(b)
        if is_series:
            self.series_group.show()
            self.btn_run.setText("📥 Drag && Drop Season Here\nor Click to Browse")
            self.populate_preset_combo()
        else:
            self.series_group.hide()
            self._refresh_run_button()
        # Version Audio Tracks + backup apply in both modes
        self.version_tracks_group.show()
        # Refresh right panel to show/hide verification queue based on current mode
        self.update_queue_ui()

    def open_smart_renamer(self):
        dialog = SmartRenamerUI(self)
        dialog.exec_()
        self._set_nav_active("muting", "series" if self.is_series_mode else "movie")

    def open_censor_tab(self):
        dialog = SubtitleCensorUI(self)
        dialog.exec_()
        self._set_nav_active("muting", "series" if self.is_series_mode else "movie")

    def open_subtitles_tab(self, initial_files=None):
        if not initial_files and self.final_output_path and os.path.exists(self.final_output_path):
            initial_files = [self.final_output_path]
        elif not initial_files and self.current_movie_path and os.path.exists(self.current_movie_path):
            initial_files = [self.current_movie_path]
        dialog = SubtitlesTabUI(initial_files=initial_files, parent=self)
        dialog.exec_()
        self._set_nav_active("muting", "series" if self.is_series_mode else "movie")

    def open_align_subs_tab(self):
        initial_movie = self.current_movie_path if (self.current_movie_path and os.path.exists(self.current_movie_path)) else ""
        dialog = subtitle_aligner.SubtitleAlignerDialog(initial_movie=initial_movie, parent=self)
        dialog.exec_()
        self._set_nav_active("muting", "series" if self.is_series_mode else "movie")

    # --- Front-page quick Audio Mode & HTDemucs controls ---
    def _sync_front_audio_controls(self):
        if not hasattr(self, "mute_mode_front_combo"):
            return
        self.mute_mode_front_combo.blockSignals(True)
        if getattr(self, "vocal_only_mute", True):
            target_key = "vocal_ai"
        elif getattr(self, "center_only_mute", False):
            target_key = "center_only"
        else:
            target_key = "full"
        idx = self.mute_mode_front_combo.findData(target_key)
        if idx >= 0:
            self.mute_mode_front_combo.setCurrentIndex(idx)
        self.mute_mode_front_combo.blockSignals(False)

        self.chk_htdemucs_front.blockSignals(True)
        self.chk_htdemucs_front.setChecked(bool(getattr(self, "vocal_separation", True)))
        self.chk_htdemucs_front.blockSignals(False)

    def _persist_quick_audio_settings(self):
        path = get_settings_path()
        try:
            cfg = {}
            if os.path.exists(path):
                with open(path, "r", encoding="utf-8") as f:
                    cfg = json.load(f)
            if not isinstance(cfg, dict):
                cfg = {}
            cfg["vocal_only_mute"] = bool(self.vocal_only_mute)
            cfg["center_only_mute"] = bool(self.center_only_mute)
            cfg["vocal_separation"] = bool(self.vocal_separation)
            tmp = path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(cfg, f, indent=4)
            os.replace(tmp, path)
        except Exception as e:
            print(f"DEBUG: Failed saving quick audio mode: {e}")

    def _on_front_audio_mode_changed(self, _index):
        key = self.mute_mode_front_combo.currentData() or "vocal_ai"
        self.vocal_only_mute = (key == "vocal_ai")
        self.center_only_mute = (key == "center_only")
        self._persist_quick_audio_settings()

    def _on_front_htdemucs_toggled(self, checked):
        self.vocal_separation = bool(checked)
        self._persist_quick_audio_settings()

    # --- Version Audio Tracks (multi-track single output) ---
    def _refresh_version_track_checkboxes(self):
        """(Re)build the per-preset version-track checkboxes horizontally inside the compact card."""
        row_layout = getattr(self, "_vt_checks_row", None)
        if row_layout is None:
            row_layout = self.version_tracks_group.layout()
        while row_layout.count():
            item = row_layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.hide()
                w.setParent(None)
                w.deleteLater()
        self.version_track_checks = {}
        for name in self.presets.keys():
            cb = QCheckBox(name)
            cb.setCursor(Qt.PointingHandCursor)
            cb.setStyleSheet("color: #f5f5f7; font-size: 11px; font-weight: 600;")
            self.version_track_checks[name] = cb
            row_layout.addWidget(cb)
        row_layout.addStretch()

    def _get_selected_version_tracks(self):
        """[{name, words}] for each checked version-track preset, or []."""
        tracks = []
        for name, cb in getattr(self, "version_track_checks", {}).items():
            if cb.isChecked() and name in self.presets and self.presets[name]:
                tracks.append({"name": name, "words": list(self.presets[name])})
        return tracks

    def update_stats_ui(self):
        while self.stats_layout.count():
            w_item = self.stats_layout.takeAt(0)
            if w_item and w_item.widget():
                w = w_item.widget()
                w.hide()
                w.setParent(None)
                w.deleteLater()

        display_words = sorted(self.word_counts.keys(), key=lambda x: (-self.word_counts[x], x))

        filter_query = ""
        if hasattr(self, 'word_search_input'):
            filter_query = self.word_search_input.text().strip().lower()
        if filter_query:
            display_words = [w for w in display_words if filter_query in w.lower()]

        show_zero = bool(
            (hasattr(self, "chk_show_zero_words") and self.chk_show_zero_words.isChecked())
            or self.is_batch_mode
            or bool(filter_query)
        )

        visible_words = [
            w for w in display_words
            if self.word_counts[w] > 0 or (show_zero and (self.is_analyzed or self.is_batch_mode or filter_query))
        ]

        if not visible_words:
            if self.is_analyzed:
                msg = "No profanity detected in this movie.\nCheck 'Show 0-hit' to inspect your filter list."
            else:
                msg = "Drop a movie and click Start Analysis\nto see detected words and hit counts here."
            placeholder = QLabel(msg)
            placeholder.setAlignment(Qt.AlignCenter)
            placeholder.setWordWrap(True)
            placeholder.setStyleSheet("color: #6e6e73; font-size: 12px; padding: 28px 12px; background: transparent;")
            self.stats_layout.addWidget(placeholder, 0, 0, 1, 2)
            return

        row = 0
        col = 0
        max_cols = 2

        for word in visible_words:
            count = self.word_counts[word]
            label_txt = f"{word.upper()}  ({count})" if count > 0 else f"{word.upper()}  0"
            btn = QPushButton(label_txt)
            btn.setObjectName("WordBadge")
            btn.setProperty("selected", "true" if word in self.selected_words else "false")
            btn.setMinimumHeight(32)
            btn.setMaximumHeight(34)
            btn.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            btn.setCursor(Qt.PointingHandCursor)
            btn.clicked.connect(lambda checked, w=word: self.toggle_word(w))
            self.stats_layout.addWidget(btn, row, col)

            col += 1
            if col >= max_cols:
                col = 0
                row += 1

    def toggle_word(self, word):
        if word in self.selected_words:
            self.selected_words.remove(word)
        else:
            self.selected_words.add(word)
        self.current_edition = "CustomClean"
        self.update_stats_ui()

    def apply_clean_preset(self):
        idx = self.preset_combo.findText("Clean")
        if idx >= 0:
            self.preset_combo.setCurrentIndex(idx)
        else:
            self.selected_words = set(self.clean_words)
            self.current_edition = "Clean"
            self.update_stats_ui()

    def populate_preset_combo(self):
        self.preset_combo.blockSignals(True)
        self.preset_combo.clear()
        self.preset_combo.addItem("Select Preset...")
        for name in self.presets.keys():
            self.preset_combo.addItem(name)
        self.preset_combo.blockSignals(False)

    def preset_combo_changed(self, index):
        if index <= 0:
            return
        preset_name = self.preset_combo.itemText(index)
        if preset_name in self.presets:
            self.selected_words = set(self.presets[preset_name])
            self.current_edition = preset_name
            self.update_stats_ui()

    def save_current_selection_as_preset(self):
        if not self.selected_words:
            QMessageBox.warning(self, "Empty Selection", "Please select at least one word badge to save as a preset.")
            return
            
        name, ok = QInputDialog.getText(self, "Save Preset", "Enter a name for this custom preset:")
        if ok and name.strip():
            name = name.strip()
            if name in ["Clean", "DreamClean"]:
                QMessageBox.warning(self, "Protected Preset", f"'{name}' is a built-in preset. You can edit its words in the Settings window instead.")
                return
                
            self.custom_presets[name] = list(self.selected_words)
            self.presets[name] = list(self.selected_words)
            
            self.save_presets_to_file()
            self.populate_preset_combo()
            self._refresh_version_track_checkboxes()
            
            idx = self.preset_combo.findText(name)
            if idx >= 0:
                self.preset_combo.setCurrentIndex(idx)
                
            QMessageBox.information(self, "Preset Saved", f"Preset '{name}' has been saved successfully!")

    def save_presets_to_file(self):
        path = get_settings_path()
        try:
            data = {}
            if os.path.exists(path):
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
            if not isinstance(data, dict):
                data = {}
            data["custom_presets"] = self.custom_presets
            with open(path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=4)
        except Exception as e:
            print(f"DEBUG: Error saving custom presets: {e}")

    def update_gpu_badge(self):
        ready = cuda_manager.is_cuda_installed()
        self.gpu_badge.setText("⚡ GPU READY" if ready else "⚠️ GPU MISSING")
        self.gpu_badge.setProperty("ready", "true" if ready else "false")
        self.gpu_badge.style().unpolish(self.gpu_badge)
        self.gpu_badge.style().polish(self.gpu_badge)

    def open_cuda_installer(self):
        if cuda_manager.is_cuda_installed():
            QMessageBox.information(self, "GPU Ready", "NVIDIA CUDA drivers are already installed! Transcription will use your GPU for maximum speed.")
            return

        reply = QMessageBox.question(self, "Install GPU Support?", 
            "CUDA drivers are missing. Without them, transcription will use the CPU and take 5-10x longer.\n\n"
            "Would you like to download and install NVIDIA CUDA support now? (~450MB download)",
            QMessageBox.Yes | QMessageBox.No)
        
        if reply == QMessageBox.Yes:
            self.start_cuda_download()

    def start_cuda_download(self):
        self.cuda_dialog = QProgressDialog("Connecting...", "Cancel", 0, 100, self)
        self.cuda_dialog.setWindowTitle("CUDA Installer")
        self.cuda_dialog.setWindowModality(Qt.WindowModal)
        self.cuda_dialog.setMinimumDuration(0) # Show immediately
        self.cuda_dialog.show()

        self.cuda_thread = cuda_manager.CudaDownloadThread(self)
        self.cuda_thread.progress.connect(self.cuda_dialog.setValue)
        self.cuda_thread.status.connect(self.cuda_dialog.setLabelText)
        self.cuda_thread.download_finished.connect(self.cuda_download_finished)
        
        # Allow user to cancel
        self.cuda_dialog.canceled.connect(self.cuda_thread.requestInterruption)
        
        self.cuda_thread.start()

    def cuda_download_finished(self, success):
        self.cuda_dialog.close()
        if success:
            QMessageBox.information(self, "Success", "NVIDIA CUDA Support installed! Please restart the app for the changes to take effect.")
            self.update_gpu_badge()
        else:
            if not self.cuda_thread.isInterruptionRequested():
                QMessageBox.critical(self, "Error", "Failed to download CUDA support. Check your internet connection or try again later.")

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event):
        if self._is_busy():
            QMessageBox.information(self, "Busy", "Please wait for the current task to finish or cancel it first.")
            return
        files = []
        for url in event.mimeData().urls():
            path = url.toLocalFile()
            if os.path.isdir(path):
                files.extend(self.scan_folder(path))
            elif self.is_video_file(path):
                files.append(path)

        if not files:
            return
        # Dropping a single movie in Movie Mode with an empty queue loads interactive mode (matches Browse)
        if len(files) == 1 and not self.is_series_mode and not self.processing_queue:
            self.load_movie_file(files[0])
        else:
            self.add_to_queue(files)

    def is_video_file(self, path):
        return path.lower().endswith(('.mp4', '.mkv', '.avi', '.mov', '.wmv', '.ts'))

    def scan_folder(self, folder_path):
        video_files = []
        for root, dirs, files in os.walk(folder_path):
            for file in files:
                if self.is_video_file(file):
                    video_files.append(os.path.join(root, file))
        return video_files

    def add_to_queue(self, files):
        for f in files:
            if f not in self.processing_queue:
                self.processing_queue.append(f)
        
        self.update_queue_ui()
        
        if self.processing_queue:
            self.update_media_card(self.processing_queue[0])
            self.is_batch_mode = True
            self.preset_label.show()
            self.preset_combo.show()
            self.btn_save_preset.show()
            self.populate_preset_combo()
            self.update_stats_ui()
            self.status_label.setText(f"Queue: {len(self.processing_queue)} movies ready — adjust settings, then press Start Muting Process")
            self._refresh_run_button()
            self.btn_clear_queue.show()

    def update_queue_ui(self):
        self.queue_list.clear()
        for f in self.processing_queue:
            item = QListWidgetItem(os.path.basename(f))
            item.setToolTip(f)
            self.queue_list.addItem(item)
        
        # Hide processing queue part if empty, but keep container visible if verification queue has items
        if not self.processing_queue:
            self.proc_queue_container.hide()
            self.is_batch_mode = False
            if not self.is_analyzed:
                self._refresh_run_button()
        else:
            self.proc_queue_container.show()
            
        self.update_verification_queue_ui()
        
        # Show main queue container if either has items (Verification queue only shown in Movie Mode)
        has_verification_items = (not self.is_series_mode and len(self.verification_queue) > 0)
        if not self.processing_queue and not has_verification_items:
            self.queue_container.hide()
        else:
            self.queue_container.show()

    def load_verification_queue(self):
        settings_dir = os.path.dirname(get_settings_path())
        queue_path = os.path.join(settings_dir, "verification_queue.json")
        self.verification_queue = []
        if os.path.exists(queue_path):
            try:
                with open(queue_path, "r", encoding="utf-8") as f:
                    self.verification_queue = json.load(f)
            except Exception as e:
                print(f"DEBUG: Error loading verification queue: {e}")

    def save_verification_queue(self):
        settings_dir = os.path.dirname(get_settings_path())
        queue_path = os.path.join(settings_dir, "verification_queue.json")
        try:
            with open(queue_path, "w", encoding="utf-8") as f:
                json.dump(self.verification_queue, f, indent=4)
        except Exception as e:
            print(f"DEBUG: Error saving verification queue: {e}")

    def update_verification_queue_ui(self):
        self.verify_queue_list.clear()
        if self.is_series_mode:
            self.verify_queue_container.hide()
            return
            
        self.verify_queue_container.show()
        for idx, item in enumerate(self.verification_queue):
            filename = os.path.basename(item["movie_path"])
            status = item.get("status", "Pending Verification")
            list_item = QListWidgetItem(f"{filename} ({status})")
            list_item.setToolTip(item["movie_path"])
            list_item.setData(Qt.UserRole, idx)
            self.verify_queue_list.addItem(list_item)

    def verify_queue_item_clicked(self, list_item):
        idx = list_item.data(Qt.UserRole)
        if idx is None or idx < 0 or idx >= len(self.verification_queue):
            return
        item_data = self.verification_queue[idx]
        self.open_verify_window_for_item(item_data, idx)

    def open_verify_window_for_item(self, item_data, queue_idx):
        mutes = item_data["applied_mutes"]
        movie_path = item_data["final_output_path"]
        orig_path = item_data.get("movie_path", "")

        dialog = VerifyMutesWindow(
            self,
            mutes=mutes,
            movie_path=movie_path,
            queue_idx=queue_idx,
            audio_track_index=item_data.get("audio_track_index", 0),
            original_movie_path=orig_path,
        )
        dialog.exec_()

    def approve_queue_item(self, queue_idx):
        if queue_idx < 0 or queue_idx >= len(self.verification_queue):
            return
        removed_item = self.verification_queue.pop(queue_idx)
        self.save_verification_queue()
        self.update_queue_ui()
        QMessageBox.information(self, "Verified", f"'{os.path.basename(removed_item['movie_path'])}' has been approved and removed from the queue.")

    def reapply_mutes_for_queue_item(self, queue_idx, custom_mutes):
        if self._is_busy():
            QMessageBox.warning(self, "Busy", "A task is already running. Please wait or cancel it first.")
            return
        if not custom_mutes:
            QMessageBox.warning(self, "No Mutes", "Please keep at least one mute active to re-apply.")
            return
        if queue_idx < 0 or queue_idx >= len(self.verification_queue):
            return

        item_data = self.verification_queue[queue_idx]
        self.rebuilding_queue_idx = queue_idx
        self.current_movie_path = item_data["movie_path"]
        self.movie_just_finished = False
        self.selected_words = set(item_data.get("selected_words", []))
        self.current_edition = item_data.get("edition", "Clean")

        item_data["status"] = "Re-building..."
        self.save_verification_queue()
        self.update_queue_ui()

        self.task_start_time = time.time()
        self._active_run_mode = "mute"
        self.btn_run.setEnabled(False)
        self.btn_run.setText("Re-applying Mutes...")
        self.applied_mutes = []
        self.final_output_path = ""
        self._reset_eta_state()
        self._update_pipeline_step(3)

        self._retire_thread(self.thread)
        self.redirector.reset_live_log(f"Mode: queue_rebuild | File: {item_data['movie_path']}")
        self.thread = ProcessingThread(
            item_data["movie_path"],
            mode="mute",
            custom_words=list(self.selected_words),
            edition=self.current_edition,
            whisper_model=self.whisper_model,
            custom_mutes=custom_mutes,
            audio_track_index=item_data.get("audio_track_index", 0),
            parent=self,
        )
        self.thread.job_finished.connect(self.queue_rebuild_finished)
        self.btn_cancel.setEnabled(True)
        self.btn_cancel.setText("🛑 Cancel")
        self.btn_cancel.show()
        self.thread.start()

    def queue_rebuild_finished(self, exit_code):
        self.btn_cancel.hide()
        self.btn_run.setEnabled(True)
        self._refresh_run_button()
        self.eta_timer.stop()
        self.remaining_seconds = 0
        
        queue_idx = getattr(self, "rebuilding_queue_idx", -1)
        if queue_idx >= 0 and queue_idx < len(self.verification_queue):
            item_data = self.verification_queue[queue_idx]
            if exit_code == 0:
                item_data["status"] = "Pending Verification"
                item_data["applied_mutes"] = list(self.applied_mutes)
                item_data["final_output_path"] = self.final_output_path
                self.progress_bar.setValue(100)
                self.size_label.setText("Rebuild Complete")
                self.status_label.setText("Success! Movie is rebuilt.")
                
                # Re-open the verify window immediately for timing check
                QTimer.singleShot(100, lambda: self.open_verify_window_for_item(item_data, queue_idx))
            else:
                item_data["status"] = "Rebuild Failed"
                self.status_label.setText("Rebuild Failed")
                self.size_label.setText("")
                
            self.save_verification_queue()
            self.update_queue_ui()
        
        self.rebuilding_queue_idx = -1
        self.save_current_log()

    def clear_queue(self):
        self.processing_queue = []
        self.is_batch_mode = False
        self.current_movie_path = ""
        self.is_analyzed = False
        self.movie_just_finished = False
        self.btn_verify.hide()
        self.btn_reanalyze.hide()
        self.update_queue_ui()
        self.update_stats_ui()
        self.status_label.setText("Queue Cleared")
        self._refresh_run_button()
        # Only hide the clear button if no proc queue items; verification queue
        # is managed separately so we keep the panel if it has items
        self.btn_clear_queue.hide()

    def handle_primary_action(self):
        if self.is_batch_mode:
            self.start_batch()
        elif self.movie_just_finished or not self.current_movie_path or not os.path.exists(self.current_movie_path):
            # Nothing loaded (or the last job just finished) — pick a movie.
            self.browse_file()
        elif self.is_analyzed:
            self.start_muting()
        else:
            # Movie is loaded: processing only starts on this explicit click.
            self.start_analysis(self.current_movie_path)

    def _refresh_run_button(self):
        """Updates the primary button label & visual state (DropZone vs solid Action button).
        While a job is running the button is disabled and the job owns its label."""
        if not self.btn_run.isEnabled():
            return
        if self.is_batch_mode:
            n = len(self.processing_queue)
            self.btn_run.setText(f"▶ Start Muting Batch ({n})" if n > 1 else "▶ Start Muting Process")
            state = "ready"
            show_change = True
        elif self.movie_just_finished:
            self.btn_run.setText("🎬 Clean Another Movie")
            state = "ready"
            show_change = False
        elif not self.current_movie_path or not os.path.exists(self.current_movie_path):
            self.btn_run.setText("📥 Drag && Drop Movie Here\nor Click to Browse")
            state = "idle"
            show_change = False
        elif self.is_analyzed:
            self.btn_run.setText("🔇 Finish Muting Movie")
            state = "mute"
            show_change = True
        else:
            self.btn_run.setText("▶ Start Analysis")
            state = "ready"
            show_change = True

        self.btn_run.setProperty("state", state)
        if state == "idle":
            self.btn_run.setMinimumHeight(68)
            self.btn_run.setMaximumHeight(82)
        else:
            self.btn_run.setMinimumHeight(42)
            self.btn_run.setMaximumHeight(46)
        self.btn_run.style().unpolish(self.btn_run)
        self.btn_run.style().polish(self.btn_run)
        if hasattr(self, "btn_change_movie"):
            self.btn_change_movie.setVisible(show_change)

    def _reset_eta_state(self):
        self.eta_timer.stop()
        self.remaining_seconds = 0
        self._eta_rate = None
        self._eta_last_prog = 0
        self._eta_last_time = None
        self._encode_start = None
        self._out_time_start = None
        self.original_size = 0.0
        self.current_size = 0.0
        self.size_label.setText("")

    def start_batch(self, force_auto_track=False):
        if self._is_busy():
            return
        version_tracks = self._get_selected_version_tracks()
        if not self.selected_words and not version_tracks:
            QMessageBox.warning(self, "No Words Selected", "Please select at least one word or a preset, or check a version track, for the batch!")
            return

        self._active_run_mode = "full"
        self.btn_run.setEnabled(False)
        self.btn_run.setText("Processing Batch...")
        self.btn_clear_queue.setEnabled(False)
        self.log_box.clear()
        self.btn_verify.hide()
        self.applied_mutes = []
        self.final_output_path = ""
        self._batch_used_versions = bool(version_tracks)
        self._reset_eta_state()
        self._update_pipeline_step(1)

        series_info = None
        if self.is_series_mode:
            series_info = {
                "name": self.series_name_input.text().strip() or "Unknown Series",
                "season": self.season_spin.value(),
            }

        # Multi-file batches & Watch Folder jobs auto-select each movie's preferred language track (-1)
        # so mixed dual-audio folders never mute the wrong language!
        batch_track_idx = -1 if (force_auto_track or len(self.processing_queue) > 1) else self.selected_audio_track_index
        custom_words_param = list(self.selected_words) if self.selected_words else None
        self._retire_thread(self.thread)
        self.redirector.reset_live_log(f"Mode: batch ({len(self.processing_queue)} files)")
        self.thread = BatchProcessingThread(
            self.processing_queue,
            custom_words=custom_words_param,
            edition=self.current_edition,
            whisper_model=self.whisper_model,
            series_info=series_info,
            version_tracks=version_tracks or None,
            audio_track_index=batch_track_idx,
            backup_audio=self.chk_backup_audio.isChecked(),
            parent=self,
        )
        self.thread.job_finished.connect(self.batch_finished)
        self.thread.file_started.connect(self.batch_file_start)
        self.thread.file_finished.connect(self.batch_file_done)
        self.thread.version_started.connect(self.batch_version_start)
        self.btn_cancel.setEnabled(True)
        self.btn_cancel.setText("🛑 Cancel")
        self.btn_cancel.show()
        self.thread.start()

    def batch_file_start(self, name, index):
        self.task_start_time = time.time()
        prefix = f"{self._current_version_name}: " if self._current_version_name else "Batch: "
        self.status_label.setText(f"{prefix}({index+1}/{len(self.processing_queue)}) {name}")

        # Reset per-file state so movie N never inherits movie N-1's mutes or output path!
        self.log_box.clear()
        self.applied_mutes = []
        self.final_output_path = ""
        self.progress_bar.setValue(0)
        self._reset_eta_state()
        self._update_pipeline_step(1)

        if index < len(self.processing_queue):
            self.current_movie_path = self.processing_queue[index]

        item = self.queue_list.item(index)
        if item:
            item.setSelected(True)
            self.queue_list.scrollToItem(item)

    def batch_file_done(self, name, index):
        # Update queue UI to show progress
        item = self.queue_list.item(index)
        if item:
            item.setText(f"✓ {name}")
            item.setForeground(Qt.green)
        
        # Add completed movie to Verification Queue (Movie Mode only; version-track
        # outputs hold several curated tracks, so the single-track check doesn't apply)
        if not self.is_series_mode and self.applied_mutes and self.final_output_path and not getattr(self, "_batch_used_versions", False):
            existing_idx = next(
                (i for i, q in enumerate(self.verification_queue)
                 if q["final_output_path"] == self.final_output_path), -1
            )
            queue_item = {
                "movie_path": self.current_movie_path,
                "final_output_path": self.final_output_path,
                "applied_mutes": list(self.applied_mutes),
                "selected_words": list(self.selected_words),
                "edition": self.current_edition,
                "audio_track_index": self.selected_audio_track_index,
                "status": "Pending Verification"
            }
            if existing_idx >= 0:
                self.verification_queue[existing_idx] = queue_item
            else:
                self.verification_queue.append(queue_item)
            self.save_verification_queue()
            self.update_verification_queue_ui()
        
        # Save the log for this specific movie in the batch
        self.save_current_log()

    def batch_version_start(self, version_name, version_index, total_versions):
        self._current_version_name = version_name
        self.status_label.setText(f"🎬 Version {version_index + 1}/{total_versions}: {version_name}")
        self.log_box.clear()

    def batch_finished(self, exit_code):
        self._current_version_name = ""
        self.btn_cancel.hide()
        self.btn_run.setEnabled(True)
        self.is_batch_mode = False # Reset so we don't accidentally restart the same batch
        self.movie_just_finished = True
        self.btn_run.setText("Batch Finished! Click Clear to Reset")
        
        self.btn_clear_queue.setEnabled(True)
        self.btn_clear_queue.show()
        
        self.eta_timer.stop()
        self.remaining_seconds = 0
        self._update_pipeline_step(5 if exit_code == 0 else 0)

        # Keep verification queue updated without wiping green checkmarks from queue_list
        self.update_verification_queue_ui()

        if exit_code == 0:
            self.status_label.setText("Batch Success!")
            self.send_discord_notification("MovieMuter Batch Complete", "All movies/episodes in the batch have been processed successfully!")
            QMessageBox.information(self, "Batch Complete", "All movies/episodes in the batch have been processed successfully!")
        else:
            self.status_label.setText("Batch Finished with Errors")
            self.send_discord_notification("MovieMuter Batch Error", "The batch processing finished, but some errors occurred.")
            QMessageBox.warning(self, "Batch Finished", "The batch processing finished, but some errors occurred.")
        self.save_current_log()
        if self._watch_pending_queue:
            QTimer.singleShot(250, self._drain_watch_pending_queue)

    def browse_file(self):
        if self._is_busy():
            return
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Select Movie", "", "Video Files (*.mp4 *.mkv *.avi *.mov *.wmv *.ts)"
        )
        if file_path:
            self.load_movie_file(file_path)

    def load_movie_file(self, file_path):
        """Loads a movie into the UI WITHOUT starting any processing, so the user
        can review settings (audio track, words, padding) and then press
        'Start Muting Process' explicitly.
        """
        self.current_movie_path = file_path
        self.update_media_card(file_path)
        self.log_box.clear()
        self.duration_label.setText("")
        self.progress_bar.setValue(0)
        self.word_counts = {word: 0 for word in self.all_possible_words}
        self.is_analyzed = False
        self.movie_just_finished = False
        self.applied_mutes = []
        self.final_output_path = ""
        self.btn_verify.hide()
        self.btn_reanalyze.hide()
        self._reset_eta_state()
        self._update_pipeline_step(0)
        self.update_stats_ui()

        self.btn_run.setEnabled(True)
        self._refresh_run_button()
        self.status_label.setText(f"Loaded: {os.path.basename(file_path)} — adjust settings, then press Start Muting Process")

    def start_analysis(self, file_path):
        if self._is_busy():
            return
        # Reset per-run state WITHOUT calling load_movie_file() so selected_audio_track_index is preserved!
        self.task_start_time = time.time()
        self._active_run_mode = "analyze"
        self.current_movie_path = file_path
        self.log_box.clear()
        self.progress_bar.setValue(0)
        self.word_counts = {word: 0 for word in self.all_possible_words}
        self.is_analyzed = False
        self.movie_just_finished = False
        self.applied_mutes = []
        self.final_output_path = ""
        self.btn_verify.hide()
        self.btn_reanalyze.hide()
        self._reset_eta_state()
        self._update_pipeline_step(1)
        self.update_stats_ui()

        self.btn_run.setEnabled(False)
        self.btn_run.setText("Analyzing Audio...")
        self.status_label.setText(f"Analyzing: {os.path.basename(file_path)}")

        self._retire_thread(self.thread)
        self.redirector.reset_live_log(f"Mode: analyze | File: {file_path}")
        self.thread = ProcessingThread(
            file_path,
            mode="analyze",
            whisper_model=self.whisper_model,
            audio_track_index=self.selected_audio_track_index,
            parent=self,
        )
        self.thread.job_finished.connect(self.analysis_finished)
        self.btn_cancel.setEnabled(True)
        self.btn_cancel.setText("🛑 Cancel")
        self.btn_cancel.show()
        self.thread.start()

    def start_muting(self):
        if self._is_busy():
            return
        version_tracks = self._get_selected_version_tracks()
        if not self.selected_words and not version_tracks:
            QMessageBox.warning(self, "No Words Selected", "Please select at least one word or a preset to mute, or check a version track!")
            return

        self.task_start_time = time.time()
        self._active_run_mode = "mute"
        self._single_used_versions = bool(version_tracks)
        self.btn_run.setEnabled(False)
        self.btn_run.setText("Applying Mutes...")
        self.applied_mutes = []
        self.final_output_path = ""
        self._reset_eta_state()
        self._update_pipeline_step(3)

        self._retire_thread(self.thread)
        self.redirector.reset_live_log(f"Mode: mute | File: {self.current_movie_path}")
        self.thread = ProcessingThread(
            self.current_movie_path,
            mode="mute",
            custom_words=list(self.selected_words) if self.selected_words else None,
            edition=self.current_edition,
            whisper_model=self.whisper_model,
            audio_track_index=self.selected_audio_track_index,
            version_tracks=version_tracks or None,
            backup_audio=self.chk_backup_audio.isChecked(),
            parent=self,
        )
        self.thread.job_finished.connect(self.process_finished)
        self.btn_cancel.setEnabled(True)
        self.btn_cancel.setText("🛑 Cancel")
        self.btn_cancel.show()
        self.thread.start()

    def handle_cancel(self):
        reply = QMessageBox.question(self, "Cancel Process", "Are you sure you want to stop? All progress will be lost.", QMessageBox.Yes | QMessageBox.No)
        if reply == QMessageBox.Yes:
            print("\n!!! USER CANCELLED THE TASK !!!", flush=True)
            self.btn_cancel.setEnabled(False)
            self.btn_cancel.setText("Stopping...")

            # 1. Cooperative cancel + terminate active subprocess (ffmpeg / Whisper)
            engine_shared.stop_active_process()

            # 2. Request interruption & wait cleanly (never use unsafe QThread.terminate!)
            if self.thread and self.thread.isRunning():
                self.thread.requestInterruption()
                self.thread.wait(8000)

            # 3. Save whatever log we have & clean legacy temp files if any
            self.save_current_log()
            self.run_emergency_cleanup()

            # 4. Reset UI cleanly (re-enable & hide cancel button!)
            self.btn_run.setEnabled(True)
            self.btn_clear_queue.setEnabled(True)
            self._refresh_run_button()
            self.status_label.setText("Task Cancelled — Ready to try again")
            self.duration_label.setText("")
            self.btn_cancel.setEnabled(True)
            self.btn_cancel.setText("🛑 Cancel")
            self.btn_cancel.hide()
            self._update_pipeline_step(0)

            self.prog_anim.stop()
            self.prog_anim.setStartValue(self.progress_bar.value())
            self.prog_anim.setEndValue(0)
            self.prog_anim.start()
            self._reset_eta_state()

    def closeEvent(self, event):
        # Stop any active job/probe/download cleanly before Qt destroys threads
        if self._is_busy():
            engine_shared.stop_active_process()
            self.thread.requestInterruption()
            self.thread.wait(5000)
        for th, ms in (
            (self._probe_worker, 4000),
            (self._demucs_probe_worker, 4000),
            (self._watch_worker, 2500),
            (self._demucs_install_thread, 3000),
            (self.cuda_thread, 3000),
        ):
            try:
                if th and th.isRunning():
                    th.requestInterruption()
                    th.wait(ms)
            except RuntimeError:
                pass
        for th in list(getattr(self, "_retiring_threads", [])):
            try:
                if th and th.isRunning():
                    th.requestInterruption()
                    th.wait(3000)
            except RuntimeError:
                pass
        # Restore original stdout/stderr so late prints never touch a deleted QObject
        if getattr(self, "_orig_stdout", None) is not None:
            sys.stdout = self._orig_stdout
        if getattr(self, "_orig_stderr", None) is not None:
            sys.stderr = self._orig_stderr
        super().closeEvent(event)

    def run_emergency_cleanup(self):
        print("Cleaning up temporary files...", flush=True)
        import glob
        search_dirs = {os.path.dirname(os.path.abspath(__file__)), get_app_root()}
        patterns = [
            "temp_audio*.wav",
            "temp_raw_track_*.wav",
            "temp_timestamps*.json",
            "temp_filter_script.txt",
        ]
        for d in search_dirs:
            for pat in patterns:
                for path in glob.glob(os.path.join(d, pat)):
                    try:
                        os.remove(path)
                    except Exception:
                        pass

    def handle_log_line(self, clean_line):
        """Intercepts internal prints from the engine to update the UI."""
        if clean_line.startswith("[STEP]"):
            try:
                step_num = int(clean_line.split("]", 1)[1].strip())
                self._update_pipeline_step(step_num)
            except Exception:
                pass
            return

        if clean_line.startswith("[PROGRESS]"):
            try:
                prog_val = max(0, min(100, int(clean_line.split("]", 1)[1].strip())))
                # Skip redundant animation restarts on duplicate values
                if self.prog_anim.endValue() != prog_val:
                    self.prog_anim.stop()
                    self.prog_anim.setStartValue(self.progress_bar.value())
                    self.prog_anim.setEndValue(prog_val)
                    self.prog_anim.start()

                now = time.time()
                if self._eta_last_time is None:
                    self._eta_last_time = now
                    self._eta_last_prog = prog_val

                # Don't fight with accurate FFmpeg encode ETA once encode is running
                encode_active = self._out_time_start is not None or self._encode_start is not None

                if (prog_val >= self._eta_last_prog + 25 and (now - self._eta_last_time) < 2.0) or prog_val < self._eta_last_prog:
                    # Genuine phase jump (e.g. cached transcript 4 -> 75): reset rate
                    self._eta_rate = None
                    self._eta_last_prog = prog_val
                    self._eta_last_time = now
                    if prog_val >= 75 and not encode_active:
                        self.remaining_seconds = 0
                        self.eta_timer.stop()
                        self.update_eta_display()
                elif not encode_active:
                    dt = now - self._eta_last_time
                    if dt > 0.5 and prog_val > self._eta_last_prog:
                        inst = dt / (prog_val - self._eta_last_prog)
                        self._eta_rate = inst if self._eta_rate is None else (0.3 * inst + 0.7 * self._eta_rate)
                        target_pct = 100
                        rem = int((target_pct - prog_val) * self._eta_rate)
                        if 0 < rem < 21600:
                            self.remaining_seconds = rem
                            self.eta_timer.start(1000)
                            self.update_eta_display()
                        elif prog_val < 75:
                            self.eta_timer.stop()
                            self.remaining_seconds = 0
                            self.size_label.setText("ETA: analyzing (AI)...")
                        self._eta_last_prog = prog_val
                        self._eta_last_time = now
            except Exception:
                pass
            return

        if clean_line.startswith("[ORIGINAL_SIZE]"):
            try:
                self.original_size = float(clean_line.split("]", 1)[1].strip())
            except Exception:
                pass
            return

        if clean_line.startswith("[OUT_TIME]"):
            # Exact time-based encode ETA from FFmpeg out_time_us vs total media duration
            try:
                out_sec = float(clean_line.split("]", 1)[1].strip())
                now = time.time()
                if self._out_time_start is None and out_sec > 0.5:
                    self._out_time_start = (now, out_sec)
                elif self._out_time_start and self._media_duration > 0:
                    t0, m0 = self._out_time_start
                    dt = now - t0
                    dm = out_sec - m0
                    if dm > 1.0 and dt > 0.5:
                        rem = int(dt * max(0.0, self._media_duration - out_sec) / dm)
                        if 0 < rem < 21600:
                            self.remaining_seconds = rem
                            self.eta_timer.start(1000)
                            self.update_eta_display()
            except Exception:
                pass
            return

        if clean_line.startswith("[CURRENT_SIZE]"):
            try:
                self.current_size = float(clean_line.split("]", 1)[1].strip())
                # Fallback byte-rate ETA only when [OUT_TIME] isn't driving ETA
                if self._out_time_start is None:
                    now = time.time()
                    if self._encode_start is None and self.current_size > 0.5:
                        self._encode_start = (now, self.current_size)
                    if self._encode_start and self.original_size > 0 and self.current_size > 0:
                        t0, s0 = self._encode_start
                        dt = now - t0
                        ds = self.current_size - s0
                        if ds > 0.5 and dt > 1.0:
                            rem = int(dt * max(0.0, self.original_size - self.current_size) / ds)
                            if 0 < rem < 21600:
                                self.remaining_seconds = rem
                                self.eta_timer.start(1000)
                            else:
                                self.remaining_seconds = 0
                                self.eta_timer.stop()
                self.update_eta_display()
            except Exception:
                pass
            return

        if clean_line.startswith("[DURATION]"):
            try:
                total_sec = float(clean_line.split("]", 1)[1].strip())
                self._media_duration = total_sec
                hrs, mins, secs = int(total_sec // 3600), int((total_sec % 3600) // 60), int(total_sec % 60)
                dur_str = f"{hrs}h {mins}m {secs}s" if hrs > 0 else f"{mins}m {secs}s"
                self.duration_label.setText(f"Movie Length: {dur_str}")
            except Exception:
                pass
            self._eta_rate = None
            self._eta_last_prog = 0
            self._eta_last_time = None
            self._encode_start = None
            self._out_time_start = None
            return

        if clean_line.startswith("[PROMPT_REDO]"):
            cnt = clean_line.split("]", 1)[1].strip()
            self.log_box.appendPlainText(
                f"INFO: Verification detected {cnt} residual hit(s) — automatically re-muting with wider safety padding..."
            )
            self.log_box.verticalScrollBar().setValue(self.log_box.verticalScrollBar().maximum())
            return

        if clean_line.startswith("[COUNTS]"):
            try:
                json_counts = clean_line.split("]", 1)[1].strip()
                counts = json.loads(json_counts)
                self.word_counts = counts
                self.apply_clean_preset()
            except Exception:
                pass
            return

        # Structured mute hit (captures exact, inflected, fuzzy, AND custom mutes!)
        if clean_line.startswith("[MUTE_JSON]"):
            try:
                data = json.loads(clean_line.split("]", 1)[1].strip())
                entry = {
                    "word": str(data["word"]).lower(),
                    "start": round(float(data["start"]), 3),
                    "end": round(float(data["end"]), 3),
                }
                if not any(
                    abs(e["start"] - entry["start"]) < 0.01 and abs(e["end"] - entry["end"]) < 0.01
                    for e in self.applied_mutes
                ):
                    self.applied_mutes.append(entry)
            except Exception:
                pass
            return

        # Legacy/fallback parsing for FOUND (with optional "(form of '...')"!) & FUZZY MATCH
        if clean_line.startswith("FOUND: '") or clean_line.startswith("FUZZY MATCH: '"):
            match = re.search(
                r"(?:FOUND: '([^']+)'(?:\s*\(form of '[^']+'\))?|FUZZY MATCH: '[^']+' ~ '([^']+)') at ([\d\.]+)s to ([\d\.]+)s",
                clean_line,
            )
            if match:
                found_word = (match.group(1) or match.group(2)).lower()
                entry = {
                    "word": found_word,
                    "start": round(float(match.group(3)), 3),
                    "end": round(float(match.group(4)), 3),
                }
                if not any(
                    abs(e["start"] - entry["start"]) < 0.01 and abs(e["end"] - entry["end"]) < 0.01
                    for e in self.applied_mutes
                ):
                    self.applied_mutes.append(entry)

        if clean_line.startswith("Success! Movie is ready at "):
            self.final_output_path = clean_line.split("Success! Movie is ready at ", 1)[1].strip()

        self.log_box.appendPlainText(clean_line)
        self.log_box.verticalScrollBar().setValue(self.log_box.verticalScrollBar().maximum())

    def tick_eta(self):
        if self.remaining_seconds > 0:
            self.remaining_seconds -= 1
            self.update_eta_display()
        else:
            self.eta_timer.stop()
            # Countdown expired while still in the AI phase: the analysis simply
            # takes as long as it takes — don't claim the movie is already done.
            if self.progress_bar.value() < 75 and not self.btn_run.isEnabled():
                self.size_label.setText("ETA: analyzing (AI)...")

    def update_eta_display(self):
        if self.remaining_seconds <= 0:
            if hasattr(self, 'current_size') and self.current_size > 0.0:
                self.size_label.setText(f"{self.current_size} MB / {self.original_size} MB")
            else:
                self.size_label.setText("")
            return
            
        mins, secs = divmod(self.remaining_seconds, 60)
        hrs, mins = divmod(mins, 60)
        eta_str = f"{hrs}h {mins}m {secs}s" if hrs > 0 else f"{mins}m {secs}s"
        
        if not hasattr(self, 'current_size') or self.current_size == 0.0:
            self.size_label.setText(f"ETA: {eta_str}")
        else:
            self.size_label.setText(f"ETA: {eta_str}  |  {self.current_size} MB / {self.original_size} MB")

    def save_current_log(self):
        if not self.current_movie_path:
            return
        try:
            logs_dir = engine_shared.get_logs_dir()
            movie_name = engine_shared.sanitize_filename(
                os.path.splitext(os.path.basename(self.current_movie_path))[0], max_len=100
            )
            fmt = (getattr(self, "log_format", "txt") or "txt").lower()
            if fmt == "json":
                log_file = os.path.join(logs_dir, f"{movie_name}_console.json")
                with open(log_file, "w", encoding="utf-8") as f:
                    json.dump(
                        {
                            "movie": self.current_movie_path,
                            "output": self.final_output_path,
                            "log": self.log_box.toPlainText().splitlines(),
                        },
                        f,
                        indent=2,
                    )
            else:
                log_file = os.path.join(logs_dir, f"{movie_name}_console.txt")
                with open(log_file, "w", encoding="utf-8") as f:
                    f.write(self.log_box.toPlainText())
        except Exception as e:
            print(f"DEBUG: Failed to save log: {e}")

    def send_discord_notification(self, title, message):
        if not hasattr(self, "discord_webhook_url") or not self.discord_webhook_url.strip():
            return

        url = self.discord_webhook_url.strip()

        def _send():
            import urllib.request
            data = {
                "content": None,
                "embeds": [{"title": title, "description": message, "color": 3266635}],
            }
            try:
                req = urllib.request.Request(
                    url,
                    data=json.dumps(data).encode("utf-8"),
                    headers={
                        "Content-Type": "application/json",
                        "User-Agent": f"MovieMuter/{update_checker.CURRENT_VERSION}",
                    },
                )
                with urllib.request.urlopen(req, timeout=5):
                    pass
            except Exception as e:
                print(f"Failed to send Discord notification: {e}")

        threading.Thread(target=_send, daemon=True).start()

    def analysis_finished(self, exit_code):
        self.btn_cancel.hide()
        self.btn_run.setEnabled(True)
        self.eta_timer.stop()
        self.remaining_seconds = 0
        if exit_code == 0:
            self.progress_bar.setValue(100)
            self._update_pipeline_step(3)
            self.is_analyzed = True
            self._refresh_run_button()
            self.status_label.setText("Select words to mute")
            self.populate_preset_combo()
            self.preset_combo.setCurrentIndex(self.preset_combo.findText("Clean"))
            self.preset_label.show()
            self.preset_combo.show()
            self.btn_save_preset.show()
            self.btn_reanalyze.show()
            self.update_stats_ui()
            self.save_current_log()
            self.send_discord_notification("MovieMuter Analysis Complete", "The movie has been analyzed. Please select the words you want to mute out.")
            QMessageBox.information(self, "Analysis Complete", "The movie has been analyzed. Please select the words you want to mute out.")
        else:
            self._update_pipeline_step(0)
            self.btn_run.setText("Retry Analysis")
            self.status_label.setText("Analysis Failed")
            self.save_current_log()

    def process_finished(self, exit_code):
        self.btn_cancel.hide()
        self.btn_run.setEnabled(True)
        self.movie_just_finished = True
        self._refresh_run_button()
        self.is_analyzed = False
        self.eta_timer.stop()
        self.remaining_seconds = 0
        if exit_code == 0:
            self.progress_bar.setValue(100)
            self._update_pipeline_step(5)
            self.size_label.setText("Rebuild Complete")
            self.status_label.setText("Success! Movie is ready.")
            total_mutes = len(self.applied_mutes) if self.applied_mutes else sum(self.word_counts.get(w, 0) for w in self.selected_words)
            self.log_box.appendPlainText(f"\nDone! Total audio mutes applied: {total_mutes}")

            if self.applied_mutes and self.final_output_path:
                self.btn_verify.show()
                self.btn_reanalyze.show()

            # Use job-start snapshot _single_used_versions rather than live UI checkbox state
            if not self.is_series_mode and self.applied_mutes and self.final_output_path and not self._single_used_versions:
                existing_idx = next(
                    (idx for idx, item in enumerate(self.verification_queue)
                     if item["final_output_path"] == self.final_output_path),
                    -1,
                )
                queue_item = {
                    "movie_path": self.current_movie_path,
                    "final_output_path": self.final_output_path,
                    "applied_mutes": list(self.applied_mutes),
                    "selected_words": list(self.selected_words),
                    "edition": self.current_edition,
                    "audio_track_index": self.selected_audio_track_index,
                    "status": "Pending Verification",
                }
                if existing_idx >= 0:
                    self.verification_queue[existing_idx] = queue_item
                else:
                    self.verification_queue.append(queue_item)
                self.save_verification_queue()
                self.update_queue_ui()

            self.send_discord_notification("MovieMuter Processing Complete", f"Success! The movie is done processing.\nTotal mutes applied: {total_mutes}")

            if getattr(self, "_reopen_verify_after", False):
                self._reopen_verify_after = False
                QTimer.singleShot(150, self.open_verify_window)
            else:
                msg_box = QMessageBox(self)
                msg_box.setWindowTitle("Movie Complete")
                msg_box.setText(f"Success! The movie is done processing.\nTotal mutes applied: {total_mutes}\n\nWould you like to generate Subtitles for this clean movie now?")
                btn_subs = msg_box.addButton("💬 Generate Subtitles", QMessageBox.ActionRole)
                btn_subs.setStyleSheet("background-color: #30d158; color: black; font-weight: bold;")
                msg_box.addButton("Done", QMessageBox.AcceptRole)
                msg_box.exec_()

                if msg_box.clickedButton() == btn_subs:
                    target_video = self.final_output_path if (self.final_output_path and os.path.exists(self.final_output_path)) else self.current_movie_path
                    self.open_subtitles_tab(initial_files=[target_video])
        else:
            self._update_pipeline_step(0)
            self.status_label.setText("Error Occurred")
            self.size_label.setText("")
        self.save_current_log()
        if self._watch_pending_queue:
            QTimer.singleShot(250, self._drain_watch_pending_queue)

    def open_verify_window(self):
        if self._is_busy():
            QMessageBox.information(self, "Busy", "Please wait for the current task to finish first.")
            return
        if not self.applied_mutes or not self.final_output_path:
            QMessageBox.warning(self, "No Mutes", "No mutes to verify or movie path not found.")
            return

        dialog = VerifyMutesWindow(
            self,
            mutes=self.applied_mutes,
            movie_path=self.final_output_path,
            audio_track_index=self.selected_audio_track_index,
            original_movie_path=self.current_movie_path,
        )
        dialog.exec_()

    def reanalyze_movie(self):
        if self._is_busy():
            return
        if not self.current_movie_path or not os.path.exists(self.current_movie_path):
            QMessageBox.warning(self, "No Movie", "Please load a movie first before re-analyzing.")
            return

        reply = QMessageBox.question(self, "Reanalyze Movie",
            "This will delete the saved AI transcript/timestamps for this movie's selected track and re-run "
            "the analysis from scratch.\n\nThis re-sends the audio to the AI for a fresh transcript. "
            "Continue?",
            QMessageBox.Yes | QMessageBox.No)
        if reply != QMessageBox.Yes:
            return

        movie_id = engine_shared.get_movie_id(self.current_movie_path)
        engine_shared.clear_timestamp(movie_id, audio_track_index=self.selected_audio_track_index)
        self.btn_reanalyze.hide()
        self.start_analysis(self.current_movie_path)

    def reapply_mutes(self, custom_mutes):
        if self._is_busy():
            return
        if not custom_mutes:
            QMessageBox.warning(self, "No Mutes", "Please keep at least one mute active to re-apply, or cancel.")
            return

        self.task_start_time = time.time()
        self._active_run_mode = "mute"
        self._single_used_versions = False
        self.btn_run.setEnabled(False)
        self.btn_run.setText("Re-applying Mutes...")
        self.applied_mutes = []
        self.final_output_path = ""
        self._reset_eta_state()
        self._update_pipeline_step(3)
        self._reopen_verify_after = True

        self._retire_thread(self.thread)
        self.redirector.reset_live_log(f"Mode: reapply_mutes | File: {self.current_movie_path}")
        self.thread = ProcessingThread(
            self.current_movie_path,
            mode="mute",
            custom_words=list(self.selected_words),
            edition=self.current_edition,
            whisper_model=self.whisper_model,
            custom_mutes=custom_mutes,
            audio_track_index=self.selected_audio_track_index,
            parent=self,
        )
        self.thread.job_finished.connect(self.process_finished)
        self.btn_cancel.setEnabled(True)
        self.btn_cancel.setText("🛑 Cancel")
        self.btn_cancel.show()
        self.thread.start()

    def open_settings(self):
        # Load settings.json ONCE for the entire Settings dialog (UTF-8 safe, zero duplicate disk I/O)
        try:
            with open(get_settings_path(), "r", encoding="utf-8") as _sf_once:
                _settings_cfg = json.load(_sf_once)
            if not isinstance(_settings_cfg, dict):
                _settings_cfg = {}
        except Exception:
            _settings_cfg = {}

        dialog = QDialog(self)
        dialog.setWindowTitle("Filter & Preset Settings")
        dialog.resize(960, 580)
        dialog.setMinimumSize(780, 480)
        self._active_settings_dialog = dialog
        dialog.setStyleSheet("""
            QDialog {
                background-color: #121214;
                color: #f5f5f7;
                font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
            }
            QLabel {
                background-color: transparent;
                color: #a1a1a6;
                font-size: 11px;
                font-weight: 700;
                text-transform: uppercase;
                letter-spacing: 0.5px;
                margin-bottom: 4px;
            }
            QTextEdit, QLineEdit {
                background-color: #1c1c1e;
                color: #f5f5f7;
                border: 1px solid #2c2c2e;
                border-radius: 8px;
                padding: 10px;
                font-family: 'Consolas', monospace;
                font-size: 13px;
            }
            QTextEdit:focus, QLineEdit:focus {
                border: 1px solid #0a84ff;
                background-color: #242426;
            }
            QComboBox {
                background-color: #1c1c1e;
                color: #f5f5f7;
                border: 1px solid #2c2c2e;
                border-radius: 8px;
                padding: 10px;
                font-size: 13px;
            }
            QComboBox:on {
                border: 1px solid #0a84ff;
            }
            QComboBox QAbstractItemView {
                background-color: #1c1c1e;
                color: #f5f5f7;
                border: 1px solid #2c2c2e;
                selection-background-color: #0a84ff;
            }
            QCheckBox {
                background-color: transparent;
                color: #f5f5f7;
                font-size: 13px;
                spacing: 8px;
            }
            QCheckBox::indicator {
                width: 18px;
                height: 18px;
                border: 1px solid #3a3a3c;
                border-radius: 4px;
                background-color: #1c1c1e;
            }
            QCheckBox::indicator:checked {
                background-color: #0a84ff;
                border-color: #30d1ff;
            }
            QGroupBox {
                background-color: transparent;
            }
            QPushButton {
                background-color: #2c2c2e;
                color: #f5f5f7;
                border-radius: 8px;
                padding: 10px 18px;
                font-weight: bold;
                font-size: 13px;
                border: none;
            }
            QPushButton:hover {
                background-color: #3a3a3c;
            }
        """)
        
        main_layout = QVBoxLayout(dialog)
        main_layout.setContentsMargins(20, 20, 20, 20)
        main_layout.setSpacing(15)
        
        # Header/Title
        title_label = QLabel("SETTINGS & PRESETS")
        title_label.setStyleSheet("font-size: 15px; font-weight: 800; color: #ffffff; letter-spacing: 1.5px; margin-bottom: 5px;")
        main_layout.addWidget(title_label)
        
        # Body Layout (Sidebar + Stacked Content)
        body_layout = QHBoxLayout()
        body_layout.setSpacing(20)
        
        # Sidebar Navigation
        sidebar = QListWidget()
        sidebar.setFixedWidth(180)
        sidebar.setStyleSheet("""
            QListWidget {
                background-color: #1a1a1c;
                border: 1px solid #2c2c2e;
                border-radius: 10px;
                padding: 5px;
            }
            QListWidget::item {
                color: #8e8e93;
                border-radius: 6px;
                padding: 10px 14px;
                font-weight: bold;
                font-size: 13px;
                margin-bottom: 4px;
            }
            QListWidget::item:hover {
                background-color: #2c2c2e;
                color: #f5f5f7;
            }
            QListWidget::item:selected {
                background-color: #0a84ff;
                color: white;
            }
        """)
        
        stacked_widget = QStackedWidget()
        stacked_widget.setStyleSheet("""
            QFrame#SettingsPanel {
                border: 1px solid #2c2c2e;
                border-radius: 10px;
                background-color: #1a1a1c;
            }
        """)
        
        # -------------------------------------------------------------
        # TAB 1: Filter & Presets (Side-by-side lists)
        # -------------------------------------------------------------
        tab_presets = QFrame()
        tab_presets.setObjectName("SettingsPanel")
        presets_layout = QHBoxLayout(tab_presets)
        presets_layout.setContentsMargins(18, 18, 18, 18)
        presets_layout.setSpacing(15)
        
        # Column 1: Global Filter
        col1_layout = QVBoxLayout()
        col1_layout.addWidget(QLabel("Global Filter Words (Default):"))
        self.text_filter = QTextEdit()
        self.text_filter.setPlainText("\n".join(self.filter_words))
        self.text_filter.setPlaceholderText("Enter words to filter (one per line)...")
        col1_layout.addWidget(self.text_filter)
        presets_layout.addLayout(col1_layout)
        
        # Column 2: Preset Profiles Editor
        col2_layout = QVBoxLayout()
        col2_layout.addWidget(QLabel("Preset Profiles Editor:"))
        
        preset_sel_layout = QHBoxLayout()
        
        self.settings_preset_combo = QComboBox()
        self.settings_preset_combo.setStyleSheet("""
            QComboBox {
                padding: 6px 12px;
                font-size: 13px;
                min-width: 140px;
            }
        """)
        
        self.temp_presets = {}
        for name, words in self.presets.items():
            self.temp_presets[name] = list(words)
            self.settings_preset_combo.addItem(name)
            
        self.settings_preset_combo.currentTextChanged.connect(self.on_settings_preset_changed)
        
        self.settings_btn_new_preset = QPushButton("➕ New")
        self.settings_btn_new_preset.setStyleSheet("background-color: #0a84ff; color: white; padding: 6px 12px; font-weight: bold; border-radius: 6px; font-size: 12px;")
        self.settings_btn_new_preset.setCursor(Qt.PointingHandCursor)
        self.settings_btn_new_preset.clicked.connect(self.on_new_preset)
        
        self.settings_btn_del_preset = QPushButton("🗑️ Delete")
        self.settings_btn_del_preset.setStyleSheet("background-color: #ff3b30; color: white; padding: 6px 12px; font-weight: bold; border-radius: 6px; font-size: 12px;")
        self.settings_btn_del_preset.setCursor(Qt.PointingHandCursor)
        self.settings_btn_del_preset.clicked.connect(self.on_delete_preset)
        
        preset_sel_layout.addWidget(self.settings_preset_combo, stretch=2)
        preset_sel_layout.addWidget(self.settings_btn_new_preset)
        preset_sel_layout.addWidget(self.settings_btn_del_preset)
        col2_layout.addLayout(preset_sel_layout)
        
        self.settings_preset_label = QLabel("Clean Words (one per line):")
        col2_layout.addWidget(self.settings_preset_label)
        
        self.settings_text_preset_words = QTextEdit()
        self.settings_text_preset_words.setPlaceholderText("Enter words for this preset (one per line)...")
        self.last_active_preset = "Clean"
        self.settings_text_preset_words.setPlainText("\n".join(self.temp_presets.get("Clean", [])))
        col2_layout.addWidget(self.settings_text_preset_words)
        # Ensure built-in "Clean" Delete button starts properly disabled
        self.on_settings_preset_changed("Clean")
        
        presets_layout.addLayout(col2_layout)
        
        stacked_widget.addWidget(tab_presets)
        
        # -------------------------------------------------------------
        # TAB 2: Processing & AI
        # -------------------------------------------------------------
        tab_processing = QFrame()
        tab_processing.setObjectName("SettingsPanel")
        tab_processing_outer_layout = QVBoxLayout(tab_processing)
        tab_processing_outer_layout.setContentsMargins(0, 0, 0, 0)
        tab_processing_outer_layout.setSpacing(0)

        # Scroll area so content never gets squashed
        processing_scroll = QScrollArea()
        processing_scroll.setWidgetResizable(True)
        processing_scroll.setFrameShape(QFrame.NoFrame)
        processing_scroll.setStyleSheet("""
            QScrollArea { background: transparent; border: none; }
            QScrollArea > QWidget > QWidget { background: transparent; }
            QScrollBar:vertical {
                background: #1c1c1e; width: 8px; margin: 0;
                border-radius: 4px;
            }
            QScrollBar::handle:vertical {
                background: #3a3a3c; border-radius: 4px; min-height: 20px;
            }
            QScrollBar::handle:vertical:hover { background: #555558; }
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0px; }
        """)

        # Inner content widget (all the real controls go here)
        processing_inner = QWidget()
        processing_inner.setObjectName("SettingsPanel")
        processing_layout = QVBoxLayout(processing_inner)
        processing_layout.setContentsMargins(18, 18, 18, 18)
        processing_layout.setSpacing(15)

        processing_scroll.setWidget(processing_inner)
        tab_processing_outer_layout.addWidget(processing_scroll)

        # Whisper model group
        model_layout = QVBoxLayout()
        model_title = QLabel("Whisper AI Model (Speed vs Accuracy)")
        model_title.setStyleSheet("margin-bottom: 2px;")
        model_layout.addWidget(model_title)
        
        self.model_combo = QComboBox()
        model_choices = [
            ("tiny.en (Fastest)", "tiny.en"),
            ("base.en (Default)", "base.en"),
            ("small.en (Balanced)", "small.en"),
            ("medium.en (High Accuracy)", "medium.en"),
            ("large-v3 (Maximum Accuracy - Slowest)", "large-v3"),
            ("large-v3-turbo (Best Balance - Recommended)", "large-v3-turbo"),
        ]
        for label, mid in model_choices:
            self.model_combo.addItem(label, mid)
        m_idx = self.model_combo.findData(self.whisper_model)
        self.model_combo.setCurrentIndex(m_idx if m_idx >= 0 else 1)
        model_layout.addWidget(self.model_combo)

        # Model Cache Directory
        cache_dir_layout = QHBoxLayout()
        lbl_cache = QLabel("Model Cache Folder:")
        lbl_cache.setStyleSheet("color: #f5f5f7; font-size: 12px; text-transform: none; font-weight: normal; margin-bottom: 0px;")
        lbl_cache.setToolTip("Folder where Whisper AI models are stored. Leave blank to use the default HuggingFace cache.")
        self.model_cache_edit = QLineEdit()
        self.model_cache_edit.setPlaceholderText("(Default HuggingFace cache) — or browse to your models folder")
        self.model_cache_edit.setText(getattr(self, 'model_cache_dir', ''))
        self.model_cache_edit.setToolTip("Set this if you've moved or pre-downloaded the Whisper models to a custom location.")
        browse_cache_btn = QPushButton("Browse")
        browse_cache_btn.setFixedWidth(80)
        browse_cache_btn.setCursor(Qt.PointingHandCursor)
        browse_cache_btn.setStyleSheet("background-color: #2c2c2e; color: #f5f5f7; border-radius: 6px; padding: 6px 10px; font-weight: bold;")
        def _browse_model_cache():
            chosen = QFileDialog.getExistingDirectory(dialog, "Select Model Cache Folder", self.model_cache_edit.text() or os.path.expanduser("~"))
            if chosen:
                self.model_cache_edit.setText(chosen)
        browse_cache_btn.clicked.connect(_browse_model_cache)
        cache_dir_layout.addWidget(self.model_cache_edit, stretch=1)
        cache_dir_layout.addWidget(browse_cache_btn)
        model_layout.addWidget(lbl_cache)
        model_layout.addLayout(cache_dir_layout)

        processing_layout.addLayout(model_layout)
        
        # Options Group
        options_layout = QVBoxLayout()
        options_layout.addWidget(QLabel("Processing Options"))
        options_layout.setSpacing(10)
        
        self.verify_checkbox = QCheckBox("Enable Post-Clean Verification")
        self.nvenc_checkbox = QCheckBox("Force Video Re-encoding (NVIDIA NVENC GPU Acceleration)")
        self.auto_censor_subs_cb = QCheckBox("1-Click Synced Subtitle Censoring (auto-censor embedded & sidecar .srt)")
        self.auto_censor_subs_cb.setToolTip(
            "Automatically censors matching embedded and sidecar subtitles using your active word list and muxes them into the cleaned movie."
        )
        self.hybrid_sub_check_cb = QCheckBox("Hybrid Subtitle + Whisper Cross-Check (Zero-Miss Mode)")
        self.hybrid_sub_check_cb.setToolTip(
            "Cross-checks embedded/sidecar English subtitles against Whisper so whispered or mumbled swear words are never missed."
        )
        self.export_edl_cb = QCheckBox("Export .edl Mute Timeline & Clean Report (.md)")
        self.export_edl_cb.setToolTip(
            "Writes a Kodi/MPV/Plex .edl mute file and a clean Markdown summary next to each processed movie."
        )

        # Audio Muting Channel Strategy
        mute_strat_row = QHBoxLayout()
        lbl_mute_strat = QLabel("Audio Muting Mode:")
        lbl_mute_strat.setStyleSheet("color: #f5f5f7; font-size: 12px; font-weight: bold;")
        self.mute_strategy_combo = QComboBox()
        self.mute_strategy_combo.addItem("🎙️ HTDemucs AI Vocal-Only Mute (Recommended — Keeps Music & FX, Zero Voice Bleed)", "vocal_ai")
        self.mute_strategy_combo.addItem("🔇 Full-Track Silence (Fastest — Mutes All Channels During Word)", "full")
        self.mute_strategy_combo.addItem("🎯 Center-Only Mute (5.1/7.1 Legacy — Fast, May Leak L/R Voice Reverb)", "center_only")
        self.mute_strategy_combo.setToolTip(
            "HTDemucs AI Vocal-Only Mute strips 100% of voices and L/R reverb during profanity across all channels "
            "(2.0, 5.1, 7.1) while keeping background music and sound effects playing."
        )
        mute_strat_row.addWidget(lbl_mute_strat)
        mute_strat_row.addWidget(self.mute_strategy_combo, stretch=1)

        # Mute Effect Style (exposes Silence, Ducking, Muffle, Bleep 1kHz, Soft Chime, Reverse, Custom WAV!)
        effect_row = QHBoxLayout()
        lbl_effect = QLabel("Mute Effect Style:")
        lbl_effect.setStyleSheet("color: #f5f5f7; font-size: 12px; font-weight: bold;")
        self.mute_effect_combo = QComboBox()
        self.mute_effect_combo.addItem("🔇 Pure Silence (Default)", ("silence", "1000hz"))
        self.mute_effect_combo.addItem("🔉 Voice Ducking (Lower Voice to 12%)", ("ducking", "1000hz"))
        self.mute_effect_combo.addItem("〰️ Muffle (400 Hz Low-Pass Filter)", ("muffle", "1000hz"))
        self.mute_effect_combo.addItem("📢 Classic 1 kHz Bleep", ("bleep", "1000hz"))
        self.mute_effect_combo.addItem("🔔 Soft Harmonic Chime", ("bleep", "soft_chime"))
        self.mute_effect_combo.addItem("⏪ Reverse-Speech Scramble", ("reverse", "1000hz"))
        self.mute_effect_combo.addItem("🎵 Custom .WAV Sound Effect", ("bleep", "custom_wav"))
        effect_row.addWidget(lbl_effect)
        effect_row.addWidget(self.mute_effect_combo, stretch=1)

        wav_row = QHBoxLayout()
        self.custom_bleep_wav_edit = QLineEdit()
        self.custom_bleep_wav_edit.setPlaceholderText("Optional custom .wav file (used when 'Custom .WAV Sound Effect' is selected)...")
        btn_wav_browse = QPushButton("Browse .WAV")
        btn_wav_browse.setStyleSheet("background-color: #3a3a3c; color: white; border-radius: 6px; padding: 6px 10px; font-size: 11px;")
        def _browse_bleep_wav():
            p, _ = QFileDialog.getOpenFileName(dialog, "Select Custom Bleep WAV", "", "WAV Audio (*.wav)")
            if p:
                self.custom_bleep_wav_edit.setText(p)
        btn_wav_browse.clicked.connect(_browse_bleep_wav)
        wav_row.addWidget(self.custom_bleep_wav_edit, stretch=1)
        wav_row.addWidget(btn_wav_browse)

        try:
            cfg = _settings_cfg
            self.verify_checkbox.setChecked(cfg.get("enable_verification", True))
            self.nvenc_checkbox.setChecked(cfg.get("use_nvenc", False))
            self.auto_censor_subs_cb.setChecked(cfg.get("auto_censor_subtitles", False))
            self.hybrid_sub_check_cb.setChecked(cfg.get("hybrid_subtitle_crosscheck", False))
            self.export_edl_cb.setChecked(cfg.get("export_edl_report", False))
            self.custom_bleep_wav_edit.setText(cfg.get("custom_bleep_wav", ""))
            mm = (cfg.get("mute_mode") or ("bleep" if cfg.get("use_bleep", False) else "silence")).strip().lower()
            bs = (cfg.get("bleep_style") or "1000hz").strip().lower()
            eff_idx = self.mute_effect_combo.findData((mm, bs))
            if eff_idx < 0:
                eff_idx = self.mute_effect_combo.findData((mm, "1000hz"))
            self.mute_effect_combo.setCurrentIndex(eff_idx if eff_idx >= 0 else 0)
            if cfg.get("vocal_only_mute", True):
                strat_key = "vocal_ai"
            elif cfg.get("center_only_mute", False):
                strat_key = "center_only"
            else:
                strat_key = "full"
            s_idx = self.mute_strategy_combo.findData(strat_key)
            if s_idx >= 0:
                self.mute_strategy_combo.setCurrentIndex(s_idx)
        except Exception:
            self.verify_checkbox.setChecked(True)
            self.nvenc_checkbox.setChecked(False)
            self.auto_censor_subs_cb.setChecked(False)
            self.hybrid_sub_check_cb.setChecked(False)
            self.export_edl_cb.setChecked(False)
            self.mute_effect_combo.setCurrentIndex(0)
            self.mute_strategy_combo.setCurrentIndex(0)

        options_layout.addWidget(self.verify_checkbox)
        options_layout.addWidget(self.nvenc_checkbox)
        options_layout.addWidget(self.auto_censor_subs_cb)
        options_layout.addWidget(self.hybrid_sub_check_cb)
        options_layout.addWidget(self.export_edl_cb)
        options_layout.addLayout(mute_strat_row)
        options_layout.addLayout(effect_row)
        options_layout.addLayout(wav_row)
        
        processing_layout.addLayout(options_layout)

        # Backups & Output Tracks Group
        backups_group = QGroupBox("Backups & Output Tracks")
        backups_group.setStyleSheet("QGroupBox { font-weight: bold; color: #a1a1a6; border: 1px solid #2c2c2e; border-radius: 8px; margin-top: 5px; padding: 15px; } QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 3px 0 3px; }")
        backups_layout = QVBoxLayout(backups_group)
        backups_layout.setSpacing(10)

        self.audio_backup_default_cb = QCheckBox("Backup original audio before muting (default for new runs)")
        self.audio_backup_default_cb.setStyleSheet("color: #f5f5f7; font-size: 12px;")
        self.audio_backup_default_cb.setToolTip("Stream-copies the selected audio track to the backup folder before muting. The per-run checkbox on the main window overrides this.")
        backups_layout.addWidget(self.audio_backup_default_cb)

        ab_dir_layout = QHBoxLayout()
        lbl_ab_dir = QLabel("Backup Folder:")
        lbl_ab_dir.setStyleSheet("color: #f5f5f7; font-size: 12px; font-weight: normal;")
        self.audio_backup_dir_edit = QLineEdit()
        self.audio_backup_dir_edit.setPlaceholderText("Default: %LOCALAPPDATA%\\MovieMuter\\AudioBackups")
        self.audio_backup_dir_edit.setStyleSheet("background-color: #1c1c1e; color: #f5f5f7; border: 1px solid #2c2c2e; border-radius: 6px; padding: 6px;")
        btn_ab_browse = QPushButton("Browse...")
        btn_ab_browse.setStyleSheet("background-color: #3a3a3c; color: white; border-radius: 6px; padding: 6px 12px; font-weight: bold; font-size: 12px;")
        btn_ab_browse.setCursor(Qt.PointingHandCursor)
        def _browse_backup_dir():
            d = QFileDialog.getExistingDirectory(self, "Select Audio Backup Folder")
            if d:
                self.audio_backup_dir_edit.setText(d)
        btn_ab_browse.clicked.connect(_browse_backup_dir)
        ab_dir_layout.addWidget(lbl_ab_dir)
        ab_dir_layout.addWidget(self.audio_backup_dir_edit, stretch=1)
        ab_dir_layout.addWidget(btn_ab_browse)
        backups_layout.addLayout(ab_dir_layout)

        self.keep_other_audio_cb = QCheckBox("Keep other audio tracks in the output (stream-copy)")
        self.keep_other_audio_cb.setStyleSheet("color: #f5f5f7; font-size: 12px;")
        self.keep_other_audio_cb.setToolTip("Non-selected audio tracks are copied bit-exact into the cleaned file. Turn off to output ONLY the muted track.")
        backups_layout.addWidget(self.keep_other_audio_cb)

        self.keep_original_selected_cb = QCheckBox("Version mode: also keep the original selected track")
        self.keep_original_selected_cb.setStyleSheet("color: #f5f5f7; font-size: 12px;")
        self.keep_original_selected_cb.setToolTip("When version audio tracks are checked, additionally copy the un-muted original selected track into the output.")
        backups_layout.addWidget(self.keep_original_selected_cb)

        self.keep_subs_cb = QCheckBox("Keep subtitle tracks in the output")
        self.keep_subs_cb.setStyleSheet("color: #f5f5f7; font-size: 12px;")
        backups_layout.addWidget(self.keep_subs_cb)

        self.audio_backup_default_cb.setChecked(_settings_cfg.get("audio_backup_enabled", False))
        self.audio_backup_dir_edit.setText(_settings_cfg.get("audio_backup_dir", ""))
        self.keep_other_audio_cb.setChecked(_settings_cfg.get("keep_other_audio_tracks", True))
        self.keep_original_selected_cb.setChecked(_settings_cfg.get("keep_original_selected_track", False))
        self.keep_subs_cb.setChecked(_settings_cfg.get("keep_subtitles", True))

        processing_layout.addWidget(backups_group)

        # AI Transcription Enhancement Group
        ai_group = QGroupBox("AI Transcription Enhancement")
        ai_group.setStyleSheet("QGroupBox { font-weight: bold; color: #a1a1a6; border: 1px solid #2c2c2e; border-radius: 8px; margin-top: 5px; padding: 15px; } QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 3px 0 3px; }")
        ai_grid = QGridLayout(ai_group)
        ai_grid.setSpacing(10)

        lbl_lang = QLabel("Movie Language:")
        lbl_lang.setStyleSheet("color: #f5f5f7; font-size: 12px; font-weight: normal;")
        lbl_lang.setToolTip("Select the primary dialogue language of the movie.")
        self.lang_combo = QComboBox()
        self.lang_combo.addItems(["English (en)", "Spanish (es)", "French (fr)", "German (de)", "Italian (it)", "Portuguese (pt)", "Auto-Detect (auto)"])
        lang_map = {"en": 0, "es": 1, "fr": 2, "de": 3, "it": 4, "pt": 5, "auto": 6}
        self.lang_combo.setCurrentIndex(lang_map.get(getattr(self, 'language', 'en'), 0))
        ai_grid.addWidget(lbl_lang, 0, 0)
        ai_grid.addWidget(self.lang_combo, 0, 1)

        lbl_prompt = QLabel("Initial Prompt:")
        lbl_prompt.setStyleSheet("color: #f5f5f7; font-size: 12px; font-weight: normal;")
        lbl_prompt.setToolTip("Primes Whisper's context. Mention profanity so the model transcribes it accurately instead of self-censoring.")
        self.initial_prompt_edit = QLineEdit()
        self.initial_prompt_edit.setText(self.initial_prompt)
        self.initial_prompt_edit.setStyleSheet("background-color: #1c1c1e; color: #f5f5f7; border: 1px solid #2c2c2e; border-radius: 6px; padding: 6px;")
        self.initial_prompt_edit.setToolTip("Primes Whisper's context so it doesn't self-censor profanity.")
        ai_grid.addWidget(lbl_prompt, 1, 0)
        ai_grid.addWidget(self.initial_prompt_edit, 1, 1)

        self.fuzzy_checkbox = QCheckBox("Enable Fuzzy Phonetic Matching")
        self.fuzzy_checkbox.setChecked(self.fuzzy_matching)
        self.fuzzy_checkbox.setToolTip("Catches swear words Whisper mishears due to accents (e.g. 'sheit' -> 'shit').")
        ai_grid.addWidget(self.fuzzy_checkbox, 2, 0, 1, 2)

        lbl_threshold = QLabel("Fuzzy Threshold (0.0-1.0):")
        lbl_threshold.setStyleSheet("color: #f5f5f7; font-size: 12px; font-weight: normal;")
        lbl_threshold.setToolTip("How similar a word must be to trigger a fuzzy match. Higher = stricter, fewer false positives.")
        self.fuzzy_threshold_spin = QDoubleSpinBox()
        self.fuzzy_threshold_spin.setRange(0.5, 1.0)
        self.fuzzy_threshold_spin.setSingleStep(0.01)
        self.fuzzy_threshold_spin.setDecimals(2)
        self.fuzzy_threshold_spin.setValue(self.fuzzy_threshold)
        self.fuzzy_threshold_spin.setStyleSheet("background-color: #1c1c1e; color: #f5f5f7; border: 1px solid #2c2c2e; border-radius: 6px; padding: 6px;")
        self.fuzzy_threshold_spin.setToolTip("0.82 is a good default. Lower catches more variants, higher avoids false positives.")
        ai_grid.addWidget(lbl_threshold, 3, 0)
        ai_grid.addWidget(self.fuzzy_threshold_spin, 3, 1)

        lbl_capture = QLabel("Speech Capture (VAD):")
        lbl_capture.setStyleSheet("color: #f5f5f7; font-size: 12px; font-weight: normal;")
        lbl_capture.setToolTip("Controls how aggressively Whisper listens for quiet dialogue.")
        self.speech_capture_combo = QComboBox()
        self.speech_capture_combo.addItems([
            "Balanced (VAD On - Default)",
            "Sensitive (Low VAD - Soft Speech)",
            "Maximum Capture (No VAD - Loud Music / Action)",
        ])
        capture_map = {"balanced": 0, "sensitive": 1, "max_capture": 2}
        self.speech_capture_combo.setCurrentIndex(capture_map.get(getattr(self, "speech_capture_mode", "balanced"), 0))
        self.speech_capture_combo.setToolTip(
            "Use 'Maximum Capture (No VAD)' when loud background music or action drowns out quiet dialogue."
        )
        ai_grid.addWidget(lbl_capture, 4, 0)
        ai_grid.addWidget(self.speech_capture_combo, 4, 1)

        self.dialogue_boost_checkbox = QCheckBox("Boost Quiet Dialogue (ffmpeg EQ + Dynamic Normalization)")
        self.dialogue_boost_checkbox.setChecked(getattr(self, "dialogue_boost", False))
        self.dialogue_boost_checkbox.setToolTip(
            "Applies speech-band filtering (80Hz-8kHz) and dynamic loudness normalization to the temp audio "
            "sent to Whisper so quiet actors are easier to hear over loud music. Does not alter output movie audio."
        )
        ai_grid.addWidget(self.dialogue_boost_checkbox, 5, 0, 1, 2)

        demucs_st = self._demucs_status if self._demucs_status is not None else vocal_separator.get_status()
        demucs_ok = bool(demucs_st.get("available"))
        demucs_gpu = (demucs_st.get("gpu_name") or "").replace("NVIDIA GeForce ", "").strip()
        if demucs_ok:
            badge = f"GPU: {demucs_gpu}" if (demucs_st.get("has_cuda") and demucs_gpu) else ("CUDA" if demucs_st.get("has_cuda") else "CPU")
            vs_label = f"HTDemucs AI Vocal Extraction Before Whisper ({badge} — Ready)"
        else:
            vs_label = "HTDemucs AI Vocal Extraction (Unavailable: requires PyTorch + demucs)"
        self.vocal_sep_checkbox = QCheckBox(vs_label)
        self.vocal_sep_checkbox.setChecked(bool(getattr(self, "vocal_separation", True)) and demucs_ok)
        self.vocal_sep_checkbox.setEnabled(demucs_ok)
        self.vocal_sep_checkbox.setToolTip(
            "Runs HTDemucs on the full stereo mix to isolate crystal-clear dialogue before Whisper transcribes, "
            "catching panned voices and words buried in loud music or explosions."
            if demucs_ok
            else "Install PyTorch + demucs in a local Python environment (e.g. Python 3.12) to enable HTDemucs."
        )
        ai_grid.addWidget(self.vocal_sep_checkbox, 6, 0, 1, 2)

        lbl_ht_cache = QLabel("HTDemucs Cache Folder:")
        lbl_ht_cache.setStyleSheet("color: #f5f5f7; font-size: 12px; font-weight: normal;")
        ht_cache_row = QHBoxLayout()
        self.htdemucs_cache_edit = QLineEdit()
        default_hf_hub = os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "hub")
        detected_ht_dir = demucs_st.get("cache_dir") or default_hf_hub
        self.htdemucs_cache_edit.setPlaceholderText(f"Auto-detected: {detected_ht_dir}")
        self.htdemucs_cache_edit.setText(getattr(self, "htdemucs_cache_dir", ""))
        self.htdemucs_cache_edit.setStyleSheet("background-color: #1c1c1e; color: #f5f5f7; border: 1px solid #2c2c2e; border-radius: 6px; padding: 6px;")
        btn_ht_browse = QPushButton("Browse...")
        btn_ht_browse.setStyleSheet("background-color: #3a3a3c; color: white; border-radius: 6px; padding: 6px 12px; font-weight: bold; font-size: 12px;")
        btn_ht_browse.setCursor(Qt.PointingHandCursor)
        def _browse_ht_cache():
            d = QFileDialog.getExistingDirectory(dialog, "Select HTDemucs HuggingFace Hub Cache Folder")
            if d:
                self.htdemucs_cache_edit.setText(d)
        btn_ht_browse.clicked.connect(_browse_ht_cache)
        ht_cache_row.addWidget(self.htdemucs_cache_edit, stretch=1)
        ht_cache_row.addWidget(btn_ht_browse)
        ai_grid.addWidget(lbl_ht_cache, 7, 0)
        ai_grid.addLayout(ht_cache_row, 7, 1)

        # Fast HTDemucs Speech-Activity Gate + 1-Click AI Engine Installer (for fresh PCs)
        ht_opts_row = QHBoxLayout()
        self.fast_htdemucs_cb = QCheckBox("Fast HTDemucs Mode (skip GPU on silent / non-speech sections)")
        _htcfg = _settings_cfg
        self.fast_htdemucs_cb.setChecked(bool(_htcfg.get("fast_htdemucs_gate", False)))
        ht_opts_row.addWidget(self.fast_htdemucs_cb, stretch=1)

        self.btn_install_htdemucs = QPushButton("⬇️ Install HTDemucs AI Engine")
        self.btn_install_htdemucs.setStyleSheet("background-color: #5e5ce6; color: white; border-radius: 6px; padding: 6px 10px; font-size: 11px; font-weight: bold;")
        self.btn_install_htdemucs.setCursor(Qt.PointingHandCursor)
        self.btn_install_htdemucs.clicked.connect(lambda: self._start_demucs_engine_install(dialog))
        if demucs_ok:
            self.btn_install_htdemucs.setText("🔄 Re-verify HTDemucs")
            self.btn_install_htdemucs.setStyleSheet("background-color: #2c2c30; color: #32d74b; border-radius: 6px; padding: 6px 10px; font-size: 11px; font-weight: bold;")
        ht_opts_row.addWidget(self.btn_install_htdemucs)
        ai_grid.addLayout(ht_opts_row, 8, 0, 1, 2)

        # Context-Aware Allowlist Phrases (skip innocent uses like 'god bless', 'thank god', 'cockpit')
        self.allowlist_cb = QCheckBox("Enable Context Allowlist Phrases (skip innocent phrases like 'god bless', 'thank god')")
        self.allowlist_cb.setChecked(bool(_htcfg.get("allowlist_enabled", True)))
        ai_grid.addWidget(self.allowlist_cb, 9, 0, 1, 2)

        lbl_allow = QLabel("Allowlist Phrases (comma-separated):")
        lbl_allow.setStyleSheet("color: #f5f5f7; font-size: 12px; font-weight: normal;")
        self.allowlist_edit = QLineEdit()
        allow_list = _htcfg.get("allowlist_phrases", engine_shared.DEFAULT_ALLOWLIST_PHRASES)
        self.allowlist_edit.setText(", ".join(allow_list) if isinstance(allow_list, list) else str(allow_list))
        self.allowlist_edit.setStyleSheet("background-color: #1c1c1e; color: #f5f5f7; border: 1px solid #2c2c2e; border-radius: 6px; padding: 6px;")
        ai_grid.addWidget(lbl_allow, 10, 0)
        ai_grid.addWidget(self.allowlist_edit, 10, 1)

        processing_layout.addWidget(ai_group)

        # Precision & Padding Group
        precision_group = QGroupBox("Mute Precision & Padding")
        precision_group.setStyleSheet("QGroupBox { font-weight: bold; color: #a1a1a6; border: 1px solid #2c2c2e; border-radius: 8px; margin-top: 5px; padding: 15px; } QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 3px 0 3px; }")
        precision_grid = QGridLayout(precision_group)
        precision_grid.setSpacing(10)
        
        lbl_start = QLabel("Start Padding (seconds):")
        lbl_start.setStyleSheet("color: #f5f5f7; font-size: 12px; text-transform: none; font-weight: normal;")
        self.start_padding_spin = QDoubleSpinBox()
        self.start_padding_spin.setRange(0.0, 2.0)
        self.start_padding_spin.setSingleStep(0.05)
        self.start_padding_spin.setDecimals(2)
        self.start_padding_spin.setValue(self.start_padding)
        self.start_padding_spin.setStyleSheet("background-color: #1c1c1e; color: #f5f5f7; border: 1px solid #2c2c2e; border-radius: 6px; padding: 6px;")
        self.start_padding_spin.setToolTip("Buffer time added before the detected start of the word.")
        
        lbl_end = QLabel("End Padding (seconds):")
        lbl_end.setStyleSheet("color: #f5f5f7; font-size: 12px; text-transform: none; font-weight: normal;")
        self.end_padding_spin = QDoubleSpinBox()
        self.end_padding_spin.setRange(0.0, 2.0)
        self.end_padding_spin.setSingleStep(0.05)
        self.end_padding_spin.setDecimals(2)
        self.end_padding_spin.setValue(self.end_padding)
        self.end_padding_spin.setStyleSheet("background-color: #1c1c1e; color: #f5f5f7; border: 1px solid #2c2c2e; border-radius: 6px; padding: 6px;")
        self.end_padding_spin.setToolTip("Buffer time added after the detected end of the word.")
        
        lbl_fade = QLabel("Fade Duration (seconds):")
        lbl_fade.setStyleSheet("color: #f5f5f7; font-size: 12px; text-transform: none; font-weight: normal;")
        self.fade_duration_spin = QDoubleSpinBox()
        self.fade_duration_spin.setRange(0.0, 1.0)
        self.fade_duration_spin.setSingleStep(0.05)
        self.fade_duration_spin.setDecimals(2)
        self.fade_duration_spin.setValue(self.fade_duration)
        self.fade_duration_spin.setStyleSheet("background-color: #1c1c1e; color: #f5f5f7; border: 1px solid #2c2c2e; border-radius: 6px; padding: 6px;")
        self.fade_duration_spin.setToolTip("Duration of volume fade-in and fade-out transitions. Set to 0 for instant muting.")
        
        precision_grid.addWidget(lbl_start, 0, 0)
        precision_grid.addWidget(self.start_padding_spin, 0, 1)
        precision_grid.addWidget(lbl_end, 1, 0)
        precision_grid.addWidget(self.end_padding_spin, 1, 1)
        precision_grid.addWidget(lbl_fade, 2, 0)
        precision_grid.addWidget(self.fade_duration_spin, 2, 1)
        
        processing_layout.addWidget(precision_group)
        processing_layout.addStretch()
        
        stacked_widget.addWidget(tab_processing)
        
        # -------------------------------------------------------------
        # TAB 3: Logs & History
        # -------------------------------------------------------------
        tab_logs = QFrame()
        tab_logs.setObjectName("SettingsPanel")
        logs_layout = QVBoxLayout(tab_logs)
        logs_layout.setContentsMargins(18, 18, 18, 18)
        logs_layout.setSpacing(12)

        log_opts_layout = QHBoxLayout()
        log_opts_layout.addWidget(QLabel("Log Save Format:"))
        self.log_format_combo = QComboBox()
        self.log_format_combo.addItems(["TXT (Human Readable)", "JSON (Structured Data)"])
        self.log_format_combo.setCurrentIndex(0 if getattr(self, 'log_format', 'txt') == 'txt' else 1)
        log_opts_layout.addWidget(self.log_format_combo)
        log_opts_layout.addStretch()

        btn_open_log_dir = QPushButton("📁 Open Logs Folder")
        btn_open_log_dir.setCursor(Qt.PointingHandCursor)
        def _open_logs_dir():
            ldir = os.path.join(engine_shared.get_appdata_dir(), "Logs")
            os.makedirs(ldir, exist_ok=True)
            os.startfile(ldir)
        btn_open_log_dir.clicked.connect(_open_logs_dir)
        log_opts_layout.addWidget(btn_open_log_dir)

        logs_layout.addLayout(log_opts_layout)

        # Log Search & List
        self.log_search_input = QLineEdit()
        self.log_search_input.setPlaceholderText("🔍 Search movie logs...")
        logs_layout.addWidget(self.log_search_input)

        log_content_splitter = QHBoxLayout()
        self.log_list_widget = QListWidget()
        self.log_list_widget.setFixedWidth(240)
        self.log_viewer_edit = QTextEdit()
        self.log_viewer_edit.setReadOnly(True)
        self.log_viewer_edit.setPlaceholderText("Select a log on the left to view contents...")

        def _populate_logs(search_query=""):
            self.log_list_widget.clear()
            ldir = os.path.join(engine_shared.get_appdata_dir(), "Logs")
            if os.path.exists(ldir):
                for f in sorted(os.listdir(ldir), reverse=True):
                    if (f.endswith(".txt") or f.endswith(".json")) and (not search_query or search_query.lower() in f.lower()):
                        self.log_list_widget.addItem(f)

        _populate_logs()
        self.log_search_input.textChanged.connect(lambda text: _populate_logs(text))

        def _on_log_selected(item):
            if not item: return
            ldir = os.path.join(engine_shared.get_appdata_dir(), "Logs")
            lpath = os.path.join(ldir, item.text())
            if os.path.exists(lpath):
                with open(lpath, "r", encoding="utf-8", errors="replace") as lf:
                    self.log_viewer_edit.setPlainText(lf.read())

        self.log_list_widget.currentItemChanged.connect(_on_log_selected)

        log_content_splitter.addWidget(self.log_list_widget)
        log_content_splitter.addWidget(self.log_viewer_edit, stretch=1)
        logs_layout.addLayout(log_content_splitter, stretch=1)

        stacked_widget.addWidget(tab_logs)

        # -------------------------------------------------------------
        # TAB 4: Integrations, View & Updates
        # -------------------------------------------------------------
        tab_integrations = QFrame()
        tab_integrations.setObjectName("SettingsPanel")
        integrations_outer_layout = QVBoxLayout(tab_integrations)
        integrations_outer_layout.setContentsMargins(0, 0, 0, 0)
        integrations_outer_layout.setSpacing(0)

        # Scroll area so the bottom sections (Watch Folder, Discord, Updates)
        # never get clipped or squashed when the dialog is shorter than the
        # content -- same pattern as the AI & Language tab above.
        integrations_scroll = QScrollArea()
        integrations_scroll.setWidgetResizable(True)
        integrations_scroll.setFrameShape(QFrame.NoFrame)
        integrations_scroll.setStyleSheet("""
            QScrollArea { background: transparent; border: none; }
            QScrollArea > QWidget > QWidget { background: transparent; }
            QScrollBar:vertical {
                background: #1c1c1e; width: 8px; margin: 0;
                border-radius: 4px;
            }
            QScrollBar::handle:vertical {
                background: #3a3a3c; border-radius: 4px; min-height: 20px;
            }
            QScrollBar::handle:vertical:hover { background: #555558; }
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0px; }
        """)

        integrations_inner = QWidget()
        integrations_inner.setObjectName("SettingsPanel")
        integrations_layout = QVBoxLayout(integrations_inner)
        integrations_layout.setContentsMargins(18, 18, 18, 18)
        integrations_layout.setSpacing(15)

        # Theme & Appearance Group
        theme_layout = QVBoxLayout()
        theme_layout.addWidget(QLabel("Color Theme / Appearance"))
        self.theme_combo = QComboBox()
        self.theme_combo.addItem("Dark Gray (Neutral Matte)", "dark_gray")
        self.theme_combo.addItem("Deep Slate Gray", "midnight")
        self.theme_combo.addItem("OLED Pure Black", "oled_black")
        
        curr_theme = getattr(self, 'theme_name', 'dark_gray')
        idx = self.theme_combo.findData(curr_theme)
        self.theme_combo.setCurrentIndex(idx if idx >= 0 else 0)
        theme_layout.addWidget(self.theme_combo)
        integrations_layout.addLayout(theme_layout)

        # View Mode Group
        view_layout = QVBoxLayout()
        view_layout.addWidget(QLabel("Interface View Mode"))
        self.view_mode_combo = QComboBox()
        self.view_mode_combo.addItems(["Modern Mode (Sleek Visual Cards)", "Power User Mode (Detailed Console Grid)"])
        self.view_mode_combo.setCurrentIndex(0 if getattr(self, 'view_mode', 'modern') == 'modern' else 1)
        view_layout.addWidget(self.view_mode_combo)
        integrations_layout.addLayout(view_layout)

        # Watch Folder Group
        watch_group = QGroupBox("Watch Folder Automation")
        watch_group.setStyleSheet("QGroupBox { font-weight: bold; color: #a1a1a6; border: 1px solid #2c2c2e; border-radius: 8px; margin-top: 5px; padding: 15px; }")
        watch_l = QVBoxLayout(watch_group)
        self.watch_enable_cb = QCheckBox("Enable Watch Folder Auto-Import")
        self.watch_enable_cb.setChecked(getattr(self, 'watch_folder_enabled', False))
        watch_l.addWidget(self.watch_enable_cb)

        watch_p_l = QHBoxLayout()
        self.watch_folder_edit = QLineEdit()
        self.watch_folder_edit.setPlaceholderText("Select folder to monitor for new movie files...")
        self.watch_folder_edit.setText(getattr(self, 'watch_folder', ''))
        btn_watch_browse = QPushButton("Browse")
        def _browse_watch():
            chosen = QFileDialog.getExistingDirectory(dialog, "Select Watch Folder", self.watch_folder_edit.text() or os.path.expanduser("~"))
            if chosen:
                self.watch_folder_edit.setText(chosen)
        btn_watch_browse.clicked.connect(_browse_watch)
        watch_p_l.addWidget(self.watch_folder_edit, stretch=1)
        watch_p_l.addWidget(btn_watch_browse)
        watch_l.addLayout(watch_p_l)
        integrations_layout.addWidget(watch_group)

        # Discord Webhook Group
        discord_layout = QVBoxLayout()
        discord_layout.addWidget(QLabel("Discord Webhook URL (Mobile Progress Alerts)"))
        
        discord_input_layout = QHBoxLayout()
        self.discord_input = QLineEdit()
        self.discord_input.setPlaceholderText("https://discord.com/api/webhooks/...")
        self.discord_input.setText(_settings_cfg.get("discord_webhook", ""))
        discord_input_layout.addWidget(self.discord_input, stretch=4)
        
        test_discord_btn = QPushButton("Test Alert")
        test_discord_btn.setStyleSheet("background-color: #5e5ce6; color: white;")
        test_discord_btn.setCursor(Qt.PointingHandCursor)
        test_discord_btn.clicked.connect(self.test_discord_notification)
        discord_input_layout.addWidget(test_discord_btn, stretch=1)
        discord_layout.addLayout(discord_input_layout)
        
        integrations_layout.addLayout(discord_layout)

        # Plex / Jellyfin Auto-Refresh Group
        media_srv_group = QGroupBox("Plex / Jellyfin Auto-Refresh (optional)")
        media_srv_group.setStyleSheet("QGroupBox { font-weight: bold; color: #a1a1a6; border: 1px solid #2c2c2e; border-radius: 8px; margin-top: 5px; padding: 15px; }")
        ms_grid = QGridLayout(media_srv_group)
        ms_grid.setSpacing(8)
        _mcfg = _settings_cfg

        ms_grid.addWidget(QLabel("Plex URL:"), 0, 0)
        self.plex_url_edit = QLineEdit(_mcfg.get("plex_url", ""))
        self.plex_url_edit.setPlaceholderText("http://127.0.0.1:32400")
        ms_grid.addWidget(self.plex_url_edit, 0, 1)

        ms_grid.addWidget(QLabel("Plex Token:"), 1, 0)
        self.plex_token_edit = QLineEdit(_mcfg.get("plex_token", ""))
        self.plex_token_edit.setEchoMode(QLineEdit.Password)
        self.plex_token_edit.setPlaceholderText("X-Plex-Token")
        ms_grid.addWidget(self.plex_token_edit, 1, 1)

        ms_grid.addWidget(QLabel("Jellyfin URL:"), 2, 0)
        self.jellyfin_url_edit = QLineEdit(_mcfg.get("jellyfin_url", ""))
        self.jellyfin_url_edit.setPlaceholderText("http://127.0.0.1:8096")
        ms_grid.addWidget(self.jellyfin_url_edit, 2, 1)

        ms_grid.addWidget(QLabel("Jellyfin API Key:"), 3, 0)
        self.jellyfin_key_edit = QLineEdit(_mcfg.get("jellyfin_api_key", ""))
        self.jellyfin_key_edit.setEchoMode(QLineEdit.Password)
        self.jellyfin_key_edit.setPlaceholderText("Jellyfin API Key")
        ms_grid.addWidget(self.jellyfin_key_edit, 3, 1)

        integrations_layout.addWidget(media_srv_group)
        
        # System Update Group
        update_layout = QVBoxLayout()
        update_layout.addWidget(QLabel("System Updates"))
        
        version_info_lbl = QLabel(f"Current Version: v{update_checker.CURRENT_VERSION}")
        version_info_lbl.setStyleSheet("color: #32d74b; font-size: 13px; font-weight: bold; margin-bottom: 6px; text-transform: none;")
        update_layout.addWidget(version_info_lbl)

        update_btn = QPushButton("🔄 Check for App Updates")
        update_btn.setStyleSheet("background-color: #0a84ff; color: white; padding: 12px;")
        update_btn.setCursor(Qt.PointingHandCursor)
        update_btn.clicked.connect(lambda: update_checker.check_for_update(self))
        update_layout.addWidget(update_btn)
        
        integrations_layout.addLayout(update_layout)
        integrations_layout.addStretch()

        integrations_scroll.setWidget(integrations_inner)
        integrations_outer_layout.addWidget(integrations_scroll)

        stacked_widget.addWidget(tab_integrations)
        
        # Assemble Sidebar Items
        item_presets = QListWidgetItem("📝 Word Lists")
        item_processing = QListWidgetItem("⚡ AI & Language")
        item_logs = QListWidgetItem("📋 Logs & History")
        item_integrations = QListWidgetItem("🔔 Options & Updates")
        
        sidebar.addItem(item_presets)
        sidebar.addItem(item_processing)
        sidebar.addItem(item_logs)
        sidebar.addItem(item_integrations)
        
        sidebar.currentRowChanged.connect(stacked_widget.setCurrentIndex)
        sidebar.setCurrentRow(0)
        
        body_layout.addWidget(sidebar)
        body_layout.addWidget(stacked_widget, stretch=1)
        
        main_layout.addLayout(body_layout)
        
        # -------------------------------------------------------------
        # Bottom Actions (Outside tabs)
        # -------------------------------------------------------------
        actions_layout = QHBoxLayout()
        
        ver_lbl = QLabel(f"MovieMuter v{update_checker.CURRENT_VERSION}")
        ver_lbl.setStyleSheet("color: #636366; font-size: 12px; font-weight: 600; text-transform: none;")
        actions_layout.addWidget(ver_lbl)
        
        actions_layout.addStretch()
        
        cancel_btn = QPushButton("Cancel")
        cancel_btn.setCursor(Qt.PointingHandCursor)
        cancel_btn.clicked.connect(dialog.reject)
        actions_layout.addWidget(cancel_btn)
        
        save_btn = QPushButton("Save Settings")
        save_btn.setObjectName("SaveBtn")
        save_btn.setStyleSheet("background-color: #30d158; color: #000000; padding: 10px 24px;")
        save_btn.setCursor(Qt.PointingHandCursor)
        save_btn.clicked.connect(lambda: self.save_settings(dialog))
        actions_layout.addWidget(save_btn)
        
        main_layout.addLayout(actions_layout)
        
        dialog.exec_()
        
    def test_discord_notification(self):
        parent_dlg = getattr(self, "_active_settings_dialog", self) or self
        url = self.discord_input.text().strip()
        if not url:
            QMessageBox.warning(parent_dlg, "Missing URL", "Please enter a Discord Webhook URL first.")
            return
        valid_prefixes = (
            "https://discord.com/api/webhooks/",
            "https://discordapp.com/api/webhooks/",
            "https://ptb.discord.com/api/webhooks/",
            "https://canary.discord.com/api/webhooks/",
        )
        if not url.startswith(valid_prefixes):
            QMessageBox.warning(parent_dlg, "Invalid URL", "URL must be a valid Discord webhook URL (https://discord.com/api/webhooks/...).")
            return

        import urllib.request
        import urllib.error

        data = {"content": None, "embeds": [{"title": "Test Notification", "description": "This is a test notification from MovieMuter!", "color": 3266635}]}
        try:
            req = urllib.request.Request(
                url,
                data=json.dumps(data).encode("utf-8"),
                headers={"Content-Type": "application/json", "User-Agent": f"MovieMuter/{update_checker.CURRENT_VERSION}"},
            )
            with urllib.request.urlopen(req, timeout=5):
                pass
            QMessageBox.information(parent_dlg, "Success", "Test notification sent successfully!")
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="replace")
            QMessageBox.critical(parent_dlg, "Error", f"HTTP {e.code}: {body}")
        except Exception as e:
            QMessageBox.critical(parent_dlg, "Error", f"Failed to send notification: {e}")

    def save_settings(self, dialog):
        # Save active preset text to temp_presets first
        active_preset = self.settings_preset_combo.currentText()
        if active_preset and active_preset in self.temp_presets:
            words = [l.strip().lower() for l in self.settings_text_preset_words.toPlainText().split("\n") if l.strip()]
            self.temp_presets[active_preset] = words

        self.filter_words = [l.strip().lower() for l in self.text_filter.toPlainText().split("\n") if l.strip()]
        self.clean_words = self.temp_presets.get("Clean", [])
        self.dreamclean_words = self.temp_presets.get("DreamClean", [])
        self.custom_presets = {k: v for k, v in self.temp_presets.items() if k not in ["Clean", "DreamClean"]}

        # Extract selected Whisper model from model_combo!
        selected_model = self.model_combo.currentData()
        if selected_model:
            self.whisper_model = selected_model

        # Get language selection
        lang_full = self.lang_combo.currentText()
        self.language = lang_full.split(" ")[-1].replace("(", "").replace(")", "")

        # Get log format
        self.log_format = "txt" if self.log_format_combo.currentIndex() == 0 else "json"

        # Get view mode
        self.view_mode = "modern" if self.view_mode_combo.currentIndex() == 0 else "power_user"

        # Get theme
        selected_theme = self.theme_combo.currentData() or "dark_gray"
        self.theme_name = selected_theme

        try:
            with open(get_settings_path(), "r", encoding="utf-8") as f:
                existing = json.load(f)
            if not isinstance(existing, dict):
                existing = {}
        except Exception:
            existing = {}

        eff_data = self.mute_effect_combo.currentData() or ("silence", "1000hz")
        sel_mute_mode, sel_bleep_style = eff_data
        allow_phrases = [p.strip().lower() for p in self.allowlist_edit.text().split(",") if p.strip()]

        data = existing
        data.update({
            "filter_words": self.filter_words,
            "clean_words": self.clean_words,
            "dreamclean_words": self.dreamclean_words,
            "custom_presets": self.custom_presets,
            "whisper_model": self.whisper_model,
            "theme": self.theme_name,
            "language": self.language,
            "log_format": self.log_format,
            "view_mode": self.view_mode,
            "watch_folder": self.watch_folder_edit.text().strip(),
            "watch_folder_enabled": self.watch_enable_cb.isChecked(),
            "wizard_completed": getattr(self, "wizard_completed", True),
            "enable_verification": self.verify_checkbox.isChecked(),
            "use_nvenc": self.nvenc_checkbox.isChecked(),
            "use_bleep": (sel_mute_mode == "bleep"),
            "mute_mode": sel_mute_mode,
            "bleep_style": sel_bleep_style,
            "custom_bleep_wav": self.custom_bleep_wav_edit.text().strip(),
            "vocal_only_mute": (self.mute_strategy_combo.currentData() == "vocal_ai"),
            "center_only_mute": (self.mute_strategy_combo.currentData() == "center_only"),
            "auto_censor_subtitles": self.auto_censor_subs_cb.isChecked(),
            "hybrid_subtitle_crosscheck": self.hybrid_sub_check_cb.isChecked(),
            "export_edl_report": self.export_edl_cb.isChecked(),
            "fast_htdemucs_gate": self.fast_htdemucs_cb.isChecked(),
            "allowlist_enabled": self.allowlist_cb.isChecked(),
            "allowlist_phrases": allow_phrases,
            "plex_url": self.plex_url_edit.text().strip(),
            "plex_token": self.plex_token_edit.text().strip(),
            "jellyfin_url": self.jellyfin_url_edit.text().strip(),
            "jellyfin_api_key": self.jellyfin_key_edit.text().strip(),
            "discord_webhook": self.discord_input.text().strip(),
            "start_padding": round(self.start_padding_spin.value(), 2),
            "end_padding": round(self.end_padding_spin.value(), 2),
            "fade_duration": round(self.fade_duration_spin.value(), 2),
            "initial_prompt": self.initial_prompt_edit.text().strip(),
            "fuzzy_matching": self.fuzzy_checkbox.isChecked(),
            "fuzzy_threshold": round(self.fuzzy_threshold_spin.value(), 2),
            "speech_capture_mode": ["balanced", "sensitive", "max_capture"][self.speech_capture_combo.currentIndex()],
            "dialogue_boost": self.dialogue_boost_checkbox.isChecked(),
            "vocal_separation": self.vocal_sep_checkbox.isChecked(),
            "htdemucs_cache_dir": self.htdemucs_cache_edit.text().strip(),
            "model_cache_dir": self.model_cache_edit.text().strip(),
            "audio_backup_enabled": self.audio_backup_default_cb.isChecked(),
            "audio_backup_dir": self.audio_backup_dir_edit.text().strip(),
            "keep_other_audio_tracks": self.keep_other_audio_cb.isChecked(),
            "keep_original_selected_track": self.keep_original_selected_cb.isChecked(),
            "keep_subtitles": self.keep_subs_cb.isChecked(),
        })

        try:
            spath = get_settings_path()
            tmp_spath = spath + ".tmp"
            with open(tmp_spath, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=4)
            os.replace(tmp_spath, spath)
        except Exception as e:
            QMessageBox.critical(dialog, "Save Failed", f"Could not save settings:\n{e}")
            return

        # Preserve analyzed word counts so saving Settings doesn't wipe them to 0!
        self.load_settings(preserve_counts=True)
        vocal_separator.clear_status_cache()
        self._sync_front_audio_controls()
        self._apply_view_mode()
        self.chk_backup_audio.setChecked(self.audio_backup_enabled)
        self.populate_preset_combo()
        self._refresh_version_track_checkboxes()
        self.setStyleSheet(self.get_theme_stylesheet())
        self.update_stats_ui()
        if QApplication.platformName() != "offscreen":
            self._start_demucs_status_probe()
            self._sync_watch_folder_worker()
        dialog.accept()

    def _start_demucs_engine_install(self, parent_dlg):
        """1-click installer or re-verifier for the isolated HTDemucs AI runtime."""
        if vocal_separator.is_available():
            vocal_separator.clear_status_cache()
            st = vocal_separator.get_status(force_refresh=True)
            gpu = st.get("gpu_name") or ("CUDA" if st.get("has_cuda") else "CPU")
            QMessageBox.information(
                parent_dlg,
                "HTDemucs Ready",
                f"HTDemucs AI Engine is ready!\n\nRuntime: {st.get('python_path')}\nDevice: {gpu}\n"
                f"Cache: {st.get('cache_dir') or 'Default HuggingFace Hub'}",
            )
            return

        if not hasattr(vocal_separator, "DemucsInstallThread"):
            QMessageBox.warning(parent_dlg, "Unavailable", "Installer thread is unavailable in this environment.")
            return

        reply = QMessageBox.question(
            parent_dlg,
            "Install HTDemucs AI Engine?",
            "This will create an isolated AI runtime in %LOCALAPPDATA%\\MovieMuter\\ai_runtime "
            "and install PyTorch (CUDA) + Demucs 4.1.0 (~2.5 GB download).\n\nContinue?",
            QMessageBox.Yes | QMessageBox.No,
        )
        if reply != QMessageBox.Yes:
            return

        prog_dlg = QProgressDialog("Preparing HTDemucs AI Engine installation...", "Cancel", 0, 100, parent_dlg)
        prog_dlg.setWindowTitle("Install HTDemucs AI Engine")
        prog_dlg.setWindowModality(Qt.WindowModal)
        prog_dlg.setMinimumDuration(0)
        prog_dlg.show()

        self._demucs_install_thread = vocal_separator.DemucsInstallThread(self)
        self._demucs_install_thread.status.connect(prog_dlg.setLabelText)
        self._demucs_install_thread.progress.connect(prog_dlg.setValue)
        prog_dlg.canceled.connect(self._demucs_install_thread.requestInterruption)

        def _done(ok, msg):
            prog_dlg.close()
            if ok:
                self._start_demucs_status_probe()
                QMessageBox.information(parent_dlg, "HTDemucs Installed", msg)
            else:
                QMessageBox.warning(parent_dlg, "HTDemucs Setup", msg)

        self._demucs_install_thread.install_finished.connect(_done)
        self._demucs_install_thread.start()

    def on_settings_preset_changed(self, new_preset_name):
        if not new_preset_name:
            return
            
        # 1. Save currently edited words to the last active preset in temp_presets
        if self.last_active_preset in self.temp_presets:
            words = [l.strip().lower() for l in self.settings_text_preset_words.toPlainText().split("\n") if l.strip()]
            self.temp_presets[self.last_active_preset] = words
            
        # 2. Update the label and load words of the newly selected preset
        self.settings_preset_label.setText(f"{new_preset_name} Words (one per line):")
        self.settings_text_preset_words.setPlainText("\n".join(self.temp_presets.get(new_preset_name, [])))
        
        # 3. Track the new preset as the last active preset
        self.last_active_preset = new_preset_name
        
        # 4. Disable Delete button for built-in presets (Clean, DreamClean)
        is_custom = new_preset_name not in ["Clean", "DreamClean"]
        self.settings_btn_del_preset.setEnabled(is_custom)
        if is_custom:
            self.settings_btn_del_preset.setStyleSheet("background-color: #ff3b30; color: white; padding: 6px 12px; font-weight: bold; border-radius: 6px; font-size: 12px;")
        else:
            self.settings_btn_del_preset.setStyleSheet("background-color: #2c2c2e; color: #636366; padding: 6px 12px; font-weight: bold; border-radius: 6px; font-size: 12px;")

    def on_new_preset(self):
        parent_dlg = getattr(self, "_active_settings_dialog", self) or self
        name, ok = QInputDialog.getText(parent_dlg, "New Preset", "Enter a name for the new preset profile:")
        if ok and name.strip():
            name = name.strip()
            if name in self.temp_presets:
                QMessageBox.warning(parent_dlg, "Duplicate Preset", f"A preset named '{name}' already exists.")
                return
            if name in ["Clean", "DreamClean"]:
                QMessageBox.warning(parent_dlg, "Reserved Name", f"'{name}' is a reserved preset name.")
                return

            if self.last_active_preset in self.temp_presets:
                words = [l.strip().lower() for l in self.settings_text_preset_words.toPlainText().split("\n") if l.strip()]
                self.temp_presets[self.last_active_preset] = words

            self.temp_presets[name] = []

            self.settings_preset_combo.blockSignals(True)
            self.settings_preset_combo.addItem(name)
            self.settings_preset_combo.setCurrentText(name)
            self.settings_preset_combo.blockSignals(False)
            self.on_settings_preset_changed(name)

    def on_delete_preset(self):
        parent_dlg = getattr(self, "_active_settings_dialog", self) or self
        name = self.settings_preset_combo.currentText()
        if name in ["Clean", "DreamClean"]:
            return

        reply = QMessageBox.question(parent_dlg, "Delete Preset", f"Are you sure you want to delete the preset '{name}'?", QMessageBox.Yes | QMessageBox.No)
        if reply == QMessageBox.Yes:
            if name in self.temp_presets:
                del self.temp_presets[name]

            idx = self.settings_preset_combo.findText(name)
            if idx >= 0:
                self.settings_preset_combo.blockSignals(True)
                self.settings_preset_combo.removeItem(idx)
                self.settings_preset_combo.setCurrentText("Clean")
                self.settings_preset_combo.blockSignals(False)
            self.on_settings_preset_changed("Clean")

if __name__ == "__main__":
    # Enable native C++/Qt fault tracing to crash.log so even sudden aborts record Python stacks
    _fault_log_fp = None
    try:
        _crash_log_path = os.path.join(engine_shared.get_logs_dir(), "crash.log")
        _fault_log_fp = open(_crash_log_path, "a", encoding="utf-8", errors="replace")
        faulthandler.enable(file=_fault_log_fp, all_threads=True)
    except Exception:
        _fault_log_fp = None

    # Windowed builds swallow Python exceptions silently — log to AppData crash.log & surface them
    def _excepthook(exc_type, exc_val, exc_tb):
        text = "".join(traceback.format_exception(exc_type, exc_val, exc_tb))
        try:
            if sys.__stderr__ is not None:
                sys.__stderr__.write(text + "\n")
                sys.__stderr__.flush()
        except Exception:
            pass
        try:
            crash_path = os.path.join(engine_shared.get_logs_dir(), "crash.log")
            with open(crash_path, "a", encoding="utf-8") as cf:
                cf.write(f"\n--- {time.strftime('%Y-%m-%d %H:%M:%S')} ---\n{text}\n")
        except Exception:
            pass
        try:
            if QApplication.instance() is not None and QApplication.platformName() != "offscreen":
                QMessageBox.critical(None, "MovieMuter - Error", text[-3000:])
        except Exception:
            pass
    sys.excepthook = _excepthook

    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    ex = MovieMuterUI()
    ex.show()
    sys.exit(app.exec_())