import hashlib
import os
import sys
import json
import shutil
import subprocess
import tempfile
import time
from PyQt5.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QPushButton, QLabel, QLineEdit,
    QComboBox, QCheckBox, QDoubleSpinBox, QProgressBar, QTextEdit,
    QTableWidget, QTableWidgetItem, QHeaderView, QFileDialog, QMessageBox,
    QGroupBox, QAbstractItemView
)
from PyQt5.QtCore import Qt, QThread, pyqtSignal

import cuda_manager
import engine_shared
import subtitle_generator
from step1_extract import extract_audio

class SubtitleWorkerThread(QThread):
    progress = pyqtSignal(int)
    log_text = pyqtSignal(str)
    file_started = pyqtSignal(str, int)
    file_finished = pyqtSignal(str, bool)
    all_finished = pyqtSignal(int)

    def __init__(self, items, settings):
        super().__init__()
        self.items = [dict(x) for x in items]
        self.settings = dict(settings)
        self._is_running = True
        self._proc = None

    def stop(self):
        self._is_running = False
        self.requestInterruption()
        proc = self._proc
        if proc is not None:
            try:
                proc.terminate()
                proc.wait(timeout=2)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass

    def _run_worker_once(self, cmd, env):
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            env=env,
            creationflags=engine_shared.SUBPROCESS_FLAGS,
        )
        self._proc = proc
        try:
            for line in proc.stdout:
                if not self._is_running:
                    break
                line_str = line.strip()
                if line_str.startswith("[SUB_PROGRESS]"):
                    try:
                        p_val = max(0, min(100, int(line_str.split()[1])))
                        self.progress.emit(p_val)
                    except Exception:
                        pass
                elif line_str:
                    self.log_text.emit(line_str)
            proc.wait()
            return proc.returncode
        finally:
            self._proc = None

    def run(self):
        is_frozen = getattr(sys, "frozen", False)
        app_dir = os.path.dirname(sys.executable) if is_frozen else os.path.dirname(os.path.abspath(__file__))
        work_dir = tempfile.mkdtemp(prefix="mm_subgen_")
        success_count = 0

        try:
            # Check CUDA properly via cuda_manager (torch is NOT bundled)
            device = "cuda" if cuda_manager.is_cuda_installed() else "cpu"

            env = os.environ.copy()
            env["PYTHONUNBUFFERED"] = "1"
            env["PYTHONIOENCODING"] = "utf-8"
            try:
                with open(engine_shared.get_settings_path(), "r", encoding="utf-8") as _sf:
                    _cfg = json.load(_sf)
                _cache = (_cfg.get("model_cache_dir") or "").strip()
                if _cache and os.path.isdir(_cache):
                    env["HF_HOME"] = _cache
                    env["HUGGINGFACE_HUB_CACHE"] = _cache
            except Exception:
                pass

            for idx, item in enumerate(self.items):
                if not self._is_running or self.isInterruptionRequested():
                    break

                video_path = item["path"]
                file_name = os.path.basename(video_path)
                self.file_started.emit(file_name, idx)
                self.log_text.emit(f"\n{'='*50}\nProcessing [{idx+1}/{len(self.items)}]: {file_name}\n{'='*50}")

                # Check transcription cache BEFORE extracting audio so cached re-exports skip FFmpeg!
                lang_setting = self.settings["language"]
                lang_norm = "auto" if lang_setting in ("auto", "", None) else lang_setting
                vad_params = dict(
                    threshold=self.settings.get("vad_threshold", 0.45),
                    min_speech_duration_ms=250,
                    max_speech_duration_s=30,
                    min_silence_duration_ms=500,
                    speech_pad_ms=400,
                )
                vad_sig = f"{vad_params['threshold']}|{self.settings.get('no_speech_threshold', 0.60)}|{self.settings.get('vad_filter', True)}"
                vad_hash = hashlib.sha1((json.dumps(vad_params, sort_keys=True) + vad_sig).encode("utf-8", "ignore")).hexdigest()[:12]
                expected_cache = subtitle_generator.get_transcription_cache_path(
                    video_path,
                    self.settings["model_name"],
                    lang_norm,
                    self.settings["task"],
                    self.settings.get("initial_prompt"),
                    vad_hash,
                )
                has_cache = (
                    not self.settings.get("force_transcribe", False)
                    and subtitle_generator.load_cached_transcription(expected_cache) is not None
                )

                temp_audio = os.path.join(work_dir, f"sub_audio_{idx}.wav")
                if has_cache:
                    self.log_text.emit("Step 1: Cached transcription found — skipping audio extraction.")
                else:
                    self.log_text.emit("Step 1: Extracting audio stream for transcription...")
                    ext_success = extract_audio(video_path, temp_audio)
                    if not ext_success or not self._is_running:
                        self.log_text.emit(f"ERROR: Failed to extract audio from {file_name}")
                        self.file_finished.emit(video_path, False)
                        continue

                lang_code = "en" if self.settings["task"] == "translate" else (lang_setting or "auto")
                fmt = self.settings["format"]
                output_sub_path = subtitle_generator.get_standard_subtitle_filename(
                    video_path,
                    language_code=lang_code,
                    format_ext=fmt,
                    custom_output_dir=self.settings.get("output_dir"),
                )

                run_start_time = time.time() - 0.1
                worker_cfg = {
                    "audio_path": temp_audio,
                    "source_video_path": video_path,
                    "output_sub_path": output_sub_path,
                    "device": device,
                    "model_name": self.settings["model_name"],
                    "language": self.settings["language"],
                    "task": self.settings["task"],
                    "suppress_music": self.settings["suppress_music"],
                    "smart_padding": self.settings["smart_padding"],
                    "max_end_padding": self.settings["max_end_padding"],
                    "initial_prompt": self.settings.get("initial_prompt"),
                    "force_transcribe": self.settings.get("force_transcribe", False),
                    "vad_threshold": self.settings.get("vad_threshold", 0.45),
                    "no_speech_threshold": self.settings.get("no_speech_threshold", 0.60),
                    "vad_filter": self.settings.get("vad_filter", True),
                    "format_type": fmt,
                }
                temp_cfg_path = os.path.join(work_dir, f"sub_cfg_{idx}.json")
                with open(temp_cfg_path, "w", encoding="utf-8") as f:
                    json.dump(worker_cfg, f, indent=4)

                if is_frozen:
                    cmd = [os.path.join(app_dir, "subtitle_worker.exe"), temp_cfg_path]
                else:
                    cmd = [sys.executable, os.path.join(app_dir, "subtitle_worker.py"), temp_cfg_path]

                self.log_text.emit(f"Step 2: Running Whisper AI ({self.settings['model_name']}) on {device.upper()}...")
                rc = self._run_worker_once(cmd, env)

                def _is_fresh_output():
                    return (
                        os.path.exists(output_sub_path)
                        and os.path.getsize(output_sub_path) > 0
                        and os.path.getmtime(output_sub_path) >= run_start_time
                    )

                # Retry once on CPU if CUDA worker crashed without producing output
                if self._is_running and device == "cuda" and rc != 0 and not _is_fresh_output():
                    self.log_text.emit("⚠️ CUDA worker failed — retrying on CPU...")
                    worker_cfg["device"] = "cpu"
                    with open(temp_cfg_path, "w", encoding="utf-8") as f:
                        json.dump(worker_cfg, f, indent=4)
                    rc = self._run_worker_once(cmd, env)

                for tf in (temp_audio, temp_cfg_path):
                    try:
                        if os.path.exists(tf):
                            os.remove(tf)
                    except Exception:
                        pass

                generated = _is_fresh_output()
                if generated and rc != 0:
                    self.log_text.emit(
                        "⚠️ Worker exited with a non-zero code, but a fresh subtitle "
                        "file was produced — accepting the result."
                    )

                if generated:
                    self.log_text.emit(f"✅ Generated: {os.path.basename(output_sub_path)}")

                    if self.settings.get("embed_into_video", False):
                        self.log_text.emit("Step 3: Embedding soft subtitle track into video container...")
                        base_root, ext = os.path.splitext(video_path)
                        embedded_output = f"{base_root} [Subtitled]{ext}"
                        title_name = "English" if self.settings["task"] == "translate" else engine_shared.get_language_name(lang_code)
                        embed_success = subtitle_generator.embed_subtitles_into_video(
                            video_path,
                            output_sub_path,
                            embedded_output,
                            language_code=lang_code,
                            title=title_name,
                        )
                        if embed_success:
                            self.log_text.emit(f"✅ Embedded Video Created: {os.path.basename(embedded_output)}")
                        else:
                            self.log_text.emit("⚠️ WARNING: Failed to embed subtitle track into the video.")

                    success_count += 1
                    self.file_finished.emit(video_path, True)
                else:
                    self.log_text.emit(f"❌ Failed to generate subtitles for {file_name}")
                    self.file_finished.emit(video_path, False)
        except Exception as e:
            self.log_text.emit(f"ERROR: Subtitle thread crashed: {e}")
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)
            self.all_finished.emit(success_count)


class SubtitlesTabUI(QDialog):
    """
    Modern Subtitle Generation Tab / Window
    - Direct support for Korean Kdramas (translation to English + native Korean)
    - Music lyric suppression
    - Smart Reading Time Padding
    - Standard Plex/Jellyfin naming convention: movie_name.en.srt
    """
    def __init__(self, initial_files=None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("AI Subtitle Generator")
        self.resize(950, 680)
        self.setStyleSheet("""
            QDialog {
                background-color: #121214;
                color: #f5f5f7;
                font-family: '-apple-system', 'Segoe UI', sans-serif;
            }
            QLabel {
                color: #f5f5f7;
            }
            QLineEdit, QComboBox, QDoubleSpinBox {
                background-color: #1c1c1e;
                color: #f5f5f7;
                border: 1px solid #2c2c2e;
                border-radius: 8px;
                padding: 8px;
                font-size: 13px;
            }
            QLineEdit:focus, QComboBox:focus {
                border: 1px solid #0a84ff;
            }
            QComboBox QAbstractItemView {
                background-color: #1c1c1e;
                color: #f5f5f7;
                selection-background-color: #0a84ff;
                selection-color: #ffffff;
                border: 1px solid #3a3a3c;
                outline: none;
            }
            QPushButton {
                background-color: #2c2c2e;
                color: #f5f5f7;
                border-radius: 8px;
                padding: 10px 16px;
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
                padding: 6px;
            }
            QHeaderView::section {
                background-color: #2c2c2e;
                color: #a1a1a6;
                font-weight: bold;
                padding: 6px;
                border: none;
                font-size: 12px;
            }
            QCheckBox {
                color: #f5f5f7;
                font-size: 13px;
                spacing: 8px;
            }
            QProgressBar {
                border: none;
                background-color: #1a1a1a;
                border-radius: 8px;
                height: 14px;
                text-align: center;
                color: transparent;
            }
            QProgressBar::chunk {
                background-color: #30d158;
                border-radius: 8px;
            }
        """)
        self.setAcceptDrops(True)
        self.files_list = []
        self.worker_thread = None

        self.init_ui()

        if initial_files:
            self.add_files(initial_files)

        # Restore previously saved Subtitle Generator settings (if any)
        self.load_subtitle_settings()

    def init_ui(self):
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(20, 20, 20, 20)
        main_layout.setSpacing(14)

        # Header Title & Subtitle
        header_layout = QHBoxLayout()
        title_box = QVBoxLayout()
        title = QLabel("💬 AI Subtitle Generator")
        title.setStyleSheet("font-size: 20px; font-weight: bold; color: #32d74b;")
        subtitle = QLabel("Generate accurate subtitles & translations with smart reading speed and music suppression.")
        subtitle.setStyleSheet("color: #a1a1a6; font-size: 12px;")
        title_box.addWidget(title)
        title_box.addWidget(subtitle)
        header_layout.addLayout(title_box)
        header_layout.addStretch()

        self.btn_add_files = QPushButton("➕ Add Video(s)")
        self.btn_add_files.setStyleSheet("background-color: #0a84ff; color: white;")
        self.btn_add_files.setCursor(Qt.PointingHandCursor)
        self.btn_add_files.clicked.connect(self.browse_files)
        header_layout.addWidget(self.btn_add_files)

        self.btn_clear_list = QPushButton("🗑️ Clear")
        self.btn_clear_list.setStyleSheet("background-color: #2c2c2e; color: #ff453a;")
        self.btn_clear_list.setCursor(Qt.PointingHandCursor)
        self.btn_clear_list.clicked.connect(self.clear_files)
        header_layout.addWidget(self.btn_clear_list)

        main_layout.addLayout(header_layout)

        # Settings GroupBox
        settings_group = QGroupBox("Subtitle & AI Settings")
        settings_group.setStyleSheet("QGroupBox { font-weight: bold; color: #0a84ff; border: 1px solid #2c2c2e; border-radius: 10px; margin-top: 6px; padding: 12px; }")
        settings_layout = QVBoxLayout(settings_group)
        settings_layout.setSpacing(10)

        # Row 1: Source Language, Task (Translate vs Native), Model, Format
        row1 = QHBoxLayout()
        
        row1.addWidget(QLabel("Spoken Language:"))
        self.combo_lang = QComboBox()
        self.combo_lang.addItems(["Korean (ko)", "Japanese (ja)", "English (en)", "Chinese (zh)", "Spanish (es)", "Auto-Detect"])
        self.combo_lang.setCurrentIndex(0) # Default Korean
        row1.addWidget(self.combo_lang)

        row1.addSpacing(10)
        row1.addWidget(QLabel("Output Task:"))
        self.combo_task = QComboBox()
        self.combo_task.addItems(["Translate to English (.en)", "Transcribe Native Spoken Language"])
        self.combo_task.setCurrentIndex(0) # Default Translate to English
        row1.addWidget(self.combo_task)

        row1.addSpacing(10)
        row1.addWidget(QLabel("AI Model:"))
        self.combo_model = QComboBox()
        self.combo_model.addItems([
            "medium (Recommended for K-Drama)",
            "large-v3-turbo (Fast + High Accuracy)",
            "large-v3 (Maximum Accuracy)",
            "small (Fast)",
            "base (Quick Test)",
        ])
        self.combo_model.setCurrentIndex(0)
        row1.addWidget(self.combo_model)

        row1.addSpacing(10)
        row1.addWidget(QLabel("Format:"))
        self.combo_format = QComboBox()
        self.combo_format.addItems(["SRT (.srt)", "VTT (.vtt)", "ASS (.ass)"])
        self.combo_format.setCurrentIndex(0)
        row1.addWidget(self.combo_format)

        settings_layout.addLayout(row1)

        # Row 2: Smart Features Checkboxes
        row2 = QHBoxLayout()
        
        self.chk_smart_padding = QCheckBox("✨ Smart Reading Padding (Extends time if fast dialogue)")
        self.chk_smart_padding.setChecked(True)
        row2.addWidget(self.chk_smart_padding)

        self.chk_music_suppress = QCheckBox("🎵 Suppress Background Music / SFX (Do not subtitle music)")
        self.chk_music_suppress.setChecked(True)
        row2.addWidget(self.chk_music_suppress)

        self.chk_embed = QCheckBox("🎬 Also Soft-Embed into Video File")
        self.chk_embed.setChecked(False)
        row2.addWidget(self.chk_embed)

        self.chk_force = QCheckBox("🔄 Force Re-Transcribe (ignore cache)")
        self.chk_force.setChecked(False)
        self.chk_force.setToolTip("Re-run Whisper even if a cached transcription exists for this file/model/language.")
        row2.addWidget(self.chk_force)

        row2.addStretch()
        settings_layout.addLayout(row2)

        # Row 3: Max padding spinbox & Initial Prompt for K-Drama context
        row3 = QHBoxLayout()
        row3.addWidget(QLabel("Max Smart Padding:"))
        self.spin_padding = QDoubleSpinBox()
        self.spin_padding.setRange(0.2, 3.0)
        self.spin_padding.setValue(1.2)
        self.spin_padding.setSingleStep(0.1)
        self.spin_padding.setSuffix(" sec")
        row3.addWidget(self.spin_padding)

        row3.addSpacing(15)
        row3.addWidget(QLabel("Context / Prompt:"))
        self.prompt_input = QLineEdit()
        self.prompt_input.setPlaceholderText("e.g. K-Drama dialogue, character names, honorifics (oppa, unnie, hyung)...")
        row3.addWidget(self.prompt_input, stretch=1)

        settings_layout.addLayout(row3)

        # Row 4: Speech detection sensitivity (helps capture soft / whispered / crying speech)
        row4 = QHBoxLayout()
        row4.addWidget(QLabel("Speech Detection:"))
        self.combo_sensitivity = QComboBox()
        self.combo_sensitivity.addItems([
            "Sensitive (soft speech, VAD on)",
            "Balanced (default)",
            "Strict (cleaner, may drop quiet speech)",
            "Maximum Capture (no VAD — speech over music)",
        ])
        self.combo_sensitivity.setCurrentIndex(0)  # Sensitive: VAD ON at low threshold = accurate default
        self.combo_sensitivity.setToolTip(
            "Sensitive keeps Silero voice filtering ON but at a low threshold, so quiet / whispered / "
            "emotional speech is still captured while music and silence are filtered out (accurate default). "
            "Use 'Maximum Capture (no VAD)' ONLY when characters talk over loud background music — it hears "
            "everything but may also transcribe some music as text (less accurate)."
        )
        row4.addWidget(self.combo_sensitivity)

        row4.addSpacing(15)
        self.chk_disable_vad = QCheckBox("Disable VAD (let Whisper detect speech)")
        self.chk_disable_vad.setChecked(False)
        self.chk_disable_vad.setToolTip(
            "Turns off Silero voice-activity filtering entirely; Whisper decides what is speech. "
            "Captures the most audio but may include more noise/music."
        )
        row4.addWidget(self.chk_disable_vad)

        row4.addStretch()
        settings_layout.addLayout(row4)
        main_layout.addWidget(settings_group)

        # Table of Files
        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["Video File", "Status", "Expected Subtitle Output"])
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        main_layout.addWidget(self.table, stretch=1)

        # Progress Bar & Log Output
        self.progress_bar = QProgressBar()
        self.progress_bar.setValue(0)
        main_layout.addWidget(self.progress_bar)

        self.log_box = QTextEdit()
        self.log_box.setReadOnly(True)
        self.log_box.setMaximumHeight(120)
        self.log_box.setStyleSheet("background-color: #0d0d0d; border: 1px solid #2c2c2e; border-radius: 8px; font-family: monospace; font-size: 11px; color: #a1a1a6;")
        main_layout.addWidget(self.log_box)

        # Bottom Action Bar
        bottom_layout = QHBoxLayout()
        self.status_label = QLabel("Drag & drop video files here or click Add Video(s)")
        self.status_label.setStyleSheet("color: #a1a1a6; font-size: 13px;")
        bottom_layout.addWidget(self.status_label)
        bottom_layout.addStretch()

        self.btn_stop = QPushButton("🛑 Stop")
        self.btn_stop.setStyleSheet("background-color: #ff3b30; color: white;")
        self.btn_stop.setCursor(Qt.PointingHandCursor)
        self.btn_stop.clicked.connect(self.stop_generation)
        self.btn_stop.hide()
        bottom_layout.addWidget(self.btn_stop)

        self.btn_close = QPushButton("Close")
        self.btn_close.clicked.connect(self.reject)
        bottom_layout.addWidget(self.btn_close)

        self.btn_generate = QPushButton("🚀 Generate Subtitles")
        self.btn_generate.setStyleSheet("background-color: #30d158; color: black; font-size: 14px; font-weight: bold; padding: 12px 24px;")
        self.btn_generate.setCursor(Qt.PointingHandCursor)
        self.btn_generate.clicked.connect(self.start_generation)
        bottom_layout.addWidget(self.btn_generate)

        main_layout.addLayout(bottom_layout)

        # Connect UI changes to update expected output in table
        self.combo_lang.currentIndexChanged.connect(self.refresh_table)
        self.combo_task.currentIndexChanged.connect(self.refresh_table)
        self.combo_format.currentIndexChanged.connect(self.refresh_table)

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event):
        if self.worker_thread and self.worker_thread.isRunning():
            return
        files = []
        for url in event.mimeData().urls():
            path = url.toLocalFile()
            if os.path.isfile(path) and path.lower().endswith((".mp4", ".mkv", ".avi", ".mov", ".ts", ".m4v", ".webm")):
                files.append(path)
            elif os.path.isdir(path):
                for root, _, dir_files in os.walk(path):
                    for f in dir_files:
                        if f.lower().endswith((".mp4", ".mkv", ".avi", ".mov", ".ts", ".m4v", ".webm")):
                            files.append(os.path.join(root, f))
        if files:
            self.add_files(files)

    def browse_files(self):
        paths, _ = QFileDialog.getOpenFileNames(self, "Select Video Files", "", "Video Files (*.mp4 *.mkv *.avi *.mov *.ts *.m4v *.webm)")
        if paths:
            self.add_files(paths)

    def add_files(self, paths):
        for path in paths:
            if not any(item["path"] == path for item in self.files_list):
                self.files_list.append({"path": path, "status": "Ready"})
        self.refresh_table()

    def clear_files(self):
        self.files_list.clear()
        self.refresh_table()

    def get_current_settings(self):
        lang_map = {
            0: "ko",
            1: "ja",
            2: "en",
            3: "zh",
            4: "es",
            5: "auto"
        }
        lang_code = lang_map.get(self.combo_lang.currentIndex(), "ko")
        task = "translate" if self.combo_task.currentIndex() == 0 else "transcribe"
        
        model_str = self.combo_model.currentText().split()[0]
        fmt_str = self.combo_format.currentText().split()[0].lower()

        # Speech-detection sensitivity -> (VAD threshold, no_speech_threshold, VAD enabled)
        # Note: in Whisper, a segment is dropped when no_speech_prob > no_speech_threshold.
        # Higher no_speech_threshold = MORE sensitive (keeps quiet speech); lower = STRICTER.
        sens_map = {
            0: (0.30, 0.75, True),    # Sensitive: VAD on (low), keeps quiet/whispered speech
            1: (0.45, 0.60, True),    # Balanced
            2: (0.60, 0.40, True),    # Strict (drops quiet/noisy segments)
            3: (0.30, 0.85, False),   # Maximum Capture: no VAD (speech over loud music)
        }
        vad_threshold, no_speech_threshold, vad_default = sens_map.get(self.combo_sensitivity.currentIndex(), (0.30, 0.75, True))
        # The "Disable VAD" checkbox forces VAD off regardless of the preset above
        vad_filter = not self.chk_disable_vad.isChecked() and vad_default

        return {
            "language": lang_code,
            "task": task,
            "model_name": model_str,
            "format": fmt_str,
            "smart_padding": self.chk_smart_padding.isChecked(),
            "suppress_music": self.chk_music_suppress.isChecked(),
            "embed_into_video": self.chk_embed.isChecked(),
            "force_transcribe": self.chk_force.isChecked(),
            "max_end_padding": self.spin_padding.value(),
            "initial_prompt": self.prompt_input.text().strip() or None,
            "vad_threshold": vad_threshold,
            "no_speech_threshold": no_speech_threshold,
            "vad_filter": vad_filter
        }

    def refresh_table(self):
        self.table.setRowCount(0)
        settings = self.get_current_settings()
        lang_code = "en" if settings["task"] == "translate" else (settings["language"] or "ko")

        for row, item in enumerate(self.files_list):
            self.table.insertRow(row)
            
            # Col 0: File Name
            f_item = QTableWidgetItem(os.path.basename(item["path"]))
            self.table.setItem(row, 0, f_item)

            # Col 1: Status
            status_item = QTableWidgetItem(item.get("status", "Ready"))
            if item.get("status") == "Done":
                status_item.setForeground(Qt.green)
            elif item.get("status") == "Processing...":
                status_item.setForeground(Qt.yellow)
            elif item.get("status") == "Failed":
                status_item.setForeground(Qt.red)
            self.table.setItem(row, 1, status_item)

            # Col 2: Expected Output Subtitle
            exp_sub = subtitle_generator.get_standard_subtitle_filename(
                item["path"],
                language_code=lang_code,
                format_ext=settings["format"]
            )
            sub_item = QTableWidgetItem(os.path.basename(exp_sub))
            sub_item.setForeground(Qt.cyan)
            self.table.setItem(row, 2, sub_item)

        count = len(self.files_list)
        self.status_label.setText(f"{count} file(s) loaded. Ready to generate subtitles.")

    # ── Persistence: remember Subtitle Generator settings across runs ───────
    def save_subtitle_settings(self, settings):
        try:
            path = engine_shared.get_settings_path()
            if os.path.exists(path):
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
            else:
                data = {}
            data["subtitle_generator"] = {
                "language": settings["language"],
                "task": settings["task"],
                "model_name": settings["model_name"],
                "format": settings["format"],
                "smart_padding": settings["smart_padding"],
                "suppress_music": settings["suppress_music"],
                "embed_into_video": settings["embed_into_video"],
                "force_transcribe": settings["force_transcribe"],
                "max_end_padding": settings["max_end_padding"],
                "initial_prompt": settings["initial_prompt"],
                "sensitivity_index": self.combo_sensitivity.currentIndex(),
                "disable_vad": self.chk_disable_vad.isChecked(),
            }
            with open(path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=4)
        except Exception as e:
            print(f"DEBUG: Failed to save subtitle settings: {e}")

    def load_subtitle_settings(self):
        try:
            path = engine_shared.get_settings_path()
            if not os.path.exists(path):
                return
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            sg = data.get("subtitle_generator")
            if not isinstance(sg, dict):
                return

            lang_map = {"ko": 0, "ja": 1, "en": 2, "zh": 3, "es": 4, "auto": 5}
            self.combo_lang.setCurrentIndex(lang_map.get(sg.get("language"), 0))
            self.combo_task.setCurrentIndex(0 if sg.get("task", "translate") == "translate" else 1)
            model = sg.get("model_name", "medium")
            for i in range(self.combo_model.count()):
                if self.combo_model.itemText(i).split()[0] == model:
                    self.combo_model.setCurrentIndex(i)
                    break
            fmt = sg.get("format", "srt")
            idx = self.combo_format.findText(fmt, Qt.MatchStartsWith)
            if idx >= 0:
                self.combo_format.setCurrentIndex(idx)
            self.chk_smart_padding.setChecked(sg.get("smart_padding", True))
            self.chk_music_suppress.setChecked(sg.get("suppress_music", True))
            self.chk_embed.setChecked(sg.get("embed_into_video", False))
            self.chk_force.setChecked(sg.get("force_transcribe", False))
            self.spin_padding.setValue(float(sg.get("max_end_padding", 1.2)))
            self.prompt_input.setText(sg.get("initial_prompt") or "")
            self.combo_sensitivity.setCurrentIndex(int(sg.get("sensitivity_index", 0)))
            self.chk_disable_vad.setChecked(sg.get("disable_vad", False))
        except Exception as e:
            print(f"DEBUG: Failed to load subtitle settings: {e}")

    def start_generation(self):
        if not self.files_list:
            QMessageBox.information(self, "No Files", "Please add at least one video file.")
            return

        if self.worker_thread and self.worker_thread.isRunning():
            QMessageBox.warning(self, "Busy", "Subtitle generation is currently in progress.")
            return

        settings = self.get_current_settings()
        self.save_subtitle_settings(settings)
        self.btn_generate.setEnabled(False)
        self.btn_generate.setText("⏳ Generating...")
        self.btn_add_files.setEnabled(False)
        self.btn_clear_list.setEnabled(False)
        self.progress_bar.setValue(0)
        self.log_box.clear()

        self.worker_thread = SubtitleWorkerThread(self.files_list, settings)
        self.worker_thread.progress.connect(self.progress_bar.setValue)
        self.worker_thread.log_text.connect(self.log_box.append)
        self.worker_thread.file_started.connect(self.on_file_started)
        self.worker_thread.file_finished.connect(self.on_file_finished)
        self.worker_thread.all_finished.connect(self.on_all_finished)
        self.btn_stop.setEnabled(True)
        self.btn_stop.show()
        self.worker_thread.start()

    def stop_generation(self):
        if self.worker_thread and self.worker_thread.isRunning():
            self.btn_stop.setEnabled(False)
            self.log_box.append("Stopping subtitle generation...")
            self.worker_thread.stop()

    def done(self, result):
        if self.worker_thread and self.worker_thread.isRunning():
            self.worker_thread.stop()
            self.worker_thread.wait(5000)
        super().done(result)

    def on_file_started(self, name, idx):
        if idx < len(self.files_list):
            self.files_list[idx]["status"] = "Processing..."
            self.refresh_table()

    def on_file_finished(self, path, success):
        for item in self.files_list:
            if item["path"] == path:
                item["status"] = "Done" if success else "Failed"
                break
        self.refresh_table()

    def on_all_finished(self, count):
        self.btn_stop.hide()
        self.btn_generate.setEnabled(True)
        self.btn_generate.setText("🚀 Generate Subtitles")
        self.btn_add_files.setEnabled(True)
        self.btn_clear_list.setEnabled(True)
        if count > 0:
            self.progress_bar.setValue(100)
        QMessageBox.information(self, "Complete", f"Subtitle generation complete!\nSuccessfully generated {count} of {len(self.files_list)} files.")
