import os
import re
import shutil
import tempfile

from PyQt5.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QPushButton, QLabel, QLineEdit,
    QComboBox, QCheckBox, QProgressBar, QTextEdit, QTableWidget,
    QTableWidgetItem, QHeaderView, QFileDialog, QMessageBox, QGroupBox,
    QAbstractItemView, QInputDialog
)
from PyQt5.QtCore import Qt, QThread, pyqtSignal

import engine_shared
import subtitle_censor

VIDEO_EXTS = {".mp4", ".mkv", ".avi", ".mov", ".wmv", ".ts", ".m4v", ".webm"}
SUB_EXTS = {".srt", ".vtt", ".ass", ".ssa"}


class SubtitleCensorThread(QThread):
    progress = pyqtSignal(int)
    log_text = pyqtSignal(str)
    file_finished = pyqtSignal(str, bool, str)  # source, success, output_summary
    all_finished = pyqtSignal(int)

    def __init__(self, items, mappings, settings):
        super().__init__()
        self.items = [dict(x) for x in items]
        self.mappings = [dict(m) for m in mappings]
        self.settings = dict(settings)
        self._is_running = True

    def stop(self):
        self._is_running = False
        self.requestInterruption()

    def run(self):
        work_dir = tempfile.mkdtemp(prefix="mm_censor_")
        success_count = 0

        try:
            for idx, item in enumerate(self.items):
                if not self._is_running or self.isInterruptionRequested():
                    break

                source = item["path"]
                kind = item["kind"]
                name = os.path.basename(source)
                self.log_text.emit(f"\n{'='*50}\nProcessing [{idx+1}/{len(self.items)}]: {name}\n{'='*50}")
                self.progress.emit(int((idx / max(1, len(self.items))) * 100))

                try:
                    fmt = self.settings["format"].lower()
                    out_dir = self.settings.get("output_dir") or os.path.dirname(source)
                    os.makedirs(out_dir, exist_ok=True)

                    src_base, src_ext = os.path.splitext(os.path.basename(source))
                    src_ext_low = src_ext.lower()
                    # Preserve existing language suffix (e.g. Movie.en.srt -> Movie.censored.en.srt)
                    lang_suffix_m = re.search(r"(\.(?:en|eng|ko|kor|ja|jpn|es|spa|fr|fra|de|deu|zh|zho|it|ita|pt|por|ru|rus))$", src_base, re.IGNORECASE)
                    lang_suffix = lang_suffix_m.group(1) if lang_suffix_m else ""
                    clean_base = src_base[: -len(lang_suffix)] if lang_suffix else src_base
                    ext_file = os.path.join(out_dir, f"{clean_base}.censored{lang_suffix}.{fmt}")

                    lang_used = "eng"
                    outputs = []

                    # Fast-path ASS -> ASS in-place censoring preserves all ASS headers, styles & effects
                    if kind == "subtitle" and src_ext_low in (".ass", ".ssa") and fmt == "ass":
                        self.log_text.emit("Censoring ASS/SSA file in-place (preserving styles & formatting)...")
                        ok, count, n_lines = subtitle_censor.censor_ass_file_in_place(source, ext_file, self.mappings)
                        if not ok or n_lines == 0:
                            self.log_text.emit("ERROR: No Dialogue lines found in ASS file.")
                            self.file_finished.emit(source, False, "")
                            continue
                        self.log_text.emit(f"Censored {count} occurrence(s) across {n_lines} ASS lines.")
                        outputs.append(os.path.basename(ext_file))
                        self.log_text.emit(f"Saved censored subtitle: {os.path.basename(ext_file)}")
                        success_count += 1
                        self.file_finished.emit(source, True, ", ".join(outputs))
                        continue

                    segments = []
                    if kind == "video":
                        streams = subtitle_censor.find_subtitle_streams(source)
                        if not streams:
                            self.log_text.emit("ERROR: No subtitle stream found in this video.")
                            self.file_finished.emit(source, False, "")
                            continue
                        stream = subtitle_censor.pick_english_stream(streams)
                        if not stream.get("is_text", True):
                            self.log_text.emit(
                                f"ERROR: Video only contains bitmap subtitles (codec: {stream['codec']}, e.g. PGS/VobSub) "
                                "which cannot be text-censored directly. Use AI Subtitle Generator or an external .srt file."
                            )
                            self.file_finished.emit(source, False, "")
                            continue
                        lang_used = stream["lang"] if stream["lang"] not in ("und", "") else "eng"
                        self.log_text.emit(
                            f"Found subtitle stream #{stream['index']} "
                            f"(codec: {stream['codec']}, lang: {lang_used}). Extracting..."
                        )
                        temp_srt = os.path.join(work_dir, f"censor_{idx}.srt")
                        if not subtitle_censor.extract_subtitle_stream(source, stream["index"], temp_srt):
                            self.log_text.emit("ERROR: Failed to extract subtitle stream.")
                            self.file_finished.emit(source, False, "")
                            continue
                        segments = subtitle_censor.load_subtitle_file(temp_srt)
                    else:
                        self.log_text.emit(f"Loading external subtitle file ({src_ext_low})...")
                        segments = subtitle_censor.load_subtitle_file(source)

                    if not segments:
                        self.log_text.emit("ERROR: No subtitle cues could be parsed.")
                        self.file_finished.emit(source, False, "")
                        continue

                    self.log_text.emit(f"Loaded {len(segments)} subtitle lines. Censoring...")
                    segments, count = subtitle_censor.censor_segments(segments, self.mappings)
                    self.log_text.emit(f"Censored {count} occurrence(s) across the subtitle.")

                    subtitle_censor.write_subtitle_file(segments, ext_file, fmt)
                    outputs.append(os.path.basename(ext_file))
                    self.log_text.emit(f"Saved censored subtitle: {os.path.basename(ext_file)}")

                    if self.settings.get("embed") and kind == "video":
                        embedded = os.path.join(out_dir, f"{clean_base} [Censored]{src_ext}")
                        lang_title = f"{engine_shared.get_language_name(lang_used)} (Censored)"
                        if subtitle_censor.mux_censored_subtitle(
                            source, ext_file, embedded, lang=lang_used, title=lang_title
                        ):
                            outputs.append(os.path.basename(embedded))
                            self.log_text.emit(f"Embedded censored subtitle into: {os.path.basename(embedded)}")
                        else:
                            self.log_text.emit("WARNING: Failed to re-embed subtitle into the video.")

                    success_count += 1
                    self.file_finished.emit(source, True, ", ".join(outputs))
                except Exception as e:
                    self.log_text.emit(f"ERROR: {e}")
                    self.file_finished.emit(source, False, "")
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)
            self.progress.emit(100 if success_count > 0 else 0)
            self.all_finished.emit(success_count)


class SubtitleCensorUI(QDialog):
    """
    Stand-alone window for censoring profanity in embedded (extracted) or
    external (.srt/.vtt/.ass) subtitles. Word censoring rules are fully
    independent from the audio-mute word lists and can be saved as presets.
    """
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Subtitle Censor")
        self.resize(980, 720)
        self.setStyleSheet("""
            QDialog {
                background-color: #121214;
                color: #f5f5f7;
                font-family: '-apple-system', 'Segoe UI', sans-serif;
            }
            QLabel { color: #f5f5f7; }
            QLineEdit, QComboBox, QDoubleSpinBox {
                background-color: #1c1c1e;
                color: #f5f5f7;
                border: 1px solid #2c2c2e;
                border-radius: 8px;
                padding: 8px;
                font-size: 13px;
            }
            QLineEdit:focus, QComboBox:focus { border: 1px solid #0a84ff; }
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
            QPushButton:hover { background-color: #3a3a3c; }
            QTableWidget {
                background-color: #1c1c1e;
                gridline-color: #2c2c2e;
                color: #f5f5f7;
                border: 1px solid #2c2c2e;
                border-radius: 10px;
                font-size: 13px;
            }
            QTableWidget::item { padding: 6px; }
            QTableWidget::item:selected { background-color: #0a84ff; color: white; }
            QHeaderView::section {
                background-color: #2c2c2e;
                color: #a1a1a6;
                font-weight: bold;
                padding: 6px;
                border: none;
                font-size: 12px;
            }
            QCheckBox { color: #f5f5f7; font-size: 13px; spacing: 8px; }
            QProgressBar {
                border: none;
                background-color: #1a1a1a;
                border-radius: 8px;
                height: 14px;
                text-align: center;
                color: transparent;
            }
            QProgressBar::chunk { background-color: #ff375f; border-radius: 8px; }
            QGroupBox {
                font-weight: bold;
                color: #ff375f;
                border: 1px solid #2c2c2e;
                border-radius: 10px;
                padding: 12px;
                margin-top: 6px;
            }
        """)
        self.setAcceptDrops(True)

        self.files_list = []      # list of dict {path, kind, status, output}
        self.mappings = []        # list of dict {word, replace}
        self.worker_thread = None
        self.custom_presets = subtitle_censor.load_censor_presets()
        self.active_preset = ""

        self.init_ui()
        self.populate_preset_combo()
        # Load the default Profanity preset on open
        default_name = "Profanity (Default)"
        if default_name in self.all_presets():
            self.load_preset_into_table(default_name)
            self.preset_combo.setCurrentText(default_name)
            self.active_preset = default_name

    # ------------------------------------------------------------------ UI
    def init_ui(self):
        main = QVBoxLayout(self)
        main.setContentsMargins(20, 20, 20, 20)
        main.setSpacing(14)

        # Header
        header = QHBoxLayout()
        title_box = QVBoxLayout()
        title = QLabel("🚫 Subtitle Censor")
        title.setStyleSheet("font-size: 20px; font-weight: bold; color: #ff375f;")
        subtitle = QLabel("Censor profanity in embedded (extracted) or external subtitle files. "
                          "Define your own rules and save them as presets.")
        subtitle.setStyleSheet("color: #a1a1a6; font-size: 12px;")
        title_box.addWidget(title)
        title_box.addWidget(subtitle)
        header.addLayout(title_box)
        header.addStretch()

        self.btn_add_video = QPushButton("➕ Add Video(s)")
        self.btn_add_video.setStyleSheet("background-color: #0a84ff; color: white;")
        self.btn_add_video.setCursor(Qt.PointingHandCursor)
        self.btn_add_video.clicked.connect(self.browse_videos)

        self.btn_add_sub = QPushButton("➕ Add Subtitle File(s)")
        self.btn_add_sub.setStyleSheet("background-color: #5e5ce6; color: white;")
        self.btn_add_sub.setCursor(Qt.PointingHandCursor)
        self.btn_add_sub.clicked.connect(self.browse_subs)

        self.btn_clear = QPushButton("🗑️ Clear")
        self.btn_clear.setStyleSheet("background-color: #2c2c2e; color: #ff453a;")
        self.btn_clear.setCursor(Qt.PointingHandCursor)
        self.btn_clear.clicked.connect(self.clear_files)

        header.addWidget(self.btn_add_video)
        header.addWidget(self.btn_add_sub)
        header.addWidget(self.btn_clear)
        main.addLayout(header)

        # Files table
        self.file_table = QTableWidget(0, 4)
        self.file_table.setHorizontalHeaderLabels(["Source File", "Type", "Status", "Output"])
        self.file_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.file_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.file_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeToContents)
        self.file_table.horizontalHeader().setSectionResizeMode(3, QHeaderView.Stretch)
        self.file_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.file_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.file_table.setMaximumHeight(150)
        main.addWidget(self.file_table)

        # Censor words section
        words_group = QGroupBox("Censor Word Rules")
        words_layout = QVBoxLayout(words_group)
        words_layout.setSpacing(10)

        # Preset bar
        preset_bar = QHBoxLayout()
        preset_bar.addWidget(QLabel("Preset:"))
        self.preset_combo = QComboBox()
        self.preset_combo.setCursor(Qt.PointingHandCursor)
        self.preset_combo.currentTextChanged.connect(self.on_preset_changed)
        preset_bar.addWidget(self.preset_combo, stretch=1)

        self.btn_save_preset = QPushButton("💾 Save Preset")
        self.btn_save_preset.setStyleSheet("background-color: #0a84ff; color: white;")
        self.btn_save_preset.setCursor(Qt.PointingHandCursor)
        self.btn_save_preset.clicked.connect(self.save_preset)

        self.btn_del_preset = QPushButton("🗑️ Delete")
        self.btn_del_preset.setCursor(Qt.PointingHandCursor)
        self.btn_del_preset.clicked.connect(self.delete_preset)

        preset_bar.addWidget(self.btn_save_preset)
        preset_bar.addWidget(self.btn_del_preset)
        words_layout.addLayout(preset_bar)

        # Mapping table
        self.map_table = QTableWidget(0, 2)
        self.map_table.setHorizontalHeaderLabels(["Original Word", "Censored As"])
        self.map_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.map_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        self.map_table.setEditTriggers(QAbstractItemView.DoubleClicked | QAbstractItemView.EditKeyPressed)
        self.map_table.cellChanged.connect(self.on_map_cell_changed)
        words_layout.addWidget(self.map_table, stretch=1)

        # Add / control row
        add_bar = QHBoxLayout()
        self.word_input = QLineEdit()
        self.word_input.setPlaceholderText("Original word (e.g. fuck)")
        self.censor_input = QLineEdit()
        self.censor_input.setPlaceholderText("Censored form (e.g. f***)")
        self.censor_input.returnPressed.connect(self.add_mapping_row)

        btn_add = QPushButton("➕ Add Rule")
        btn_add.setStyleSheet("background-color: #30d158; color: black;")
        btn_add.setCursor(Qt.PointingHandCursor)
        btn_add.clicked.connect(self.add_mapping_row)

        btn_auto = QPushButton("✨ Auto-Fill Censored")
        btn_auto.setCursor(Qt.PointingHandCursor)
        btn_auto.clicked.connect(self.auto_fill)

        btn_remove = QPushButton("🗑️ Remove Selected")
        btn_remove.setCursor(Qt.PointingHandCursor)
        btn_remove.clicked.connect(self.remove_selected_row)

        add_bar.addWidget(self.word_input, stretch=1)
        add_bar.addWidget(self.censor_input, stretch=1)
        add_bar.addWidget(btn_add)
        add_bar.addWidget(btn_auto)
        add_bar.addWidget(btn_remove)
        words_layout.addLayout(add_bar)

        note = QLabel("Words are matched as whole words, case-insensitively "
                      "(e.g. 'Fuck!' -> 'f***!'). Longer words are applied first.")
        note.setStyleSheet("color: #636366; font-size: 11px;")
        words_layout.addWidget(note)

        main.addWidget(words_group, stretch=1)

        # Output options
        self.out_group = QGroupBox("Output Options")
        out_group_layout = QVBoxLayout(self.out_group)
        out_group_layout.setSpacing(10)

        out_layout = QHBoxLayout()
        out_layout.setSpacing(12)

        out_layout.addWidget(QLabel("Format:"))
        self.fmt_combo = QComboBox()
        self.fmt_combo.addItems(["SRT (.srt)", "VTT (.vtt)", "ASS (.ass)"])
        self.fmt_combo.setCurrentIndex(0)
        out_layout.addWidget(self.fmt_combo)

        self.chk_embed = QCheckBox("🎬 Re-embed into video (replace subtitle track)")
        self.chk_embed.setChecked(True)
        out_layout.addWidget(self.chk_embed)

        out_layout.addStretch()

        out_dir_layout = QHBoxLayout()
        out_dir_layout.addWidget(QLabel("Output Folder:"))
        self.out_dir_input = QLineEdit()
        self.out_dir_input.setPlaceholderText("Default: same folder as source")
        self.btn_out_browse = QPushButton("Browse")
        self.btn_out_browse.setCursor(Qt.PointingHandCursor)
        self.btn_out_browse.clicked.connect(self.browse_out_dir)
        out_dir_layout.addWidget(self.out_dir_input, stretch=1)
        out_dir_layout.addWidget(self.btn_out_browse)

        out_group_layout.addLayout(out_layout)
        out_group_layout.addLayout(out_dir_layout)
        main.addWidget(self.out_group)

        # Progress + log
        self.progress_bar = QProgressBar()
        self.progress_bar.setValue(0)
        main.addWidget(self.progress_bar)

        self.log_box = QTextEdit()
        self.log_box.setReadOnly(True)
        self.log_box.setMaximumHeight(120)
        self.log_box.setStyleSheet("background-color: #0d0d0d; border: 1px solid #2c2c2e; "
                                   "border-radius: 8px; font-family: monospace; font-size: 11px; color: #a1a1a6;")
        main.addWidget(self.log_box)

        # Bottom bar
        bottom = QHBoxLayout()
        self.status_label = QLabel("Add video(s) or subtitle file(s) to begin.")
        self.status_label.setStyleSheet("color: #a1a1a6; font-size: 13px;")
        bottom.addWidget(self.status_label)
        bottom.addStretch()

        self.btn_stop = QPushButton("🛑 Stop")
        self.btn_stop.setStyleSheet("background-color: #ff3b30; color: white;")
        self.btn_stop.setCursor(Qt.PointingHandCursor)
        self.btn_stop.clicked.connect(self.stop_censoring)
        self.btn_stop.hide()
        bottom.addWidget(self.btn_stop)

        self.btn_close = QPushButton("Close")
        self.btn_close.clicked.connect(self.reject)
        bottom.addWidget(self.btn_close)

        self.btn_censor = QPushButton("🚫 Censor Subtitles")
        self.btn_censor.setStyleSheet("background-color: #ff375f; color: white; font-size: 14px; font-weight: bold; padding: 12px 24px;")
        self.btn_censor.setCursor(Qt.PointingHandCursor)
        self.btn_censor.clicked.connect(self.start_censoring)
        bottom.addWidget(self.btn_censor)
        main.addLayout(bottom)

    # ------------------------------------------------------------------ data
    def all_presets(self):
        return subtitle_censor.all_censor_presets()

    def populate_preset_combo(self):
        self.preset_combo.blockSignals(True)
        self.preset_combo.clear()
        self.preset_combo.addItem("Select Preset...")
        for name in self.all_presets().keys():
            self.preset_combo.addItem(name)
        self.preset_combo.blockSignals(False)

    def load_preset_into_table(self, name):
        presets = self.all_presets()
        if name not in presets:
            return
        self.mappings = [dict(m) for m in presets[name]]
        self.refresh_map_table()
        is_builtin = name in subtitle_censor.DEFAULT_CENSOR_PRESETS
        self.btn_del_preset.setEnabled(not is_builtin)

    def refresh_map_table(self):
        self.map_table.blockSignals(True)
        self.map_table.setRowCount(0)
        for m in self.mappings:
            row = self.map_table.rowCount()
            self.map_table.insertRow(row)
            self.map_table.setItem(row, 0, QTableWidgetItem(m.get("word", "")))
            self.map_table.setItem(row, 1, QTableWidgetItem(m.get("replace", "")))
        self.map_table.blockSignals(False)

    # ---------------------------------------------------------- preset slots
    def on_preset_changed(self, name):
        if not name or name == "Select Preset...":
            return
        self.load_preset_into_table(name)
        self.active_preset = name

    def on_map_cell_changed(self, row, col):
        if row < 0 or row >= len(self.mappings):
            return
        text = ""
        item = self.map_table.item(row, col)
        if item:
            text = item.text().strip()
        key = "word" if col == 0 else "replace"
        self.mappings[row][key] = text

    def save_preset(self):
        valid = [dict(m) for m in self.mappings if (m.get("word") or "").strip()]
        if not valid:
            QMessageBox.warning(self, "Empty", "Add at least one censor rule before saving a preset.")
            return
        name, ok = QInputDialog.getText(self, "Save Censor Preset", "Name this censor preset:")
        if not (ok and name.strip()):
            return
        name = name.strip()
        if name == "Select Preset..." or name in subtitle_censor.DEFAULT_CENSOR_PRESETS:
            QMessageBox.warning(self, "Reserved Name", f"'{name}' is a reserved preset name. Choose a different name.")
            return
        if name in self.custom_presets:
            reply = QMessageBox.question(self, "Overwrite Preset", f"Preset '{name}' already exists. Overwrite it?", QMessageBox.Yes | QMessageBox.No)
            if reply != QMessageBox.Yes:
                return
        self.custom_presets[name] = valid
        subtitle_censor.save_censor_presets(self.custom_presets)
        self.populate_preset_combo()
        self.preset_combo.setCurrentText(name)
        self.active_preset = name
        self.btn_del_preset.setEnabled(True)
        QMessageBox.information(self, "Saved", f"Preset '{name}' saved successfully.")

    def delete_preset(self):
        name = self.preset_combo.currentText()
        if name in subtitle_censor.DEFAULT_CENSOR_PRESETS:
            QMessageBox.warning(self, "Protected", "Built-in presets cannot be deleted.")
            return
        if name not in self.custom_presets:
            return
        reply = QMessageBox.question(self, "Delete Preset", f"Delete preset '{name}'?", QMessageBox.Yes | QMessageBox.No)
        if reply == QMessageBox.Yes:
            del self.custom_presets[name]
            subtitle_censor.save_censor_presets(self.custom_presets)
            self.populate_preset_combo()
            self.preset_combo.setCurrentText("Select Preset...")
            self.mappings = []
            self.refresh_map_table()
            self.active_preset = ""
            self.btn_del_preset.setEnabled(False)

    # ---------------------------------------------------------- mapping slots
    def add_mapping_row(self):
        word = self.word_input.text().strip()
        repl = self.censor_input.text().strip()
        if not word:
            QMessageBox.warning(self, "Missing Word", "Enter the original word first.")
            return
        if any((m.get("word") or "").strip().lower() == word.lower() for m in self.mappings):
            QMessageBox.information(self, "Duplicate Rule", f"A rule for '{word}' already exists.")
            return
        if not repl:
            repl = subtitle_censor.suggest_censor(word)
        self.mappings.append({"word": word, "replace": repl})
        self.refresh_map_table()
        self.word_input.clear()
        self.censor_input.clear()
        self.word_input.setFocus()

    def auto_fill(self):
        changed = False
        for m in self.mappings:
            if not m.get("replace"):
                m["replace"] = subtitle_censor.suggest_censor(m.get("word", ""))
                changed = True
        if changed:
            self.refresh_map_table()
        else:
            QMessageBox.information(self, "Auto-Fill", "All rules already have a censored form.")

    def remove_selected_row(self):
        rows = sorted({i.row() for i in self.map_table.selectedIndexes()}, reverse=True)
        if not rows:
            QMessageBox.information(self, "Nothing Selected", "Select a rule row to remove.")
            return
        for r in rows:
            if 0 <= r < len(self.mappings):
                self.mappings.pop(r)
        self.refresh_map_table()

    # ---------------------------------------------------------- file handling
    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event):
        if self.worker_thread and self.worker_thread.isRunning():
            return
        files = []
        for url in event.mimeData().urls():
            p = url.toLocalFile()
            if os.path.isfile(p):
                ext = os.path.splitext(p)[1].lower()
                if ext in VIDEO_EXTS or ext in SUB_EXTS:
                    files.append(p)
            elif os.path.isdir(p):
                for root, _, fs in os.walk(p):
                    for f in fs:
                        ext = os.path.splitext(f)[1].lower()
                        if ext in VIDEO_EXTS or ext in SUB_EXTS:
                            files.append(os.path.join(root, f))
        if files:
            self.add_files(files)

    def browse_videos(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Select Video File(s)", "",
            "Video Files (*.mp4 *.mkv *.avi *.mov *.wmv *.ts *.m4v *.webm)")
        if paths:
            self.add_files(paths)

    def browse_subs(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Select Subtitle File(s)", "",
            "Subtitle Files (*.srt *.vtt *.ass *.ssa)")
        if paths:
            self.add_files(paths)

    def add_files(self, paths):
        for p in paths:
            ext = os.path.splitext(p)[1].lower()
            if ext in SUB_EXTS:
                kind = "subtitle"
            elif ext in VIDEO_EXTS:
                kind = "video"
            else:
                continue
            if not any(item["path"] == p for item in self.files_list):
                self.files_list.append({"path": p, "kind": kind, "status": "Ready", "output": ""})
        self.refresh_file_table()

    def clear_files(self):
        self.files_list.clear()
        self.refresh_file_table()

    def refresh_file_table(self):
        self.file_table.setRowCount(0)
        for row, item in enumerate(self.files_list):
            self.file_table.insertRow(row)
            self.file_table.setItem(row, 0, QTableWidgetItem(os.path.basename(item["path"])))
            self.file_table.setItem(row, 1, QTableWidgetItem(
                "Embedded Sub (from video)" if item["kind"] == "video" else "External Subtitle"))
            status = QTableWidgetItem(item.get("status", "Ready"))
            if item.get("status") == "Done":
                status.setForeground(Qt.green)
            elif item.get("status") == "Failed":
                status.setForeground(Qt.red)
            self.file_table.setItem(row, 2, status)
            self.file_table.setItem(row, 3, QTableWidgetItem(item.get("output", "")))
        self.status_label.setText(f"{len(self.files_list)} file(s) loaded.")

    def browse_out_dir(self):
        d = QFileDialog.getExistingDirectory(self, "Select Output Folder",
                                             self.out_dir_input.text() or os.path.expanduser("~"))
        if d:
            self.out_dir_input.setText(d)

    # ---------------------------------------------------------- processing
    def start_censoring(self):
        if self.worker_thread and self.worker_thread.isRunning():
            QMessageBox.warning(self, "Busy", "Censoring is already in progress.")
            return
        if not self.files_list:
            QMessageBox.information(self, "No Files", "Add at least one video or subtitle file.")
            return
        valid = [dict(m) for m in self.mappings if (m.get("word") or "").strip()]
        if not valid:
            QMessageBox.warning(self, "No Rules", "Add at least one censor word rule.")
            return

        self.btn_censor.setEnabled(False)
        self.btn_censor.setText("⏳ Censoring...")
        self.btn_add_video.setEnabled(False)
        self.btn_add_sub.setEnabled(False)
        self.btn_clear.setEnabled(False)
        self.map_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.progress_bar.setValue(0)
        self.log_box.clear()

        settings = {
            "format": self.fmt_combo.currentText().split()[0].lower(),
            "output_dir": self.out_dir_input.text().strip(),
            "embed": self.chk_embed.isChecked(),
        }

        self.worker_thread = SubtitleCensorThread(self.files_list, valid, settings)
        self.worker_thread.progress.connect(self.progress_bar.setValue)
        self.worker_thread.log_text.connect(self.log_box.append)
        self.worker_thread.file_finished.connect(self.on_file_finished)
        self.worker_thread.all_finished.connect(self.on_all_finished)
        self.btn_stop.setEnabled(True)
        self.btn_stop.show()
        self.worker_thread.start()

    def stop_censoring(self):
        if self.worker_thread and self.worker_thread.isRunning():
            self.btn_stop.setEnabled(False)
            self.log_box.append("Stopping subtitle censoring...")
            self.worker_thread.stop()

    def done(self, result):
        if self.worker_thread and self.worker_thread.isRunning():
            self.worker_thread.stop()
            self.worker_thread.wait(5000)
        super().done(result)

    def on_file_finished(self, path, success, output):
        for item in self.files_list:
            if item["path"] == path:
                item["status"] = "Done" if success else "Failed"
                item["output"] = output
                break
        self.refresh_file_table()

    def on_all_finished(self, count):
        self.btn_stop.hide()
        self.btn_censor.setEnabled(True)
        self.btn_censor.setText("🚫 Censor Subtitles")
        self.btn_add_video.setEnabled(True)
        self.btn_add_sub.setEnabled(True)
        self.btn_clear.setEnabled(True)
        self.map_table.setEditTriggers(QAbstractItemView.DoubleClicked | QAbstractItemView.EditKeyPressed)
        if count > 0:
            self.progress_bar.setValue(100)
        QMessageBox.information(
            self,
            "Complete",
            f"Censoring complete!\nSuccessfully processed {count} of {len(self.files_list)} file(s).",
        )
