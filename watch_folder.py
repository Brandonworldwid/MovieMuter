"""
Background Watch Folder Automation for MovieMuter Pro (v3.2.0).

Monitors a user-configured directory for newly added video files, waits until
each file's size has been completely stable (safe for active downloads/copies),
skips already-cleaned movies ([MovieMuterID-...] and Clean Movies/), and emits
a Qt signal to enqueue/process the file automatically.
"""

import os
import engine_shared

try:
    from PyQt5.QtCore import QThread, pyqtSignal
except Exception:
    QThread = object
    pyqtSignal = None


VIDEO_EXTS = (".mp4", ".mkv", ".avi", ".mov", ".wmv", ".ts")
IGNORE_EXTS = (".part", ".crdownload", ".tmp", ".download", ".!qb")


def is_watchable_video(file_path):
    """Return True if file_path is a completed video file not already cleaned by MovieMuter."""
    if not file_path or not os.path.isfile(file_path):
        return False
    low = file_path.lower()
    if any(low.endswith(ext) for ext in IGNORE_EXTS):
        return False
    if not low.endswith(VIDEO_EXTS):
        return False
    if engine_shared.is_already_cleaned_filename(file_path):
        return False
    return True


if pyqtSignal is not None:
    class WatchFolderThread(QThread):
        """Polls watch_dir every poll_interval_sec; emits new_file_ready once file size is stable."""
        new_file_ready = pyqtSignal(str)
        status_changed = pyqtSignal(str)

        def __init__(self, watch_dir, poll_interval_sec=5.0, stable_checks=3, min_bytes=1024 * 1024, parent=None):
            super().__init__(parent)
            self.watch_dir = watch_dir
            self.poll_interval_sec = max(1.0, float(poll_interval_sec))
            self.stable_checks = max(1, int(stable_checks))
            self.min_bytes = int(min_bytes)
            self._seen_dispatched = set()
            self._pending = {}  # path -> (last_size, stable_count)

        def _scan_existing_baseline(self):
            """Record files already present at startup so only newly arriving movies auto-trigger."""
            if not self.watch_dir or not os.path.isdir(self.watch_dir):
                return
            try:
                for fn in os.listdir(self.watch_dir):
                    full = os.path.join(self.watch_dir, fn)
                    if is_watchable_video(full):
                        self._seen_dispatched.add(os.path.normcase(os.path.abspath(full)))
            except Exception:
                pass

        def run(self):
            if not self.watch_dir or not os.path.isdir(self.watch_dir):
                self.status_changed.emit("Watch folder missing")
                return

            self._scan_existing_baseline()
            self.status_changed.emit(f"Watching: {os.path.basename(self.watch_dir) or self.watch_dir}")

            # Interruptible sleep in 250ms ticks
            ticks = max(1, int(self.poll_interval_sec * 4))
            while not self.isInterruptionRequested():
                for _ in range(ticks):
                    if self.isInterruptionRequested():
                        return
                    self.msleep(250)

                if not os.path.isdir(self.watch_dir):
                    continue

                current_candidates = set()
                try:
                    for fn in os.listdir(self.watch_dir):
                        full = os.path.join(self.watch_dir, fn)
                        if not is_watchable_video(full):
                            continue
                        norm = os.path.normcase(os.path.abspath(full))
                        if norm in self._seen_dispatched:
                            continue
                        current_candidates.add(norm)
                        try:
                            sz = os.path.getsize(full)
                        except OSError:
                            continue
                        if sz < self.min_bytes:
                            continue
                        prev = self._pending.get(norm)
                        if prev and prev[0] == sz:
                            cnt = prev[1] + 1
                            if cnt >= self.stable_checks:
                                self._pending.pop(norm, None)
                                self._seen_dispatched.add(norm)
                                self.new_file_ready.emit(full)
                            else:
                                self._pending[norm] = (sz, cnt)
                        else:
                            self._pending[norm] = (sz, 1)
                except Exception:
                    continue

                # Prune deleted/moved pending entries
                for gone in list(self._pending.keys()):
                    if gone not in current_candidates:
                        self._pending.pop(gone, None)
