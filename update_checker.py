import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.parse
import urllib.request

import engine_shared

from PyQt5.QtWidgets import (
    QApplication, QDialog, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QProgressBar, QScrollArea,
    QWidget, QFrame,
)
from PyQt5.QtCore import Qt, QThread, pyqtSignal

GITHUB_RELEASE_API_URL = "https://api.github.com/repos/Brandonworldwid/MovieMuter/releases/latest"
GITHUB_RELEASES_PAGE_URL = "https://github.com/Brandonworldwid/MovieMuter/releases/latest"
GITHUB_RAW_VERSION_URL = "https://raw.githubusercontent.com/Brandonworldwid/MovieMuter/main/version.json"
ALLOWED_UPDATE_HOSTS = {
    "github.com",
    "api.github.com",
    "raw.githubusercontent.com",
    "objects.githubusercontent.com",
    "release-assets.githubusercontent.com",
}


def get_installed_version():
    """Read the version next to the running app (UTF-8 safe)."""
    try:
        if getattr(sys, "frozen", False):
            candidates = [
                os.path.join(os.path.dirname(sys.executable), "version.json"),
                os.path.join(getattr(sys, "_MEIPASS", ""), "version.json"),
            ]
        else:
            candidates = []
        candidates.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "version.json"))
        for vfile in candidates:
            if vfile and os.path.isfile(vfile):
                with open(vfile, "r", encoding="utf-8") as f:
                    v = str(json.load(f).get("version", "")).strip()
                if v:
                    return v
    except Exception:
        pass
    return "0.0"


CURRENT_VERSION = get_installed_version()

# ─── Shared dark stylesheet ────────────────────────────────────────────────────
_DARK = """
    QDialog, QWidget {
        background-color: #121214;
        color: #f5f5f7;
        font-family: -apple-system, 'Segoe UI', Roboto, sans-serif;
    }
    QLabel { color: #f5f5f7; background-color: transparent; }
    QPushButton {
        background-color: #0a84ff;
        color: #ffffff;
        border-radius: 8px;
        padding: 10px 22px;
        font-weight: bold;
        font-size: 13px;
        border: none;
        min-width: 75px;
        min-height: 28px;
    }
    QPushButton:hover { background-color: #0070e0; }
    QPushButton:disabled { background-color: #2c2c2e; color: #636366; }
    QPushButton#CancelBtn { background-color: #2c2c2e; color: #f5f5f7; }
    QPushButton#CancelBtn:hover { background-color: #3a3a3c; }
    QProgressBar {
        border: 1px solid #2c2c2e;
        background-color: #1c1c1e;
        border-radius: 7px;
        text-align: center;
        color: #f5f5f7;
        font-size: 12px;
        min-height: 18px;
    }
    QProgressBar::chunk { background-color: #0a84ff; border-radius: 6px; }
    QScrollArea { border: none; background-color: transparent; }
    QFrame#Divider { background-color: #2c2c2e; max-height: 1px; }
"""


# ─── Version comparison (SemVer-safe, trailing-zero normalized, pre-release aware) ─
_VER_RE = re.compile(r"^\s*v?(\d+(?:\.\d+)*)(?:-([0-9A-Za-z.\-]+))?(?:\+.*)?\s*$")


def _parse_version(v):
    if v is None:
        return None
    m = _VER_RE.match(str(v))
    if not m:
        return None
    nums = [int(x) for x in m.group(1).split(".")]
    pre_raw = m.group(2)
    if pre_raw:
        # Pre-release tokens sort before final release (is_final = 0 vs 1)
        pre_parts = []
        for tok in re.split(r"[.\-]", pre_raw.lower()):
            if tok.isdigit():
                pre_parts.append((0, int(tok), ""))
            else:
                # Split alpha+num like "rc1" -> ("rc", 1)
                am = re.match(r"^([a-z]+)(\d+)$", tok)
                if am:
                    pre_parts.append((1, 0, am.group(1)))
                    pre_parts.append((0, int(am.group(2)), ""))
                else:
                    pre_parts.append((1, 0, tok))
        return nums, 0, tuple(pre_parts)
    return nums, 1, ()


def is_newer_version(latest, current):
    """Compare two version strings accurately.

    - Normalizes trailing zeros so '3.0.0' == '3.0' (prevents infinite update loops).
    - Pre-releases sort below final releases ('3.0.0-rc1' < '3.0.0').
    - Returns False safely on None or unparseable inputs.
    """
    p_lat = _parse_version(latest)
    p_cur = _parse_version(current)
    if p_lat is None or p_cur is None:
        return False

    lat_nums, lat_final, lat_pre = p_lat
    cur_nums, cur_final, cur_pre = p_cur
    max_len = max(len(lat_nums), len(cur_nums))
    lat_pad = tuple(lat_nums + [0] * (max_len - len(lat_nums)))
    cur_pad = tuple(cur_nums + [0] * (max_len - len(cur_nums)))

    if lat_pad != cur_pad:
        return lat_pad > cur_pad
    if lat_final != cur_final:
        return lat_final > cur_final
    return lat_pre > cur_pre


def _validate_download_url(url):
    try:
        parsed = urllib.parse.urlparse(url)
        return parsed.scheme == "https" and (parsed.hostname or "").lower() in ALLOWED_UPDATE_HOSTS
    except Exception:
        return False


def _fetch_github_release_manifest():
    """Check GitHub Releases API first (auto-discovers latest tag, Setup.exe, and SHA256SUMS.txt)."""
    req = urllib.request.Request(
        GITHUB_RELEASE_API_URL,
        headers={
            "User-Agent": f"MovieMuter/{CURRENT_VERSION}",
            "Accept": "application/vnd.github+json",
        },
    )
    with urllib.request.urlopen(req, timeout=6) as resp:
        rel = json.loads(resp.read().decode("utf-8"))
    if not isinstance(rel, dict):
        return None
    tag = str(rel.get("tag_name") or "").strip().lstrip("vV")
    if not tag:
        return None

    exe_url = ""
    sha256_url = ""
    for asset in rel.get("assets") or []:
        name = str(asset.get("name") or "").lower()
        dl = str(asset.get("browser_download_url") or "")
        if name.endswith(".exe") and "setup" in name and not exe_url:
            exe_url = dl
        elif "sha256" in name and name.endswith(".txt") and not sha256_url:
            sha256_url = dl

    expected_sha = ""
    if sha256_url and _validate_download_url(sha256_url):
        try:
            sreq = urllib.request.Request(sha256_url, headers={"User-Agent": f"MovieMuter/{CURRENT_VERSION}"})
            with urllib.request.urlopen(sreq, timeout=5) as sresp:
                text = sresp.read().decode("utf-8", errors="replace")
            for line in text.splitlines():
                m = re.match(r"^\s*([0-9a-fA-F]{64})\b", line)
                if m and ("moviemuter" in line.lower() or len(text.splitlines()) == 1):
                    expected_sha = m.group(1).lower()
                    break
        except Exception:
            pass

    body = str(rel.get("body") or "").strip()
    return {
        "version": tag,
        "release_date": str(rel.get("published_at") or "")[:10],
        "notes": body[:800] if body else f"MovieMuter v{tag} release on GitHub",
        "download_url": exe_url,
        "release_url": str(rel.get("html_url") or GITHUB_RELEASES_PAGE_URL),
        "sha256": expected_sha,
        "source": "github",
    }


# ─── Async version check thread ───────────────────────────────────────────────
class UpdateCheckThread(QThread):
    result_ready = pyqtSignal(object, str)  # (data_dict_or_None, error_str)

    def run(self):
        gh_err = ""
        try:
            gh_data = _fetch_github_release_manifest()
            if gh_data and gh_data.get("version"):
                self.result_ready.emit(gh_data, "")
                return
        except Exception as exc:
            gh_err = str(exc)

        # Fallback to version.json on GitHub main branch (metadata only; opens Releases page)
        try:
            req = urllib.request.Request(
                GITHUB_RAW_VERSION_URL,
                headers={"User-Agent": f"MovieMuter/{CURRENT_VERSION}"},
            )
            with urllib.request.urlopen(req, timeout=8) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            if not isinstance(data, dict):
                raise ValueError("Invalid version manifest format")
            data.setdefault("release_url", GITHUB_RELEASES_PAGE_URL)
            self.result_ready.emit(data, "")
        except Exception as exc:
            self.result_ready.emit(None, gh_err or str(exc))


# ─── Download thread ──────────────────────────────────────────────────────────
class DownloadThread(QThread):
    progress = pyqtSignal(int)   # 0..100, or -1 for indeterminate (no Content-Length)
    download_finished = pyqtSignal(str)
    error    = pyqtSignal(str)

    def __init__(self, url, dest_path, expected_sha256=None):
        super().__init__()
        self.url             = url
        self.dest_path       = dest_path
        self.expected_sha256 = (expected_sha256 or "").strip().lower() or None
        self.is_cancelled    = False

    def run(self):
        try:
            if not _validate_download_url(self.url):
                raise ValueError("Update URL host is not in the trusted allowlist.")

            req = urllib.request.Request(
                self.url,
                headers={"User-Agent": f"MovieMuter/{CURRENT_VERSION}"},
            )
            hasher = hashlib.sha256()
            with urllib.request.urlopen(req, timeout=30) as resp:
                final_url = resp.geturl()
                if final_url and not _validate_download_url(final_url):
                    raise ValueError("Update download redirected to an untrusted host; aborted.")
                ctype = (resp.headers.get("Content-Type") or "").lower()
                if "text/html" in ctype:
                    raise RuntimeError("Update server returned an HTML page instead of an installer.")

                total = int(resp.headers.get("Content-Length") or 0)
                if total <= 0:
                    self.progress.emit(-1)

                downloaded = 0
                last_pct = -1
                with open(self.dest_path, "wb") as f:
                    while True:
                        if self.is_cancelled or self.isInterruptionRequested():
                            raise RuntimeError("Download cancelled by user")
                        chunk = resp.read(65536)
                        if not chunk:
                            break
                        f.write(chunk)
                        hasher.update(chunk)
                        downloaded += len(chunk)
                        if total > 0:
                            pct = min(100, int(downloaded * 100 / total))
                            if pct != last_pct:
                                last_pct = pct
                                self.progress.emit(pct)

                if total > 0 and downloaded != total:
                    raise RuntimeError(f"Incomplete download ({downloaded} of {total} bytes).")

            # Basic binary & integrity checks before ever executing the installer
            if not os.path.exists(self.dest_path) or os.path.getsize(self.dest_path) <= 100_000:
                raise RuntimeError("Downloaded file is incomplete or corrupted.")

            with open(self.dest_path, "rb") as f:
                magic = f.read(2)
            if magic != b"MZ":
                raise RuntimeError("Downloaded file is not a valid Windows executable (missing MZ header).")

            if self.expected_sha256:
                actual = hasher.hexdigest().lower()
                if actual != self.expected_sha256:
                    raise RuntimeError("Installer SHA-256 checksum mismatch! Installation aborted for safety.")

            self.download_finished.emit(self.dest_path)
        except Exception as exc:
            try:
                if os.path.exists(self.dest_path):
                    os.remove(self.dest_path)
            except Exception:
                pass
            self.error.emit(str(exc))


# ─── Dialog: update available ──────────────────────────────────────────────────
class UpdateAvailableDialog(QDialog):
    def __init__(self, latest_version, notes, improvements, bug_fixes=None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Update Available")
        self.setMinimumWidth(500)
        self.setStyleSheet(_DARK)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(28, 24, 28, 22)
        lay.setSpacing(14)

        title = QLabel(f"🆕  New Update Available — v{latest_version}")
        title.setTextFormat(Qt.PlainText)
        title.setStyleSheet("font-size: 17px; font-weight: bold; color: #32d74b;")
        lay.addWidget(title)

        div = QFrame(); div.setObjectName("Divider"); div.setFixedHeight(1)
        lay.addWidget(div)

        if notes:
            nl = QLabel(str(notes))
            nl.setTextFormat(Qt.PlainText)
            nl.setStyleSheet("color: #a1a1a6; font-size: 13px; font-style: italic;")
            nl.setWordWrap(True)
            lay.addWidget(nl)

        items = list(improvements or []) + [f"Fix: {b}" for b in (bug_fixes or [])]
        if items:
            wn = QLabel("What's New:")
            wn.setStyleSheet("font-size: 13px; font-weight: bold; color: #f5f5f7;")
            lay.addWidget(wn)

            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setMaximumHeight(200)
            inner = QWidget()
            il = QVBoxLayout(inner)
            il.setSpacing(6); il.setContentsMargins(4, 4, 4, 4)
            for imp in items:
                row = QLabel(f"  •  {imp}")
                row.setTextFormat(Qt.PlainText)
                row.setStyleSheet("color: #e0e0e0; font-size: 13px;")
                row.setWordWrap(True)
                il.addWidget(row)
            il.addStretch()
            scroll.setWidget(inner)
            lay.addWidget(scroll)

        q = QLabel("Would you like to download and install it now?")
        q.setStyleSheet("color: #f5f5f7; font-size: 13px;")
        lay.addWidget(q)

        bl = QHBoxLayout(); bl.addStretch()
        no = QPushButton("No"); no.setObjectName("CancelBtn"); no.clicked.connect(self.reject)
        yes = QPushButton("Yes — Update Now")
        yes.setStyleSheet("background-color: #30d158; color: #000000;")
        yes.clicked.connect(self.accept)
        bl.addWidget(no); bl.addWidget(yes)
        lay.addLayout(bl)


# ─── Dialog: download progress ────────────────────────────────────────────────
class DownloadProgressDialog(QDialog):
    cancel_requested = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("MovieMuter Updater")
        self.setFixedSize(430, 165)
        self.setWindowFlags(Qt.Dialog | Qt.CustomizeWindowHint | Qt.WindowTitleHint)
        self.setStyleSheet(_DARK)
        self._cancelled = False

        lay = QVBoxLayout(self)
        lay.setContentsMargins(24, 22, 24, 20); lay.setSpacing(14)

        self.status_lbl = QLabel("Downloading MovieMuter update...")
        self.status_lbl.setStyleSheet("font-size: 14px; font-weight: bold; color: #f5f5f7;")
        lay.addWidget(self.status_lbl)

        self.bar = QProgressBar(); self.bar.setRange(0, 100); self.bar.setValue(0)
        lay.addWidget(self.bar)

        self.pct_lbl = QLabel("0%")
        self.pct_lbl.setStyleSheet("color: #a1a1a6; font-size: 12px;")
        self.pct_lbl.setAlignment(Qt.AlignCenter)
        lay.addWidget(self.pct_lbl)

        bl = QHBoxLayout(); bl.addStretch()
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.setObjectName("CancelBtn")
        self.cancel_btn.clicked.connect(self._on_cancel)
        bl.addWidget(self.cancel_btn); lay.addLayout(bl)

    def set_progress(self, value):
        if value < 0:
            self.bar.setRange(0, 0)
            self.pct_lbl.setText("Downloading...")
        else:
            if self.bar.maximum() == 0:
                self.bar.setRange(0, 100)
            self.bar.setValue(value)
            self.pct_lbl.setText(f"{value}%")

    def _on_cancel(self):
        self._cancelled = True
        self.cancel_btn.setEnabled(False)
        self.status_lbl.setText("Cancelling...")
        self.cancel_requested.emit()

    def reject(self):
        self._on_cancel()
        super().reject()

    @property
    def was_cancelled(self):
        return self._cancelled


# ─── Dialog: simple info / error ─────────────────────────────────────────────
class InfoDialog(QDialog):
    def __init__(self, title, message, is_error=False, parent=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setMinimumWidth(360)
        self.setStyleSheet(_DARK)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(24, 20, 24, 18); lay.setSpacing(14)

        icon = "❌" if is_error else "ℹ️"
        lbl = QLabel(f"{icon}  {message}")
        lbl.setTextFormat(Qt.PlainText)  # Never parse <urlopen error ...> as HTML!
        lbl.setStyleSheet("font-size: 13px; color: #f5f5f7;")
        lbl.setWordWrap(True)
        lay.addWidget(lbl)

        bl = QHBoxLayout(); bl.addStretch()
        ok = QPushButton("OK"); ok.clicked.connect(self.accept)
        bl.addWidget(ok); lay.addLayout(bl)


# ─── Public API ───────────────────────────────────────────────────────────────
_active_check_threads = []


def check_for_update(parent_widget=None, silent_if_latest=False):
    """Non-blocking update check on a background QThread so the GUI never freezes."""
    thread = UpdateCheckThread(parent_widget)
    _active_check_threads.append(thread)

    def _cleanup_thread():
        if thread in _active_check_threads:
            _active_check_threads.remove(thread)
        thread.deleteLater()

    def _on_result(data, err):
        if err or data is None:
            if parent_widget and not silent_if_latest:
                InfoDialog(
                    "Update Check Failed",
                    f"Could not check for updates:\n{err}",
                    is_error=True,
                    parent=parent_widget,
                ).exec_()
            return

        latest = data.get("version", CURRENT_VERSION)
        if is_newer_version(latest, CURRENT_VERSION):
            if parent_widget:
                dlg = UpdateAvailableDialog(
                    latest,
                    data.get("notes", ""),
                    data.get("improvements", []),
                    bug_fixes=data.get("bug_fixes", []),
                    parent=parent_widget,
                )
                if dlg.exec_() == QDialog.Accepted:
                    dl_url = str(data.get("download_url") or "").strip()
                    if dl_url and _validate_download_url(dl_url):
                        start_download(parent_widget, url=dl_url, expected_sha256=data.get("sha256"))
                    else:
                        import webbrowser
                        rel_url = str(data.get("release_url") or GITHUB_RELEASES_PAGE_URL)
                        if _validate_download_url(rel_url):
                            webbrowser.open(rel_url)
                        else:
                            webbrowser.open(GITHUB_RELEASES_PAGE_URL)
        else:
            if parent_widget and not silent_if_latest:
                InfoDialog(
                    "Up to Date",
                    f"You are already using the latest version of MovieMuter (v{CURRENT_VERSION})!",
                    parent=parent_widget,
                ).exec_()

    thread.result_ready.connect(_on_result)
    thread.finished.connect(_cleanup_thread)
    thread.start()


def start_download(parent_widget=None, url="", expected_sha256=None):
    dl_dir = tempfile.mkdtemp(prefix="mm_update_")
    installer_path = os.path.join(dl_dir, "MovieMuter_Setup.exe")
    dlg = DownloadProgressDialog(parent_widget)

    dl_thread = DownloadThread(url, installer_path, expected_sha256=expected_sha256)
    if parent_widget is not None:
        parent_widget.download_thread = dl_thread

    def on_cancel():
        dl_thread.is_cancelled = True
        dl_thread.requestInterruption()

    def on_finished(path):
        dlg.accept()
        InfoDialog(
            "Download Complete",
            "The update is ready. The application will now close and launch the installer.",
            parent=parent_widget,
        ).exec_()
        # Stop any active FFmpeg/Whisper subprocess before closing
        engine_shared.stop_active_process()
        try:
            os.startfile(path)
        except Exception:
            subprocess.Popen([path], shell=False, creationflags=engine_shared.SUBPROCESS_FLAGS)
        app = QApplication.instance()
        if app is not None:
            app.quit()

    def on_error(err):
        dlg.close()
        shutil.rmtree(dl_dir, ignore_errors=True)
        if err != "Download cancelled by user":
            InfoDialog(
                "Download Error",
                f"Failed to download the update:\n{err}",
                is_error=True,
                parent=parent_widget,
            ).exec_()

    dlg.cancel_requested.connect(on_cancel)
    dl_thread.progress.connect(dlg.set_progress)
    dl_thread.download_finished.connect(on_finished)
    dl_thread.finished.connect(dl_thread.deleteLater)
    dl_thread.error.connect(on_error)
    dl_thread.start()
    dlg.exec_()
    if dl_thread.isRunning():
        dl_thread.is_cancelled = True
        dl_thread.requestInterruption()
        dl_thread.wait(3000)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    w = QDialog()
    check_for_update(w)
    sys.exit(app.exec_())
