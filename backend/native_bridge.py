"""pywebview JavaScript bridge exposing native OS dialogs and shell actions."""

import os
import subprocess
import webbrowser
from typing import List, Optional

import engine_shared


class NativeBridge:
    """Exposed as `window.pywebview.api` inside the desktop WebView2 shell."""

    def __init__(self, auth_token: str = "") -> None:
        self._window = None
        self._auth_token = auth_token

    def attach_window(self, window) -> None:
        self._window = window

    def get_auth_token(self) -> str:
        return self._auth_token

    def pick_files(
        self,
        title: str = "Select Files",
        file_types: Optional[List[str]] = None,
        allow_multiple: bool = True,
    ) -> List[str]:
        if not self._window:
            return []
        import webview

        ft = tuple(file_types) if file_types else (
            "Video Files (*.mkv;*.mp4;*.avi;*.mov;*.m4v;*.ts;*.wmv)",
            "Subtitle Files (*.srt;*.vtt;*.ass;*.ssa)",
            "Audio Files (*.wav;*.mp3;*.flac;*.m4a)",
            "All Files (*.*)",
        )
        res = self._window.create_file_dialog(
            webview.OPEN_DIALOG,
            allow_multiple=allow_multiple,
            file_types=ft,
        )
        if not res:
            return []
        return [str(p) for p in res] if isinstance(res, (list, tuple)) else [str(res)]

    def pick_folder(self, title: str = "Select Folder") -> str:
        if not self._window:
            return ""
        import webview

        res = self._window.create_file_dialog(webview.FOLDER_DIALOG)
        if not res:
            return ""
        if isinstance(res, (list, tuple)):
            return str(res[0]) if res else ""
        return str(res)

    def pick_save_file(
        self,
        default_name: str = "output.srt",
        file_types: Optional[List[str]] = None,
    ) -> str:
        if not self._window:
            return ""
        import webview

        ft = tuple(file_types) if file_types else ("SubRip (*.srt)", "WebVTT (*.vtt)", "ASS (*.ass)")
        res = self._window.create_file_dialog(
            webview.SAVE_DIALOG,
            save_filename=default_name,
            file_types=ft,
        )
        if not res:
            return ""
        if isinstance(res, (list, tuple)):
            return str(res[0]) if res else ""
        return str(res)

    def reveal_in_explorer(self, path: str) -> bool:
        if not path or not os.path.exists(path):
            return False
        try:
            if os.name == "nt":
                subprocess.Popen(
                    ["explorer", "/select,", os.path.normpath(path)],
                    creationflags=engine_shared.SUBPROCESS_FLAGS,
                )
            else:
                subprocess.Popen(["xdg-open", os.path.dirname(path)])
            return True
        except Exception:
            return False

    def open_path(self, path: str) -> bool:
        if not path or not os.path.exists(path):
            return False
        try:
            if hasattr(os, "startfile"):
                os.startfile(path)
            else:
                subprocess.Popen(["xdg-open", path])
            return True
        except Exception:
            return False

    def open_url(self, url: str) -> bool:
        if not url or not url.lower().startswith(("http://", "https://")):
            return False
        try:
            webbrowser.open(url)
            return True
        except Exception:
            return False
