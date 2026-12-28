"""MovieMuter Pro v4.0 desktop & server entrypoint (pywebview + FastAPI)."""

import argparse
import faulthandler
import os
import secrets
import socket
import sys
import threading
import time
import urllib.request

import uvicorn

import engine_shared
from backend.api import create_app
from backend.native_bridge import NativeBridge


def _enable_crash_log() -> None:
    try:
        log_path = os.path.join(engine_shared.get_logs_dir(), "crash.log")
        fh = open(log_path, "a", encoding="utf-8", errors="replace")  # audit: ignore[PRF003] process-lifetime crash log
        faulthandler.enable(file=fh, all_threads=True)
    except (OSError, RuntimeError):
        pass
    # Under pythonw.exe / PyInstaller console=False, stdout & stderr can be None,
    # which crashes libraries that call .write() or .isatty().
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w", encoding="utf-8")  # audit: ignore[PRF003] process-lifetime devnull stream
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w", encoding="utf-8")  # audit: ignore[PRF003] process-lifetime devnull stream


def _resolve_frontend_dist() -> str:
    if getattr(sys, "frozen", False):
        candidates = [
            os.path.join(getattr(sys, "_MEIPASS", ""), "frontend", "dist"),
            os.path.join(os.path.dirname(sys.executable), "_internal", "frontend", "dist"),
            os.path.join(os.path.dirname(sys.executable), "frontend", "dist"),
        ]
    else:
        candidates = [
            os.path.join(os.path.dirname(os.path.abspath(__file__)), "frontend", "dist"),
        ]
    for c in candidates:
        if c and os.path.isfile(os.path.join(c, "index.html")):
            return c
    return candidates[0]


def _pick_free_port(host: str = "127.0.0.1") -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return int(s.getsockname()[1])


def _wait_for_server(url: str, token: str, timeout_sec: float = 12.0) -> bool:
    deadline = time.time() + timeout_sec
    while time.time() < deadline:
        try:
            req = urllib.request.Request(f"{url}/api/health", headers={"X-MM-Token": token})
            with urllib.request.urlopen(req, timeout=1.5) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            time.sleep(0.08)
    return False


def run_desktop() -> int:
    _enable_crash_log()
    token = secrets.token_urlsafe(32)
    dist_dir = _resolve_frontend_dist()
    app = create_app(frontend_dist=dist_dir, auth_token=token)
    port = _pick_free_port("127.0.0.1")
    url = f"http://127.0.0.1:{port}"

    config = uvicorn.Config(
        app,
        host="127.0.0.1",
        port=port,
        log_config=None,
        access_log=False,
    )
    server = uvicorn.Server(config)
    srv_thread = threading.Thread(target=server.run, daemon=True)
    srv_thread.start()

    if not _wait_for_server(url, token):
        print("ERROR: MovieMuter local backend failed to start.", file=sys.stderr, flush=True)
        server.should_exit = True
        return 1

    import webview

    bridge = NativeBridge(auth_token=token)
    window = webview.create_window(
        "MovieMuter Pro",
        url=url,
        js_api=bridge,
        width=1360,
        height=860,
        min_size=(1024, 680),
        background_color="#0c0d11",
    )
    bridge.attach_window(window)

    def _on_closing() -> None:
        engine_shared.stop_active_process()
        server.should_exit = True

    window.events.closing += _on_closing
    webview.start(gui="edgechromium", debug=False)
    engine_shared.stop_active_process()
    server.should_exit = True
    srv_thread.join(timeout=3.0)
    return 0


def run_server(host: str, port: int, token: str) -> int:
    _enable_crash_log()
    dist_dir = _resolve_frontend_dist()
    app = create_app(frontend_dist=dist_dir, auth_token=token)
    print(f"MovieMuter Pro server listening on http://{host}:{port}", flush=True)
    print(f"Session token: {token}", flush=True)
    is_tty = bool(sys.stderr is not None and hasattr(sys.stderr, "isatty") and sys.stderr.isatty())
    uvicorn.run(app, host=host, port=port, log_config=None if not is_tty else uvicorn.config.LOGGING_CONFIG, access_log=is_tty)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="MovieMuter Pro v4.0")
    parser.add_argument("--server", action="store_true", help="Run headless web server without desktop window")
    parser.add_argument("--host", default="127.0.0.1", help="Bind address for --server mode")
    parser.add_argument("--port", type=int, default=8765, help="Port for --server mode")
    parser.add_argument("--token", default="", help="Optional fixed token for --server mode")
    args = parser.parse_args()

    if args.server:
        tok = args.token or secrets.token_urlsafe(24)
        return run_server(args.host, args.port, tok)
    return run_desktop()


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        import traceback
        try:
            lp = os.path.join(engine_shared.get_logs_dir(), "crash.log")
            with open(lp, "a", encoding="utf-8", errors="replace") as f:
                f.write(f"\n=== Fatal Startup Error ({time.strftime('%Y-%m-%d %H:%M:%S')}) ===\n")
                traceback.print_exc(file=f)
        except OSError:
            pass
        sys.exit(1)
