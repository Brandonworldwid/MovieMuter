"""Thread-safe EventHub & JobManager for MovieMuter Pro v4.0.

Runs blocking media/AI jobs on daemon worker threads, captures structured
engine markers from stdout/stderr, writes live crash-safe logs to
%LOCALAPPDATA%\\MovieMuter\\Logs\\last_session.log, computes accurate ETAs,
and broadcasts real-time events to connected WebSocket clients.
"""

import asyncio
import collections
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from typing import Any, Callable, Dict, List, Optional

import cuda_manager
import dubbing_engine
import engine_shared
import main_muter
import scene_guard_engine
import subtitle_censor
import subtitle_generator
import trailer_engine
import trailer_render
import update_checker
import vocal_separator
import watch_folder


class EventHub:
    """Thread-safe WebSocket pub/sub hub bridged to FastAPI's asyncio loop."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._clients: List[asyncio.Queue] = []
        self._loop: Optional[asyncio.AbstractEventLoop] = None

    def bind_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        with self._lock:
            self._loop = loop

    def subscribe(self) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=500)
        with self._lock:
            self._clients.append(q)
        return q

    def unsubscribe(self, q: asyncio.Queue) -> None:
        with self._lock:
            if q in self._clients:
                self._clients.remove(q)

    def publish(self, event: Dict[str, Any]) -> None:
        with self._lock:
            loop = self._loop
            clients = list(self._clients)
        if not loop or not clients or loop.is_closed():
            return

        def _fanout() -> None:
            for q in clients:
                if q.full():
                    try:
                        q.get_nowait()
                    except asyncio.QueueEmpty:
                        pass
                try:
                    q.put_nowait(event)
                except asyncio.QueueFull:
                    pass

        try:
            loop.call_soon_threadsafe(_fanout)
        except RuntimeError:
            pass


class _StreamTee:
    """Line-buffered stdout/stderr redirector forwarding lines to JobManager."""

    encoding = "utf-8"
    errors = "replace"

    def __init__(self, orig_stream: Any, on_line: Callable[[str], None]) -> None:
        self._orig = orig_stream
        self._on_line = on_line
        self._lock = threading.Lock()
        self._buf = ""

    def isatty(self) -> bool:
        return False

    def write(self, text: str) -> int:
        if not text:
            return 0
        lines: List[str] = []
        with self._lock:
            self._buf += str(text)
            while "\n" in self._buf:
                line, self._buf = self._buf.split("\n", 1)
                stripped = line.rstrip("\r").strip()
                if stripped:
                    lines.append(stripped)
        if self._orig is not None:
            try:
                self._orig.write(text)
            except Exception:
                pass
        for ln in lines:
            self._on_line(ln)
        return len(text)

    def flush(self) -> None:
        rem = ""
        with self._lock:
            if self._buf.strip():
                rem = self._buf.strip()
            self._buf = ""
        if self._orig is not None:
            try:
                self._orig.flush()
            except Exception:
                pass
        if rem:
            self._on_line(rem)


def load_settings_dict() -> Dict[str, Any]:
    from backend.schemas import DEFAULT_SETTINGS

    merged = dict(DEFAULT_SETTINGS)
    path = engine_shared.get_settings_path()
    try:
        if os.path.isfile(path):
            with open(path, "r", encoding="utf-8") as f:
                raw = json.load(f)
            if isinstance(raw, dict):
                merged.update(raw)
    except Exception:
        pass
    return merged


def save_settings_dict(updates: Dict[str, Any]) -> Dict[str, Any]:
    current = load_settings_dict()
    current.update(updates)
    path = engine_shared.get_settings_path()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(current, f, indent=4)
    os.replace(tmp, path)
    return current


def send_discord_async(webhook_url: str, title: str, message: str) -> None:
    url = (webhook_url or "").strip()
    if not url:
        return

    def _send() -> None:
        payload = {
            "content": None,
            "embeds": [{"title": title, "description": message, "color": 691711}],
        }
        try:
            req = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "User-Agent": f"MovieMuter/{update_checker.CURRENT_VERSION}",
                },
            )
            with urllib.request.urlopen(req, timeout=6):
                pass
        except Exception as exc:
            print(f"Failed to send Discord notification: {exc}", flush=True)

    threading.Thread(target=_send, daemon=True).start()


def _mute_is_dup(existing: Dict[str, Any], cand: Dict[str, Any], tol: float = 0.05) -> bool:
    w1 = str(existing.get("word", "")).strip().lower()
    w2 = str(cand.get("word", "")).strip().lower()
    if w1 != w2:
        return False
    return (
        abs(float(existing.get("start", 0.0)) - float(cand.get("start", 0.0))) <= tol
        and abs(float(existing.get("end", 0.0)) - float(cand.get("end", 0.0))) <= tol
    )


def _dedupe_mutes(mutes: List[Dict[str, Any]], tol: float = 0.05) -> List[Dict[str, Any]]:
    ordered = sorted(
        mutes,
        key=lambda m: (float(m.get("start", 0.0)), float(m.get("end", 0.0))),
    )
    kept: List[Dict[str, Any]] = []
    for item in ordered:
        if any(_mute_is_dup(prev, item, tol=tol) for prev in kept):
            continue
        kept.append(item)
    return kept


def _verification_queue_path() -> str:
    return os.path.join(engine_shared.get_appdata_dir(), "verification_queue.json")


class JobManager:
    """Coordinates all background jobs, live logs, ETA tracking, and Watch Folder."""

    def __init__(self, hub: EventHub) -> None:
        self.hub = hub
        self._lock = threading.Lock()
        self._cancel_event = threading.Event()
        self._worker_thread: Optional[threading.Thread] = None
        self._watch_stop = threading.Event()
        self._watch_thread: Optional[threading.Thread] = None
        self._watch_seen: set = set()
        self._watch_pending: collections.deque = collections.deque()

        self.busy: bool = False
        self.job_type: str = "idle"
        self.current_movie: str = ""
        self.progress: int = 0
        self.step: int = 0
        self.status_text: str = "Ready"
        self.eta_label: str = ""
        self.word_counts: Dict[str, int] = {}
        self.detected_mutes: List[Dict[str, Any]] = []
        self.output_file: str = ""
        self.prompt_redo: int = 0
        self.logs: collections.deque = collections.deque(maxlen=400)
        self.batch_index: int = 0
        self.batch_total: int = 0
        self.last_error: str = ""
        self.model_download: Optional[Dict[str, Any]] = None
        self.benchmark_result: Optional[Dict[str, Any]] = None
        self.dubbing_preview_wav: str = ""
        self.scene_guard_result: Optional[Dict[str, Any]] = None
        self.trailer_result: Optional[Dict[str, Any]] = None

        # ETA tracking state
        self._duration_sec: float = 0.0
        self._orig_size_mb: float = 0.0
        self._encode_start_ts: float = 0.0
        self._last_prog_ts: float = 0.0
        self._last_prog_val: int = 0
        self._ema_rate: float = 0.0

        self._live_log_path = os.path.join(engine_shared.get_logs_dir(), "last_session.log")
        self.sync_watch_folder()

    # ── State & Logging ─────────────────────────────────────────────────────
    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "busy": self.busy,
                "job_type": self.job_type,
                "current_movie": self.current_movie,
                "progress": self.progress,
                "step": self.step,
                "status_text": self.status_text,
                "eta_label": self.eta_label,
                "word_counts": dict(self.word_counts),
                "detected_mutes": list(self.detected_mutes),
                "output_file": self.output_file,
                "prompt_redo": self.prompt_redo,
                "batch_index": self.batch_index,
                "batch_total": self.batch_total,
                "last_error": self.last_error,
                "model_download": dict(self.model_download) if isinstance(self.model_download, dict) else None,
                "benchmark_result": dict(self.benchmark_result) if isinstance(self.benchmark_result, dict) else None,
                "dubbing_preview_wav": self.dubbing_preview_wav,
                "scene_guard_result": dict(self.scene_guard_result) if isinstance(self.scene_guard_result, dict) else None,
                "trailer_result": dict(self.trailer_result) if isinstance(self.trailer_result, dict) else None,
                "logs": list(self.logs),
                "watch_pending": len(self._watch_pending),
            }

    def _reset_live_log(self, header: str = "") -> None:
        try:
            os.makedirs(os.path.dirname(self._live_log_path), exist_ok=True)
            with open(self._live_log_path, "w", encoding="utf-8", errors="replace") as lf:
                lf.write(f"=== MovieMuter v{update_checker.CURRENT_VERSION} Session Log ({time.strftime('%Y-%m-%d %H:%M:%S')}) ===\n")
                if header:
                    lf.write(header + "\n")
        except Exception:
            pass

    def _append_live_log(self, line: str) -> None:
        if line.startswith(("[PROGRESS]", "[CURRENT_SIZE]", "[OUT_TIME]")):
            return
        try:
            with open(self._live_log_path, "a", encoding="utf-8", errors="replace") as lf:
                lf.write(line + "\n")
        except Exception:
            pass

    def _emit_log(self, line: str) -> None:
        self._append_live_log(line)
        with self._lock:
            self.logs.append(line)
        self.hub.publish({"type": "log", "line": line})

    def _fmt_eta(self, secs: float) -> str:
        s = max(0, int(round(secs)))
        h, rem = divmod(s, 3600)
        m, sec = divmod(rem, 60)
        if h > 0:
            return f"ETA: {h}h {m:02d}m {sec:02d}s"
        if m > 0:
            return f"ETA: {m}m {sec:02d}s"
        return f"ETA: {sec}s"

    def _handle_engine_line(self, line: str) -> None:
        now = time.time()
        if line.startswith("[DURATION] "):
            try:
                self._duration_sec = float(line.split(" ", 1)[1])
                self._ema_rate = 0.0
                self._last_prog_ts = 0.0
                self._last_prog_val = 0
                self._encode_start_ts = 0.0
            except ValueError:
                pass
            return

        if line.startswith("[ORIGINAL_SIZE] "):
            try:
                self._orig_size_mb = float(line.split(" ", 1)[1])
            except ValueError:
                pass
            return

        if line.startswith("[STEP] "):
            try:
                step = int(line.split(" ", 1)[1].strip())
                with self._lock:
                    self.step = step
                self._ema_rate = 0.0
                if step == 3:
                    self._encode_start_ts = now
                label = "ETA: analyzing (AI)..." if step == 2 else ""
                with self._lock:
                    self.eta_label = label
                self.hub.publish({"type": "step", "step": step, "eta_label": label})
            except ValueError:
                pass
            return

        if line.startswith("[PROGRESS] "):
            try:
                val = max(0, min(100, int(float(line.split(" ", 1)[1].strip()))))
                with self._lock:
                    if val >= self.progress or val <= 5:
                        self.progress = val
                    cur_p = self.progress
                # Update smoothed ETA from progress deltas when not in AI wait
                if 15 < cur_p < 99 and self._last_prog_ts > 0 and cur_p > self._last_prog_val:
                    dt = now - self._last_prog_ts
                    if dt > 0.2:
                        inst = (cur_p - self._last_prog_val) / dt
                        self._ema_rate = inst if self._ema_rate <= 0 else (0.3 * inst + 0.7 * self._ema_rate)
                        if self._ema_rate > 0:
                            rem = (100 - cur_p) / self._ema_rate
                            eta = self._fmt_eta(rem)
                            with self._lock:
                                self.eta_label = eta
                if cur_p > self._last_prog_val or self._last_prog_ts == 0:
                    self._last_prog_ts = now
                    self._last_prog_val = cur_p
                self.hub.publish({"type": "progress", "progress": cur_p, "eta_label": self.eta_label})
            except ValueError:
                pass
            return

        if line.startswith("[OUT_TIME] "):
            try:
                cur_t = float(line.split(" ", 1)[1].strip())
                if self._encode_start_ts <= 0:
                    self._encode_start_ts = now
                elapsed = max(0.1, now - self._encode_start_ts)
                if cur_t > 1.0 and self._duration_sec > cur_t:
                    speed = cur_t / elapsed
                    if speed > 0:
                        rem = (self._duration_sec - cur_t) / speed
                        eta = self._fmt_eta(rem)
                        with self._lock:
                            self.eta_label = eta
                        self.hub.publish({"type": "eta", "eta_label": eta})
            except ValueError:
                pass
            return

        if line.startswith("[CURRENT_SIZE] "):
            return

        if line.startswith("[COUNTS] "):
            try:
                counts = json.loads(line.split(" ", 1)[1])
                if isinstance(counts, dict):
                    with self._lock:
                        self.word_counts = counts
                    self.hub.publish({"type": "counts", "word_counts": counts})
            except Exception:
                pass
            return

        if line == "[MUTES_RESET]":
            with self._lock:
                self.detected_mutes = []
            self.hub.publish({"type": "mutes_reset"})
            return

        if line.startswith("[MUTE_JSON] "):
            try:
                item = json.loads(line.split(" ", 1)[1])
                if isinstance(item, dict) and "start" in item and "end" in item:
                    hit = {
                        "word": str(item.get("word", "")),
                        "start": round(float(item["start"]), 3),
                        "end": round(float(item["end"]), 3),
                    }
                    added = False
                    total = 0
                    with self._lock:
                        if not any(_mute_is_dup(prev, hit) for prev in self.detected_mutes):
                            self.detected_mutes.append(hit)
                            added = True
                        total = len(self.detected_mutes)
                    if added:
                        self.hub.publish({"type": "mute_hit", "item": hit, "total": total})
            except Exception:
                pass
            return

        if line.startswith("[MODEL_DL] "):
            try:
                data = json.loads(line.split(" ", 1)[1])
                if isinstance(data, dict):
                    pct = max(0, min(100, int(data.get("pct", 0))))
                    spd = float(data.get("speed_mbps") or 0.0)
                    eta_s = int(data.get("eta_sec") or 0)
                    eta_parts = []
                    if spd > 0:
                        eta_parts.append(f"{spd:.1f} MB/s")
                    if eta_s > 0 and pct < 100:
                        eta_parts.append(self._fmt_eta(eta_s))
                    eta_str = " · ".join(eta_parts)
                    with self._lock:
                        self.model_download = data
                        self.progress = pct
                        self.eta_label = eta_str
                    self.hub.publish({
                        "type": "model_download",
                        "data": data,
                        "progress": pct,
                        "eta_label": eta_str,
                    })
            except Exception:
                pass
            return

        if line.startswith("[BENCHMARK_JSON] "):
            try:
                data = json.loads(line.split(" ", 1)[1])
                if isinstance(data, dict):
                    with self._lock:
                        self.benchmark_result = data
                    self.hub.publish({"type": "benchmark_result", "result": data})
            except Exception:
                pass
            return

        if line.startswith("[PROMPT_REDO] "):
            try:
                n = int(line.split(" ", 1)[1].strip())
                with self._lock:
                    self.prompt_redo = n
                self._emit_log(f"WARNING: Verification detected {n} potential leaked word(s). Open Verify Mutes to review.")
                self.hub.publish({"type": "prompt_redo", "count": n})
            except ValueError:
                pass
            return

        if line.startswith("Success! Movie is ready at "):
            out_p = line.split("Success! Movie is ready at ", 1)[1].strip()
            with self._lock:
                self.output_file = out_p
        elif line.startswith("Output saved to: "):
            out_p = line.split("Output saved to: ", 1)[1].strip()
            with self._lock:
                self.output_file = out_p

        self._emit_log(line)

    # ── Job Execution Wrapper ───────────────────────────────────────────────
    def _begin_job(self, job_type: str, movie: str = "", status_text: str = "Working...", batch_total: int = 1) -> bool:
        with self._lock:
            if self.busy:
                return False
            self.busy = True
            self.job_type = job_type
            self.current_movie = movie
            self.progress = 0
            self.step = 0
            self.status_text = status_text
            self.eta_label = ""
            self.last_error = ""
            self.batch_index = 0
            self.batch_total = batch_total
            if job_type in ("analyze", "mute"):
                self.detected_mutes = []
                self.output_file = ""
                self.prompt_redo = 0
            if job_type == "analyze":
                self.word_counts = {}
            if job_type == "model_download":
                self.model_download = None
            if job_type == "benchmark":
                self.benchmark_result = None
            self._cancel_event.clear()
        self._reset_live_log(f"Job: {job_type} | Target: {movie}")
        self.hub.publish({"type": "job_start", "job_type": job_type, "movie": movie, "status_text": status_text})
        return True

    def _finish_job(self, ok: bool, message: str = "", extra: Optional[Dict[str, Any]] = None) -> None:
        with self._lock:
            jtype = self.job_type
            self.busy = False
            self.job_type = "idle"
            self.status_text = message or ("Complete" if ok else "Stopped")
            self.eta_label = ""
            self.model_download = None
            if ok:
                self.progress = 100
            elif message:
                self.last_error = message
            snap = {
                "type": "job_done",
                "job_type": jtype,
                "ok": ok,
                "message": self.status_text,
                "output_file": self.output_file,
                "word_counts": dict(self.word_counts),
                "detected_mutes": list(self.detected_mutes),
                "prompt_redo": self.prompt_redo,
                "current_movie": self.current_movie,
                "benchmark_result": dict(self.benchmark_result) if isinstance(self.benchmark_result, dict) else None,
            }
            if extra:
                snap.update(extra)
        self.hub.publish(snap)
        self._drain_watch_pending()

    def cancel(self) -> bool:
        self._cancel_event.set()
        engine_shared.stop_active_process()
        self._emit_log("INFO: Cancel requested — stopping active worker...")
        return True

    def _run_with_stdout_capture(self, fn: Callable[[], Any]) -> Any:
        orig_out, orig_err = sys.stdout, sys.stderr
        tee_out = _StreamTee(orig_out, self._handle_engine_line)
        tee_err = _StreamTee(orig_err, self._handle_engine_line)
        sys.stdout = tee_out
        sys.stderr = tee_err
        try:
            return fn()
        finally:
            try:
                tee_out.flush()
                tee_err.flush()
            finally:
                sys.stdout = orig_out
                sys.stderr = orig_err

    # ── Pipeline Jobs ───────────────────────────────────────────────────────
    def start_analyze(
        self,
        movies: List[str],
        audio_track_index: int = 0,
        whisper_model: Optional[str] = None,
        series_info: Optional[Dict[str, Any]] = None,
        force_reanalyze: bool = False,
        express_mode: Optional[bool] = None,
        sniper_mode: Optional[bool] = None,
    ) -> bool:
        if not self._begin_job("analyze", movies[0], f"Analyzing {os.path.basename(movies[0])}...", len(movies)):
            return False

        def _work() -> None:
            ok = False
            msg = ""
            try:
                cfg = load_settings_dict()
                model = whisper_model or cfg.get("whisper_model", "base.en")

                def _exec() -> bool:
                    for idx, mov in enumerate(movies, 1):
                        if self._cancel_event.is_set():
                            return False
                        with self._lock:
                            self.current_movie = mov
                            self.batch_index = idx
                            self.batch_total = len(movies)
                        self.hub.publish({
                            "type": "batch_file",
                            "index": idx,
                            "total": len(movies),
                            "movie": mov,
                        })
                        t_idx = audio_track_index
                        if t_idx < 0:
                            tracks = engine_shared.probe_audio_tracks(mov)
                            t_idx = engine_shared.select_best_audio_track(tracks, cfg.get("language", "en"))
                        if force_reanalyze:
                            mid = engine_shared.get_movie_id(mov)
                            if mid:
                                engine_shared.clear_timestamp(mid, t_idx)
                        res = main_muter.process_movie(
                            mov,
                            mode="analyze",
                            whisper_model=model,
                            series_info=series_info,
                            audio_track_index=max(0, t_idx),
                            express_mode=express_mode,
                            sniper_mode=sniper_mode,
                        )
                        if not res:
                            return False
                    return True

                ok = bool(self._run_with_stdout_capture(_exec))
                msg = "Analysis complete — ready to select words." if ok else ("Cancelled." if self._cancel_event.is_set() else "Analysis failed.")
            except Exception as exc:
                msg = str(exc)
                self._emit_log(f"ERROR: {exc}")
            finally:
                self._finish_job(ok, msg)

        self._worker_thread = threading.Thread(target=_work, daemon=True)
        self._worker_thread.start()
        return True

    def start_mute(
        self,
        movie: str,
        audio_track_index: int = 0,
        whisper_model: Optional[str] = None,
        words: Optional[List[str]] = None,
        edition: Optional[str] = None,
        series_info: Optional[Dict[str, Any]] = None,
        custom_mutes: Optional[List[Any]] = None,
        version_tracks: Optional[List[Dict[str, Any]]] = None,
        backup_audio: Optional[bool] = None,
        batch_movies: Optional[List[str]] = None,
        express_mode: Optional[bool] = None,
        sniper_mode: Optional[bool] = None,
    ) -> bool:
        targets = batch_movies if batch_movies else [movie]
        if not self._begin_job("mute", targets[0], f"Muting {os.path.basename(targets[0])}...", len(targets)):
            return False

        def _work() -> None:
            ok = False
            msg = ""
            cfg = load_settings_dict()
            model = whisper_model or cfg.get("whisper_model", "base.en")
            use_backup = cfg.get("audio_backup_enabled", False) if backup_audio is None else bool(backup_audio)
            try:
                def _exec() -> bool:
                    for idx, mov in enumerate(targets, 1):
                        if self._cancel_event.is_set():
                            return False
                        with self._lock:
                            self.current_movie = mov
                            self.batch_index = idx
                            self.batch_total = len(targets)
                            self.detected_mutes = []
                        self.hub.publish({
                            "type": "batch_file",
                            "index": idx,
                            "total": len(targets),
                            "movie": mov,
                        })
                        t_idx = audio_track_index
                        if t_idx < 0:
                            tracks = engine_shared.probe_audio_tracks(mov)
                            t_idx = engine_shared.select_best_audio_track(tracks, cfg.get("language", "en"))
                        mode = "full" if len(targets) > 1 and custom_mutes is None else "mute"
                        res = main_muter.process_movie(
                            mov,
                            mode=mode,
                            custom_words=words,
                            edition=edition,
                            whisper_model=model,
                            series_info=series_info,
                            custom_mutes=custom_mutes if idx == 1 else None,
                            audio_track_index=max(0, t_idx),
                            version_tracks=version_tracks,
                            backup_audio=use_backup,
                            express_mode=express_mode,
                            sniper_mode=sniper_mode,
                        )
                        if not res:
                            return False
                        with self._lock:
                            self.detected_mutes = _dedupe_mutes(self.detected_mutes)
                            sorted_mutes = list(self.detected_mutes)
                        out_t_idx = max(0, t_idx) if bool(cfg.get("keep_other_audio_tracks", True)) else 0
                        if out_t_idx > 0 and self.output_file and os.path.isfile(self.output_file):
                            try:
                                out_tracks = engine_shared.probe_audio_tracks(self.output_file)
                                if out_tracks and len(out_tracks) <= out_t_idx:
                                    out_t_idx = 0
                            except Exception:
                                out_t_idx = 0
                        self.add_verification_entry(
                            mov,
                            self.output_file,
                            sorted_mutes,
                            edition or "",
                            audio_track_index=max(0, t_idx),
                            output_audio_track_index=out_t_idx,
                        )
                    return True

                ok = bool(self._run_with_stdout_capture(_exec))
                if ok:
                    msg = f"Finished! {len(targets)} file(s) cleaned."
                    send_discord_async(
                        cfg.get("discord_webhook", ""),
                        "MovieMuter Pro — Finished",
                        f"Cleaned **{os.path.basename(targets[-1])}** ({len(self.detected_mutes)} mute(s)).",
                    )
                else:
                    msg = "Cancelled." if self._cancel_event.is_set() else "Muting failed — check console log."
            except Exception as exc:
                msg = str(exc)
                self._emit_log(f"ERROR: {exc}")
            finally:
                self._finish_job(ok, msg)

        self._worker_thread = threading.Thread(target=_work, daemon=True)
        self._worker_thread.start()
        return True

    # ── Runtime & Update Jobs ───────────────────────────────────────────────
    def _worker_cmd_prefix(self) -> List[str]:
        if getattr(sys, "frozen", False):
            return [os.path.join(os.path.dirname(sys.executable), "transcribe_worker.exe")]
        root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        return [sys.executable, os.path.join(root_dir, "step2_transcribe.py")]

    def start_model_download(self, model_id: str, cache_dir: Optional[str] = None) -> bool:
        if not self._begin_job("model_download", model_id, f"Downloading {model_id}..."):
            return False

        def _work() -> None:
            ok = False
            msg = ""
            try:
                cmd = self._worker_cmd_prefix() + ["--download-model", model_id]
                if cache_dir:
                    cmd.append(cache_dir)
                env = os.environ.copy()
                env["PYTHONUNBUFFERED"] = "1"
                env["PYTHONIOENCODING"] = "utf-8"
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
                engine_shared.register_active_process(proc)
                try:
                    assert proc.stdout is not None
                    for ln in proc.stdout:
                        s = ln.rstrip("\r").strip()
                        if s:
                            self._handle_engine_line(s)
                    proc.wait()
                finally:
                    engine_shared.clear_active_process(proc)

                ok = (not self._cancel_event.is_set()) and proc.returncode == 0
                if ok:
                    vocal_separator.clear_status_cache()
                    msg = f"Downloaded {model_id}."
                elif self._cancel_event.is_set():
                    msg = f"Cancelled download of {model_id}."
                else:
                    msg = f"Download of {model_id} failed (exit code {proc.returncode})."
            except Exception as exc:
                msg = str(exc)
                self._emit_log(f"ERROR: {exc}")
            finally:
                self._finish_job(ok, msg, {"model_id": model_id})

        self._worker_thread = threading.Thread(target=_work, daemon=True)
        self._worker_thread.start()
        return True

    def start_hardware_benchmark(self) -> bool:
        if not self._begin_job("benchmark", "", "Running 15s Auto-Tune Hardware Benchmark..."):
            return False

        def _work() -> None:
            ok = False
            msg = ""
            try:
                cmd = self._worker_cmd_prefix() + ["--benchmark"]
                env = os.environ.copy()
                env["PYTHONUNBUFFERED"] = "1"
                env["PYTHONIOENCODING"] = "utf-8"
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
                engine_shared.register_active_process(proc)
                try:
                    assert proc.stdout is not None
                    for ln in proc.stdout:
                        s = ln.rstrip("\r").strip()
                        if s:
                            self._handle_engine_line(s)
                    proc.wait()
                finally:
                    engine_shared.clear_active_process(proc)

                ok = (not self._cancel_event.is_set()) and (proc.returncode == 0 or self.benchmark_result is not None)
                if ok:
                    msg = "Hardware benchmark complete."
                elif self._cancel_event.is_set():
                    msg = "Benchmark cancelled."
                else:
                    msg = f"Benchmark failed (exit code {proc.returncode})."
            except Exception as exc:
                msg = str(exc)
                self._emit_log(f"ERROR: {exc}")
            finally:
                self._finish_job(ok, msg)

        self._worker_thread = threading.Thread(target=_work, daemon=True)
        self._worker_thread.start()
        return True

    def start_cuda_install(self) -> bool:
        if not self._begin_job("cuda_install", "", "Installing NVIDIA CUDA 12 / cuDNN 9..."):
            return False

        def _work() -> None:
            def _on_prog(p: int) -> None:
                with self._lock:
                    self.progress = p
                self.hub.publish({"type": "progress", "progress": p, "eta_label": ""})

            def _on_stat(m: str) -> None:
                with self._lock:
                    self.status_text = m
                self._emit_log(m)
                self.hub.publish({"type": "status", "status_text": m})

            ok, msg = cuda_manager.install_cuda_libs(
                on_progress=_on_prog,
                on_status=_on_stat,
                is_cancelled=self._cancel_event.is_set,
            )
            self._finish_job(ok, msg)

        self._worker_thread = threading.Thread(target=_work, daemon=True)
        self._worker_thread.start()
        return True

    def start_htdemucs_install(self) -> bool:
        if not self._begin_job("htdemucs_install", "", "Installing HTDemucs AI Engine..."):
            return False

        def _work() -> None:
            def _on_prog(p: int) -> None:
                with self._lock:
                    self.progress = p
                self.hub.publish({"type": "progress", "progress": p, "eta_label": ""})

            def _on_stat(m: str) -> None:
                with self._lock:
                    self.status_text = m
                self._emit_log(m)
                self.hub.publish({"type": "status", "status_text": m})

            ok, msg = vocal_separator.install_htdemucs_runtime(
                on_progress=_on_prog,
                on_status=_on_stat,
                is_cancelled=self._cancel_event.is_set,
            )
            self._finish_job(ok, msg)

        self._worker_thread = threading.Thread(target=_work, daemon=True)
        self._worker_thread.start()
        return True

    def start_dubbing_install(self) -> bool:
        if not self._begin_job("dubbing_install", "", "Installing Chatterbox Multilingual runtime..."):
            return False

        def _work() -> None:
            ok = False
            msg = "Cancelled."
            try:
                ok = bool(self._run_with_stdout_capture(dubbing_engine.install_dubbing_runtime))
                msg = (
                    "Chatterbox Multilingual runtime installed."
                    if ok
                    else ("Cancelled." if self._cancel_event.is_set() else "Dubbing runtime install failed.")
                )
            except Exception as exc:
                msg = str(exc)
                self._emit_log(f"ERROR: {exc}")
            finally:
                self._finish_job(ok, msg)

        self._worker_thread = threading.Thread(target=_work, daemon=True)
        self._worker_thread.start()
        return True

    def start_dubbing_job(self, req: Dict[str, Any], is_preview: bool = False) -> bool:
        jtype = "dubbing_preview" if is_preview else "dubbing_run"
        movie = str(req.get("movie") or "")
        label = "Generating 30s dub preview..." if is_preview else "Generating voice-cloned dub..."
        if not self._begin_job(jtype, movie, label):
            return False
        if is_preview:
            with self._lock:
                self.dubbing_preview_wav = ""

        def _work() -> None:
            ok = False
            msg = "Cancelled."
            extra: Dict[str, Any] = {}
            try:
                res = self._run_with_stdout_capture(
                    lambda: dubbing_engine.run_dubbing_pipeline(
                        movie,
                        target_lang=str(req.get("target_lang") or "en"),
                        source_lang=str(req.get("source_lang") or "auto"),
                        script_mode=str(req.get("script_mode") or "auto"),
                        srt_path=req.get("srt_path") or None,
                        subtitle_stream_index=req.get("subtitle_stream_index"),
                        audio_track_index=int(req.get("audio_track_index") or 0),
                        separator_engine=req.get("separator_engine") or None,
                        whisper_model=req.get("whisper_model") or None,
                        exaggeration=float(req.get("exaggeration", 0.5)),
                        cfg_weight=float(req.get("cfg_weight", 0.3)),
                        make_default=bool(req.get("make_default", True)),
                        keep_original_audio=bool(req.get("keep_original_audio", True)),
                        preview_start_sec=(
                            float(req.get("preview_start_sec") or 0.0) if is_preview else None
                        ),
                        preview_duration_sec=float(req.get("preview_duration_sec") or 30.0),
                    )
                )
                if isinstance(res, dict) and res.get("ok"):
                    ok = True
                    cues_n = int(res.get("cues_dubbed") or 0)
                    if is_preview:
                        p_wav = str(res.get("preview_wav") or "")
                        with self._lock:
                            self.dubbing_preview_wav = p_wav
                        extra["dubbing_preview_wav"] = p_wav
                        msg = f"Preview ready ({cues_n} cue(s) dubbed)."
                    else:
                        out_f = str(res.get("output_file") or "")
                        with self._lock:
                            self.output_file = out_f
                        extra["output_file"] = out_f
                        msg = f"Dubbed movie ready ({cues_n} cue(s))."
                        cfg = load_settings_dict()
                        send_discord_async(
                            cfg.get("discord_webhook", ""),
                            "MovieMuter Pro — Dubbing Complete",
                            f"Dubbed **{os.path.basename(movie)}** ({cues_n} cue(s)).",
                        )
                else:
                    msg = "Cancelled." if self._cancel_event.is_set() else "Dubbing failed — check console log."
            except Exception as exc:
                msg = str(exc)
                self._emit_log(f"ERROR: {exc}")
            finally:
                self._finish_job(ok, msg, extra)

        self._worker_thread = threading.Thread(target=_work, daemon=True)
        self._worker_thread.start()
        return True

    def start_scene_guard_scan(self, req: Dict[str, Any]) -> bool:
        video = str(req.get("video_path") or "")
        if not self._begin_job("scene_guard_scan", video, "Scanning video for sensitive scenes..."):
            return False
        with self._lock:
            self.scene_guard_result = None

        def _work() -> None:
            ok = False
            msg = "Cancelled."
            extra: Dict[str, Any] = {}
            try:
                res = self._run_with_stdout_capture(lambda: scene_guard_engine.run_scene_guard_scan(req))
                if isinstance(res, dict) and res.get("ok"):
                    ok = True
                    n = len(res.get("scenes") or [])
                    with self._lock:
                        self.scene_guard_result = res
                    extra["scene_guard_result"] = res
                    msg = f"Scene Guard scan complete: {n} scene(s) flagged."
                else:
                    msg = "Cancelled." if self._cancel_event.is_set() else str((res or {}).get("error") or "Scan failed.")
            except Exception as exc:
                msg = str(exc)
                self._emit_log(f"ERROR: {exc}")
            finally:
                self._finish_job(ok, msg, extra)

        self._worker_thread = threading.Thread(target=_work, daemon=True)
        self._worker_thread.start()
        return True

    def start_scene_guard_apply(self, req: Dict[str, Any]) -> bool:
        video = str(req.get("video_path") or "")
        if not self._begin_job("scene_guard_apply", video, "Applying Visual Scene Guard actions..."):
            return False

        def _work() -> None:
            ok = False
            msg = "Cancelled."
            extra: Dict[str, Any] = {}
            try:
                res = self._run_with_stdout_capture(
                    lambda: scene_guard_engine.run_scene_guard_apply(
                        video,
                        list(req.get("scenes") or []),
                        output_dir=req.get("output_dir") or None,
                        export_edl=bool(req.get("export_edl", True)),
                        shift_subtitles=bool(req.get("shift_subtitles", True)),
                    )
                )
                if isinstance(res, dict) and res.get("ok"):
                    ok = True
                    out_f = str(res.get("output_file") or "")
                    with self._lock:
                        self.output_file = out_f
                    extra["output_file"] = out_f
                    extra["scene_guard_apply"] = res
                    msg = f"Scene Guard output ready ({res.get('encoder', 'copy')})."
                else:
                    msg = "Cancelled." if self._cancel_event.is_set() else str((res or {}).get("error") or "Apply failed.")
            except Exception as exc:
                msg = str(exc)
                self._emit_log(f"ERROR: {exc}")
            finally:
                self._finish_job(ok, msg, extra)

        self._worker_thread = threading.Thread(target=_work, daemon=True)
        self._worker_thread.start()
        return True

    def start_trailer_analyze(self, req: Dict[str, Any]) -> bool:
        video = str(req.get("video_path") or "")
        if not self._begin_job("trailer_analyze", video, "Analyzing video for Trailer Studio..."):
            return False
        with self._lock:
            self.trailer_result = None

        def _work() -> None:
            ok = False
            msg = "Cancelled."
            extra: Dict[str, Any] = {}
            try:
                res = self._run_with_stdout_capture(lambda: trailer_engine.analyze_movie_for_trailer(req))
                if isinstance(res, dict) and res.get("ok"):
                    ok = True
                    n = len(res.get("clips") or [])
                    with self._lock:
                        self.trailer_result = res
                    extra["trailer_result"] = res
                    msg = f"Storyboard ready: {n} clip(s) planned."
                else:
                    msg = "Cancelled." if self._cancel_event.is_set() else str((res or {}).get("error") or "Analysis failed.")
            except Exception as exc:
                msg = str(exc)
                self._emit_log(f"ERROR: {exc}")
            finally:
                self._finish_job(ok, msg, extra)

        self._worker_thread = threading.Thread(target=_work, daemon=True)
        self._worker_thread.start()
        return True

    def start_trailer_render(self, req: Dict[str, Any]) -> bool:
        video = str(req.get("video_path") or "")
        if not self._begin_job("trailer_render", video, "Rendering movie trailer..."):
            return False

        def _work() -> None:
            ok = False
            msg = "Cancelled."
            extra: Dict[str, Any] = {}
            try:
                res = self._run_with_stdout_capture(
                    lambda: trailer_render.render_trailer(
                        video,
                        list(req.get("clips") or []),
                        output_dir=req.get("output_dir") or None,
                        output_format=str(req.get("output_format") or "mp4"),
                        sfx_enabled=bool(req.get("sfx_enabled", True)),
                        music_path=req.get("music_path") or None,
                        music_volume=float(req.get("music_volume", 0.35)),
                        title_text=str(req.get("title_text") or ""),
                    )
                )
                if isinstance(res, dict) and res.get("ok"):
                    ok = True
                    out_f = str(res.get("output_file") or "")
                    with self._lock:
                        self.output_file = out_f
                    extra["output_file"] = out_f
                    extra["trailer_render"] = res
                    msg = f"Trailer ready ({res.get('duration', 0)}s, {res.get('encoder', 'h264')})."
                else:
                    msg = "Cancelled." if self._cancel_event.is_set() else str((res or {}).get("error") or "Render failed.")
            except Exception as exc:
                msg = str(exc)
                self._emit_log(f"ERROR: {exc}")
            finally:
                self._finish_job(ok, msg, extra)

        self._worker_thread = threading.Thread(target=_work, daemon=True)
        self._worker_thread.start()
        return True

    def start_update_download(self, url: str, sha256: Optional[str] = None) -> bool:
        if not self._begin_job("update_download", "", "Downloading update installer..."):
            return False

        def _work() -> None:
            def _on_prog(p: int) -> None:
                if p >= 0:
                    with self._lock:
                        self.progress = p
                self.hub.publish({"type": "progress", "progress": p, "eta_label": ""})

            ok, path_or_err = update_checker.download_update(
                url,
                expected_sha256=sha256,
                on_progress=_on_prog,
                is_cancelled=self._cancel_event.is_set,
            )
            if ok:
                self._finish_job(True, "Update downloaded and verified.", {"installer_path": path_or_err})
            else:
                self._finish_job(False, path_or_err)

        self._worker_thread = threading.Thread(target=_work, daemon=True)
        self._worker_thread.start()
        return True

    # ── Subtitle Jobs ───────────────────────────────────────────────────────
    def start_subtitle_generate(self, req: Dict[str, Any]) -> bool:
        files: List[str] = req["files"]
        if not self._begin_job("subtitle_generate", files[0], "Generating AI subtitles...", len(files)):
            return False

        def _work() -> None:
            ok = False
            outputs: List[str] = []
            msg = ""
            try:
                ffmpeg = engine_shared.resolve_ffmpeg()
                work_dir = tempfile.mkdtemp(prefix="mm_subgen_")
                try:
                    for idx, media in enumerate(files, 1):
                        if self._cancel_event.is_set():
                            return
                        with self._lock:
                            self.current_movie = media
                            self.batch_index = idx
                        self._emit_log(f"[{idx}/{len(files)}] Extracting audio for {os.path.basename(media)}...")
                        tmp_wav = os.path.join(work_dir, f"sub_{idx}.wav")
                        cmd_ex = [
                            ffmpeg, "-y", "-i", media, "-vn",
                            "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1", tmp_wav,
                        ]
                        proc = subprocess.run(
                            cmd_ex, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            timeout=600, creationflags=engine_shared.SUBPROCESS_FLAGS,
                        )
                        if proc.returncode != 0 or not os.path.isfile(tmp_wav):
                            self._emit_log(f"ERROR: FFmpeg audio extraction failed for {media}")
                            continue

                        out_sub = subtitle_generator.get_standard_subtitle_filename(
                            media,
                            language_code=req.get("language", "en"),
                            format_ext=req.get("format_type", "srt"),
                            custom_output_dir=req.get("custom_output_dir") or None,
                        )
                        self._emit_log(f"[{idx}/{len(files)}] Transcribing subtitles -> {os.path.basename(out_sub)}...")

                        if getattr(sys, "frozen", False):
                            sw_exe = os.path.join(os.path.dirname(sys.executable), "subtitle_worker.exe")
                            cmd_sw = [sw_exe]
                        else:
                            sw_script = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "subtitle_worker.py")
                            cmd_sw = [sys.executable, sw_script]

                        payload = {
                            "audio_path": tmp_wav,
                            "output_sub_path": out_sub,
                            "device": "cuda" if cuda_manager.is_cuda_installed() else "cpu",
                            "model_name": req.get("model_name", "medium"),
                            "language": req.get("language", "auto"),
                            "task": req.get("task", "transcribe"),
                            "suppress_music": req.get("suppress_music", True),
                            "smart_padding": req.get("smart_padding", True),
                            "max_end_padding": req.get("max_end_padding", 1.2),
                            "initial_prompt": req.get("initial_prompt"),
                            "format_type": req.get("format_type", "srt"),
                            "force_transcribe": req.get("force_transcribe", False),
                            "vad_threshold": req.get("vad_threshold", 0.45),
                            "no_speech_threshold": req.get("no_speech_threshold", 0.6),
                            "vad_filter": req.get("vad_filter", True),
                            "source_video_path": media,
                        }
                        cfg_path = os.path.join(work_dir, f"sub_cfg_{idx}.json")
                        with open(cfg_path, "w", encoding="utf-8") as cf:
                            json.dump(payload, cf)

                        p = subprocess.Popen(
                            cmd_sw + ["--config", cfg_path],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, encoding="utf-8", errors="replace",
                            creationflags=engine_shared.SUBPROCESS_FLAGS,
                        )
                        engine_shared.register_active_process(p)
                        try:
                            assert p.stdout is not None
                            for ln in p.stdout:
                                ln = ln.strip()
                                if ln:
                                    self._handle_engine_line(ln)
                            p.wait()
                        finally:
                            engine_shared.clear_active_process(p)

                        if p.returncode == 0 and os.path.isfile(out_sub):
                            if req.get("embed_into_video"):
                                base, ext = os.path.splitext(media)
                                muxed = f"{base}_SUBBED{ext}"
                                subtitle_generator.embed_subtitles_into_video(
                                    media, out_sub, muxed,
                                    language_code=req.get("language", "en"),
                                )
                                outputs.append(muxed)
                            else:
                                outputs.append(out_sub)
                            pct = int(idx * 100 / len(files))
                            with self._lock:
                                self.progress = pct
                            self.hub.publish({"type": "progress", "progress": pct, "eta_label": ""})
                finally:
                    shutil.rmtree(work_dir, ignore_errors=True)
                ok = len(outputs) > 0
                msg = f"Generated {len(outputs)} subtitle file(s)." if ok else "No subtitles were generated."
            except Exception as exc:
                msg = str(exc)
                self._emit_log(f"ERROR: {exc}")
            finally:
                self._finish_job(ok, msg, {"outputs": outputs})

        self._worker_thread = threading.Thread(target=_work, daemon=True)
        self._worker_thread.start()
        return True

    def start_subtitle_censor(self, req: Dict[str, Any]) -> bool:
        files: List[str] = req["files"]
        if not self._begin_job("subtitle_censor", files[0], "Censoring subtitles...", len(files)):
            return False

        def _work() -> None:
            ok = False
            results: List[Dict[str, Any]] = []
            msg = ""
            cfg = load_settings_dict()
            allowlist = req.get("allowlist_phrases")
            if allowlist is None and cfg.get("allowlist_enabled", True):
                allowlist = cfg.get("allowlist_phrases", [])
            mappings = req.get("mappings") or []
            out_dir = (req.get("output_dir") or "").strip() or None
            preserve_case = bool(req.get("preserve_case", True))
            remux_video = bool(req.get("remux_video", True))
            video_exts = {".mkv", ".mp4", ".avi", ".mov", ".m4v", ".ts", ".wmv"}
            work_dir = tempfile.mkdtemp(prefix="mm_subcensor_")

            try:
                for idx, src in enumerate(files, 1):
                    if self._cancel_event.is_set():
                        return
                    ext = os.path.splitext(src)[1].lower()
                    base_name = os.path.splitext(os.path.basename(src))[0]
                    target_dir = out_dir or os.path.dirname(src)
                    os.makedirs(target_dir, exist_ok=True)
                    if ext in video_exts:
                        streams = subtitle_censor.find_subtitle_streams(src)
                        pick = subtitle_censor.pick_english_stream(streams)
                        if not pick:
                            self._emit_log(f"WARNING: No text subtitle track found in {os.path.basename(src)}")
                            continue
                        extracted = os.path.join(work_dir, f"ext_{idx}.srt")
                        subtitle_censor.extract_subtitle_stream(src, pick["index"], extracted)
                        censored_srt = os.path.join(target_dir, f"{base_name}_CENSORED.srt")
                        stats = subtitle_censor.censor_subtitle_file(
                            extracted, censored_srt, mappings,
                            preserve_case=preserve_case, allowlist_phrases=allowlist,
                        )
                        out_path = censored_srt
                        if remux_video:
                            mux_out = os.path.join(target_dir, f"{base_name}_SUBCENSORED{ext}")
                            subtitle_censor.mux_censored_subtitle(src, censored_srt, mux_out)
                            out_path = mux_out
                        results.append({"source": src, "output": out_path, **stats})
                        self._emit_log(f"Censored {stats.get('replacements', 0)} word(s) -> {os.path.basename(out_path)}")
                    else:
                        dst = os.path.join(target_dir, f"{base_name}_CENSORED{ext or '.srt'}")
                        stats = subtitle_censor.censor_subtitle_file(
                            src, dst, mappings,
                            preserve_case=preserve_case, allowlist_phrases=allowlist,
                        )
                        results.append({"source": src, "output": dst, **stats})
                        self._emit_log(f"Censored {stats.get('replacements', 0)} word(s) -> {os.path.basename(dst)}")

                    pct = int(idx * 100 / len(files))
                    with self._lock:
                        self.progress = pct
                    self.hub.publish({"type": "progress", "progress": pct, "eta_label": ""})

                ok = len(results) > 0
                msg = f"Censored {len(results)} file(s)." if ok else "No subtitle files could be censored."
            except Exception as exc:
                msg = str(exc)
                self._emit_log(f"ERROR: {exc}")
            finally:
                shutil.rmtree(work_dir, ignore_errors=True)
                self._finish_job(ok, msg, {"results": results})

        self._worker_thread = threading.Thread(target=_work, daemon=True)
        self._worker_thread.start()
        return True

    # ── Verification Queue ──────────────────────────────────────────────────
    def load_verification_queue(self) -> List[Dict[str, Any]]:
        path = _verification_queue_path()
        try:
            if os.path.isfile(path):
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                return data if isinstance(data, list) else []
        except Exception:
            pass
        return []

    def save_verification_queue(self, items: List[Dict[str, Any]]) -> None:
        path = _verification_queue_path()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(items, f, indent=2)

    def add_verification_entry(
        self,
        movie: str,
        output_file: str,
        mutes: List[Dict[str, Any]],
        edition: str = "",
        audio_track_index: int = 0,
        output_audio_track_index: Optional[int] = None,
    ) -> None:
        items = self.load_verification_queue()
        items = [x for x in items if x.get("movie") != movie]
        sorted_mutes = _dedupe_mutes(mutes)
        out_idx = int(audio_track_index if output_audio_track_index is None else output_audio_track_index)
        items.insert(0, {
            "movie": movie,
            "output_file": output_file,
            "mutes": sorted_mutes,
            "edition": edition,
            "audio_track_index": int(audio_track_index),
            "output_audio_track_index": out_idx,
            "approved": False,
            "timestamp": time.strftime("%Y-%m-%d %H:%M"),
        })
        self.save_verification_queue(items[:50])

    # ── Watch Folder ────────────────────────────────────────────────────────
    def sync_watch_folder(self) -> None:
        cfg = load_settings_dict()
        enabled = bool(cfg.get("watch_folder_enabled", False))
        folder = (cfg.get("watch_folder") or "").strip()
        if not enabled or not folder or not os.path.isdir(folder):
            self._watch_stop.set()
            return
        if self._watch_thread and self._watch_thread.is_alive():
            return
        self._watch_stop.clear()

        def _poll() -> None:
            while not self._watch_stop.is_set():
                cur_cfg = load_settings_dict()
                wdir = (cur_cfg.get("watch_folder") or "").strip()
                if not cur_cfg.get("watch_folder_enabled") or not wdir or not os.path.isdir(wdir):
                    break
                try:
                    for root, _, fnames in os.walk(wdir):
                        for fn in fnames:
                            fp = os.path.join(root, fn)
                            if fp in self._watch_seen:
                                continue
                            if watch_folder.is_watchable_video(fp):
                                self._watch_seen.add(fp)
                                if not self.busy:
                                    self.start_analyze([fp], audio_track_index=-1)
                                else:
                                    self._watch_pending.append(fp)
                                    self.hub.publish({"type": "watch_queued", "path": fp, "pending": len(self._watch_pending)})
                except Exception:
                    pass
                self._watch_stop.wait(4.0)

        self._watch_thread = threading.Thread(target=_poll, daemon=True)
        self._watch_thread.start()

    def _drain_watch_pending(self) -> None:
        with self._lock:
            if self.busy or not self._watch_pending:
                return
            next_file = self._watch_pending.popleft()
        if os.path.isfile(next_file):
            self.start_analyze([next_file], audio_track_index=-1)
