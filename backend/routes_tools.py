"""Secondary tool API route groups (Subtitles, Renamer, Settings, System).

Split out of backend/api.py with zero reverse imports to keep create_app()
compact and avoid circular dependencies.
"""

import json
import os
import subprocess
import urllib.request
from typing import Dict, List

from fastapi import FastAPI, HTTPException, Query

import engine_shared
import smart_renamer
import subtitle_aligner
import subtitle_censor
import update_checker
from backend.jobs import JobManager, load_settings_dict, save_settings_dict, send_discord_async
from backend.schemas import (
    DiscordTestRequest,
    MediaProbeRequest,
    MediaServerTestRequest,
    OpenPathRequest,
    PresetSaveRequest,
    RenamerApplyRequest,
    RenamerAutoMatchRequest,
    RenamerEpisodesRequest,
    RenamerPreviewItem,
    RenamerSearchRequest,
    SettingsUpdateRequest,
    SubtitleAlignAutoRequest,
    SubtitleAlignPreviewRequest,
    SubtitleAlignSaveRequest,
    SubtitleCensorRequest,
    SubtitleGenerateRequest,
    SubtitlePresetSaveRequest,
    UpdateDownloadRequest,
)


def _rename_history_path() -> str:
    return os.path.join(engine_shared.get_appdata_dir(), "rename_history.json")


def _register_subtitle_routes(app: FastAPI, jobs: JobManager) -> None:
    @app.post("/api/subtitles/streams")
    def sub_streams(req: MediaProbeRequest):
        if not os.path.isfile(req.path):
            raise HTTPException(status_code=404, detail="Video file not found.")
        return {"streams": subtitle_censor.find_subtitle_streams(req.path)}

    @app.get("/api/subtitles/presets")
    def sub_presets_get():
        return {"presets": subtitle_censor.all_censor_presets()}

    @app.post("/api/subtitles/presets")
    def sub_presets_save(req: SubtitlePresetSaveRequest):
        subtitle_censor.save_censor_presets(req.presets)
        return {"ok": True, "presets": subtitle_censor.all_censor_presets()}

    @app.get("/api/subtitles/suggest")
    def sub_suggest(word: str = Query(...)):
        return {"word": word, "suggested": subtitle_censor.suggest_censor(word)}

    @app.post("/api/subtitles/generate")
    def sub_generate(req: SubtitleGenerateRequest):
        if not jobs.start_subtitle_generate(req.model_dump()):
            raise HTTPException(status_code=409, detail="Another job is currently running.")
        return {"started": True}

    @app.post("/api/subtitles/censor")
    def sub_censor(req: SubtitleCensorRequest):
        if not jobs.start_subtitle_censor(req.model_dump()):
            raise HTTPException(status_code=409, detail="Another job is currently running.")
        return {"started": True}

    @app.get("/api/subtitles/fps-presets")
    def sub_fps_presets():
        return {"presets": [{"label": lbl, "scale": val} for lbl, val in subtitle_aligner.FPS_PRESETS]}

    @app.post("/api/subtitles/align/preview")
    def sub_align_preview(req: SubtitleAlignPreviewRequest):
        try:
            segs = subtitle_aligner.load_subtitle_cues(req.sub_path)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        aligned = subtitle_aligner.apply_alignment(segs, offset_sec=req.offset_sec, scale=req.scale)
        step = max(1, len(aligned) // 150)
        indices = list(range(0, len(aligned), step))[:150]
        rows = [
            {
                "index": i + 1,
                "orig_start": subtitle_aligner._fmt_ts(segs[i]["start"]),
                "orig_end": subtitle_aligner._fmt_ts(segs[i]["end"]),
                "new_start": subtitle_aligner._fmt_ts(aligned[i]["start"]),
                "new_end": subtitle_aligner._fmt_ts(aligned[i]["end"]),
                "text": (segs[i].get("text") or "").replace("\n", " / "),
            }
            for i in indices
        ]
        return {"total_cues": len(segs), "rows": rows}

    @app.post("/api/subtitles/align/auto")
    def sub_align_auto(req: SubtitleAlignAutoRequest):
        try:
            return subtitle_aligner.auto_align_file(req.sub_path, req.movie_path, allow_scale=req.allow_scale)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/subtitles/align/save")
    def sub_align_save(req: SubtitleAlignSaveRequest):
        try:
            return subtitle_aligner.save_aligned_subtitle(
                req.sub_path, req.out_path, offset_sec=req.offset_sec, scale=req.scale
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))


def _register_renamer_routes(app: FastAPI) -> None:
    @app.post("/api/renamer/search")
    def renamer_search(req: RenamerSearchRequest):
        results = smart_renamer.search_movie(req.query) if req.is_movie else smart_renamer.search_tv_show(req.query)
        return {"results": results}

    @app.post("/api/renamer/episodes")
    def renamer_episodes(req: RenamerEpisodesRequest):
        return {"episodes": smart_renamer.get_episodes(req.show_id)}

    @app.post("/api/renamer/auto-match")
    def renamer_auto_match(req: RenamerAutoMatchRequest):
        matches = []
        for fp in req.files:
            base = os.path.basename(fp)
            if req.is_movie:
                query = smart_renamer.clean_movie_filename_for_search(base)
                hits = smart_renamer.search_movie(query) if query else []
                best = hits[0] if hits else None
                proposed = smart_renamer.generate_new_name(fp, best, is_movie=True) if best else ""
                folder = smart_renamer.generate_folder_name(best, is_movie=True) if best else ""
                matches.append({
                    "path": fp, "query": query, "match": best,
                    "candidates": hits[:6], "proposed": proposed, "folder_name": folder,
                })
            else:
                matches.append({"path": fp, "query": base, "match": None, "candidates": [], "proposed": "", "folder_name": ""})
        return {"matches": matches}

    @app.post("/api/renamer/preview")
    def renamer_preview(items: List[RenamerPreviewItem]):
        out = []
        for it in items:
            proposed = smart_renamer.generate_new_name(
                it.path, it.show_info, episodes_map=it.episodes_map,
                target_season=it.target_season, is_movie=it.is_movie,
            )
            folder = smart_renamer.generate_folder_name(it.show_info, is_movie=it.is_movie)
            out.append({"path": it.path, "proposed": proposed, "folder_name": folder})
        return {"items": out}

    @app.post("/api/renamer/apply")
    def renamer_apply(req: RenamerApplyRequest):
        history: List[Dict[str, str]] = []
        renamed, errors = [], []
        for it in req.items:
            if not os.path.exists(it.src):
                errors.append({"src": it.src, "error": "Source file missing"})
                continue
            parent = os.path.dirname(it.src)
            stem, ext = os.path.splitext(it.dst_name)
            safe_name = engine_shared.sanitize_filename(stem) + ext
            dst_dir = parent
            if req.create_subfolders and it.folder_name:
                safe_dir = engine_shared.sanitize_filename(it.folder_name)
                if safe_dir:
                    dst_dir = os.path.join(parent, safe_dir)
                    os.makedirs(dst_dir, exist_ok=True)
            dst = os.path.join(dst_dir, safe_name)
            try:
                if os.path.abspath(it.src) != os.path.abspath(dst):
                    os.rename(it.src, dst)
                    history.append({"old": it.src, "new": dst})
                renamed.append({"old": it.src, "new": dst})
            except Exception as exc:
                errors.append({"src": it.src, "error": str(exc)})
        if history:
            try:
                with open(_rename_history_path(), "w", encoding="utf-8") as f:
                    json.dump(history, f, indent=2)
            except OSError:
                pass
        return {"renamed": renamed, "errors": errors, "can_undo": len(history) > 0}

    @app.post("/api/renamer/undo")
    def renamer_undo():
        hp = _rename_history_path()
        if not os.path.isfile(hp):
            raise HTTPException(status_code=404, detail="No previous rename batch to undo.")
        with open(hp, "r", encoding="utf-8") as f:
            history = json.load(f)
        restored, errors = [], []
        for entry in reversed(history):
            cur, orig = entry.get("new", ""), entry.get("old", "")
            try:
                if cur and orig and os.path.exists(cur) and not os.path.exists(orig):
                    os.makedirs(os.path.dirname(orig), exist_ok=True)
                    os.rename(cur, orig)
                    restored.append({"from": cur, "to": orig})
            except Exception as exc:
                errors.append({"from": cur, "error": str(exc)})
        try:
            os.remove(hp)
        except OSError:
            pass
        return {"restored": restored, "errors": errors}


def _register_settings_routes(app: FastAPI, jobs: JobManager) -> None:
    @app.get("/api/settings")
    def get_settings():
        cfg = load_settings_dict()
        presets = {"Clean": cfg.get("clean_words", []), "DreamClean": cfg.get("dreamclean_words", [])}
        for k, v in (cfg.get("custom_presets") or {}).items():
            presets[k] = v
        return {"settings": cfg, "presets": presets}

    @app.put("/api/settings")
    def update_settings(req: SettingsUpdateRequest):
        updated = save_settings_dict(req.updates)
        if "watch_folder" in req.updates or "watch_folder_enabled" in req.updates:
            jobs.sync_watch_folder()
        return {"settings": updated}

    @app.post("/api/settings/presets")
    def save_preset(req: PresetSaveRequest):
        name = req.name.strip()
        if not name:
            raise HTTPException(status_code=400, detail="Preset name is required.")
        cfg = load_settings_dict()
        if name == "Clean":
            cfg["clean_words"] = req.words
        elif name == "DreamClean":
            cfg["dreamclean_words"] = req.words
        else:
            cp = dict(cfg.get("custom_presets") or {})
            cp[name] = req.words
            cfg["custom_presets"] = cp
        save_settings_dict(cfg)
        return {"ok": True}

    @app.delete("/api/settings/presets/{name}")
    def delete_preset(name: str):
        if name in ("Clean", "DreamClean"):
            raise HTTPException(status_code=400, detail="Built-in presets cannot be deleted.")
        cfg = load_settings_dict()
        cp = dict(cfg.get("custom_presets") or {})
        cp.pop(name, None)
        cfg["custom_presets"] = cp
        save_settings_dict(cfg)
        return {"ok": True}

    @app.post("/api/settings/test-discord")
    def test_discord(req: DiscordTestRequest):
        url = req.webhook_url.strip()
        valid_prefixes = (
            "https://discord.com/api/webhooks/",
            "https://discordapp.com/api/webhooks/",
            "https://ptb.discord.com/api/webhooks/",
            "https://canary.discord.com/api/webhooks/",
        )
        if not url.startswith(valid_prefixes):
            raise HTTPException(status_code=400, detail="URL does not look like a valid Discord webhook.")
        send_discord_async(url, "MovieMuter Pro — Test Notification", "Your Discord webhook is connected!")
        return {"sent": True}

    @app.post("/api/settings/test-media-server")
    def test_media_server(req: MediaServerTestRequest):
        base = req.url.strip().rstrip("/")
        if not base:
            raise HTTPException(status_code=400, detail="Server URL is required.")
        if not base.startswith(("http://", "https://")):
            base = "http://" + base
        tok = req.token.strip()
        try:
            if req.server_type == "plex":
                r = urllib.request.Request(f"{base}/identity", headers={"X-Plex-Token": tok, "Accept": "application/json"})
            elif req.server_type == "jellyfin":
                r = urllib.request.Request(f"{base}/System/Info/Public", headers={"X-Emby-Token": tok})
            else:
                raise HTTPException(status_code=400, detail="Unsupported server_type.")
            with urllib.request.urlopen(r, timeout=5) as resp:
                return {"ok": resp.status < 400, "status": resp.status}
        except Exception as exc:
            raise HTTPException(status_code=502, detail=str(exc))


def _register_system_routes(app: FastAPI, jobs: JobManager) -> None:
    @app.get("/api/updates/check")
    def updates_check():
        return update_checker.check_for_updates()

    @app.post("/api/updates/download")
    def updates_download(req: UpdateDownloadRequest):
        if not jobs.start_update_download(req.url, sha256=req.sha256):
            raise HTTPException(status_code=409, detail="Another job is currently running.")
        return {"started": True}

    @app.post("/api/updates/launch")
    def updates_launch(req: OpenPathRequest):
        if not os.path.isfile(req.path):
            raise HTTPException(status_code=404, detail="Installer not found.")
        update_checker.launch_installer(req.path)
        return {"launched": True}

    @app.get("/api/logs/session")
    def get_session_log():
        p = os.path.join(engine_shared.get_logs_dir(), "last_session.log")
        if not os.path.isfile(p):
            return {"content": ""}
        with open(p, "r", encoding="utf-8", errors="replace") as f:
            lines = f.readlines()[-400:]
        return {"content": "".join(lines), "path": p}

    @app.post("/api/shell/open")
    def shell_open(req: OpenPathRequest):
        target = req.path.strip()
        if not target or not os.path.exists(target):
            raise HTTPException(status_code=404, detail="Path does not exist.")
        if req.reveal and os.name == "nt":
            subprocess.Popen(["explorer", "/select,", os.path.normpath(target)], creationflags=engine_shared.SUBPROCESS_FLAGS)
        elif hasattr(os, "startfile"):
            os.startfile(target)
        return {"ok": True}


def register_tools_routes(app: FastAPI, jobs: JobManager) -> None:
    """Register subtitle, renamer, settings, update, log, and shell routes."""
    _register_subtitle_routes(app, jobs)
    _register_renamer_routes(app)
    _register_settings_routes(app, jobs)
    _register_system_routes(app, jobs)
