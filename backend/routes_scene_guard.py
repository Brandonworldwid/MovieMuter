"""REST API routes for Visual Scene Guard (zero reverse import of backend.api)."""

import os

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse

import scene_guard_engine
from backend.jobs import JobManager
from backend.schemas import SceneGuardApplyRequest, SceneGuardScanRequest


def register_scene_guard_routes(app: FastAPI, jobs: JobManager) -> None:
    """Register /api/scene-guard/* endpoints on app."""

    @app.get("/api/scene-guard/status")
    def sg_status():
        return scene_guard_engine.get_status()

    @app.get("/api/scene-guard/scan-cache")
    def sg_scan_cache(path: str = Query(...)):
        if not path or not os.path.isfile(path):
            raise HTTPException(status_code=404, detail="Video file not found.")
        cached = scene_guard_engine.load_cached_scan(path)
        if not cached:
            return {"found": False, "scan": None}
        return {"found": True, "scan": cached}

    @app.post("/api/scene-guard/scan")
    def sg_scan(req: SceneGuardScanRequest):
        if not req.video_path or not os.path.isfile(req.video_path):
            raise HTTPException(status_code=404, detail="Video file not found.")
        if not jobs.start_scene_guard_scan(req.model_dump()):
            raise HTTPException(status_code=409, detail="Another job is currently running.")
        return {"started": True}

    @app.post("/api/scene-guard/apply")
    def sg_apply(req: SceneGuardApplyRequest):
        if not req.video_path or not os.path.isfile(req.video_path):
            raise HTTPException(status_code=404, detail="Video file not found.")
        if not jobs.start_scene_guard_apply(req.model_dump()):
            raise HTTPException(status_code=409, detail="Another job is currently running.")
        return {"started": True}

    @app.get("/api/scene-guard/thumb/{filename}")
    def sg_thumb(filename: str):
        safe_path = scene_guard_engine.resolve_safe_thumb_path(filename)
        if not safe_path:
            raise HTTPException(status_code=400, detail="Invalid thumbnail filename.")
        if not os.path.isfile(safe_path):
            raise HTTPException(status_code=404, detail="Thumbnail not found.")
        return FileResponse(safe_path, media_type="image/jpeg", headers={"Cache-Control": "no-store"})
