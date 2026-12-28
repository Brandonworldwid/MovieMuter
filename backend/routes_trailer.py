"""REST API routes for Trailer Studio (zero reverse import of backend.api)."""

import os

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse

import trailer_engine
from backend.jobs import JobManager
from backend.schemas import TrailerAnalyzeRequest, TrailerRenderRequest


def register_trailer_routes(app: FastAPI, jobs: JobManager) -> None:
    """Register /api/trailer/* endpoints on app."""

    @app.get("/api/trailer/cache")
    def tr_cache(path: str = Query(...)):
        if not path or not os.path.isfile(path):
            raise HTTPException(status_code=404, detail="Video file not found.")
        cached = trailer_engine.load_cached_storyboard(path)
        if not cached:
            return {"found": False, "storyboard": None}
        return {"found": True, "storyboard": cached}

    @app.post("/api/trailer/analyze")
    def tr_analyze(req: TrailerAnalyzeRequest):
        if not req.video_path or not os.path.isfile(req.video_path):
            raise HTTPException(status_code=404, detail="Video file not found.")
        if not jobs.start_trailer_analyze(req.model_dump()):
            raise HTTPException(status_code=409, detail="Another job is currently running.")
        return {"started": True}

    @app.post("/api/trailer/render")
    def tr_render(req: TrailerRenderRequest):
        if not req.video_path or not os.path.isfile(req.video_path):
            raise HTTPException(status_code=404, detail="Video file not found.")
        if not req.clips:
            raise HTTPException(status_code=400, detail="Storyboard must contain at least one clip.")
        if req.music_path and not os.path.isfile(req.music_path):
            raise HTTPException(status_code=404, detail="Background music file not found.")
        if not jobs.start_trailer_render(req.model_dump()):
            raise HTTPException(status_code=409, detail="Another job is currently running.")
        return {"started": True}

    @app.get("/api/trailer/thumb/{filename}")
    def tr_thumb(filename: str):
        safe_path = trailer_engine.resolve_safe_thumb_path(filename)
        if not safe_path:
            raise HTTPException(status_code=400, detail="Invalid thumbnail filename.")
        if not os.path.isfile(safe_path):
            raise HTTPException(status_code=404, detail="Thumbnail not found.")
        return FileResponse(safe_path, media_type="image/jpeg", headers={"Cache-Control": "no-store"})
