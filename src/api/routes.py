"""HTTP API routes for the Classroom Focus Detector."""

from __future__ import annotations

import logging

from fastapi import APIRouter, File, Request, UploadFile
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api")


class StartRequest(BaseModel):
    source: str = "0"
    max_frames: int = Field(0, ge=0, description="0 = unlimited")
    target_fps: float = Field(0, ge=0, description="0 = auto (8 for cam, config for files)")
    blur_faces: bool = False


class PreviewOptions(BaseModel):
    blur_faces: bool = False


class BrowserStartRequest(BaseModel):
    blur_faces: bool = False


@router.get("/health")
def health():
    return {"status": "ok"}


@router.get("/cameras")
def cameras():
    from modules.ingestion.stream import list_cameras

    cams = list_cameras()
    return {
        "cameras": cams,
        "count": len(cams),
        "hint": (
            "No OpenCV camera found. Use dashboard «Browser webcam» "
            "(browser asks for permission)."
            if not cams
            else "OpenCV can open these camera indices."
        ),
    }


@router.post("/stream/start")
def stream_start(req: StartRequest, request: Request):
    state = request.app.state.app_state
    return state.start_stream(
        req.source,
        max_frames=req.max_frames,
        target_fps=req.target_fps or None,
        blur_faces=req.blur_faces,
    )


@router.post("/browser/start")
def browser_start(req: BrowserStartRequest, request: Request):
    state = request.app.state.app_state
    return state.start_browser_session(blur_faces=req.blur_faces)


@router.post("/browser/frame")
async def browser_frame(request: Request, file: UploadFile = File(...)):
    state = request.app.state.app_state
    data = await file.read()
    return state.process_browser_frame(data)


@router.post("/stream/stop")
def stream_stop(request: Request):
    state = request.app.state.app_state
    return state.stop_stream()


@router.post("/session/reset")
def session_reset(request: Request):
    state = request.app.state.app_state
    return state.reset_session()


@router.post("/preview/options")
def preview_options(req: PreviewOptions, request: Request):
    state = request.app.state.app_state
    state.blur_faces = bool(req.blur_faces)
    return {"blur_faces": state.blur_faces}


@router.get("/preview/stream")
def preview_stream(request: Request):
    """MJPEG stream for the dashboard live view."""
    state = request.app.state.app_state

    return StreamingResponse(
        state.iter_mjpeg(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@router.get("/preview/frame.jpg")
def preview_frame(request: Request):
    state = request.app.state.app_state
    jpeg = state._preview_jpeg
    if not jpeg:
        from api.server import _placeholder_jpeg

        jpeg = _placeholder_jpeg()
    return Response(content=jpeg, media_type="image/jpeg")


@router.get("/report")
def report(request: Request):
    state = request.app.state.app_state
    return state.report()


@router.get("/status")
def status(request: Request):
    state = request.app.state.app_state
    return state.status()


@router.get("/live")
def live(request: Request):
    state = request.app.state.app_state
    st = state.status()
    return {
        "running": st["running"],
        "mode": st["mode"],
        "frames_seen": st["frames_seen"],
        "elapsed_sec": st["elapsed_sec"],
        "live": st.get("live") or {},
        "error": st.get("error"),
        "has_preview": st.get("has_preview"),
    }


@router.get("/samples")
def samples(request: Request, limit: int = 12):
    state = request.app.state.app_state
    return {"samples": state.list_samples(limit=min(limit, 40))}


@router.get("/export/json")
def export_json(request: Request):
    state = request.app.state.app_state
    report = state.report()
    return JSONResponse(
        content=report,
        headers={"Content-Disposition": "attachment; filename=focus_report.json"},
    )
