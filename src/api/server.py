"""FastAPI application exposing the classroom focus API + dashboard."""

from __future__ import annotations

import logging
import threading
import time
from typing import Any, Dict, Generator, List, Optional

from core.config import Config

logger = logging.getLogger(__name__)

_DASHBOARD_PATH = Config.UI_DIR / "dashboard.html"


class AppState:
    """Shared state between the API and the running pipeline."""

    def __init__(self):
        self.pipeline = None
        self.source: Optional[object] = None
        self.mode: str = "idle"  # idle | stream | offline
        self.error: Optional[str] = None
        self.started_at: Optional[float] = None
        self.frames_seen: int = 0
        self.last_live: Dict[str, Any] = {}
        self.blur_faces: bool = False
        self._preview_jpeg: Optional[bytes] = None
        self._preview_version: int = 0
        self._preview_cond = threading.Condition()
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()

    def ensure_pipeline(self, reset: bool = False):
        if self.pipeline is None:
            from pipeline.focus_pipeline import FocusPipeline

            self.pipeline = FocusPipeline()
        if reset:
            self.pipeline.reset()
            self.frames_seen = 0
            self.last_live = {}
            self.error = None
            self._set_preview(None)
        if not self.pipeline._running:
            self.pipeline.start()
        return self.pipeline

    def _set_preview(self, jpeg: Optional[bytes]):
        with self._preview_cond:
            self._preview_jpeg = jpeg
            self._preview_version += 1
            self._preview_cond.notify_all()

    def _on_frame(self, result):
        self.frames_seen = result.frame_index + 1
        states = result.states or []
        counts = {"engaged": 0, "neutral": 0, "distracted": 0}
        score_sum = 0.0
        for st in states:
            counts[st.state] = counts.get(st.state, 0) + 1
            score_sum += st.engagement_score
        n = len(states)
        snap = result.snapshot
        self.last_live = {
            "timestamp": result.timestamp,
            "frame_index": result.frame_index,
            "n_people": n,
            "mean_engagement": round(score_sum / n, 3) if n else 0.0,
            "engaged": counts["engaged"],
            "neutral": counts["neutral"],
            "distracted": counts["distracted"],
            "snapshot": snap.__dict__ if snap is not None else None,
        }

    def start_stream(
        self,
        source,
        max_frames: int = 0,
        target_fps: Optional[float] = None,
        blur_faces: Optional[bool] = None,
    ) -> Dict[str, Any]:
        from modules.ingestion.stream import resolve_source

        with self._lock:
            if self._thread and self._thread.is_alive():
                return {"started": False, "reason": "already_running"}
            if self.mode == "browser":
                return {"started": False, "reason": "browser_session_active"}

            if blur_faces is not None:
                self.blur_faces = bool(blur_faces)

            resolved = resolve_source(source)
            pipe = self.ensure_pipeline(reset=True)
            pipe.on_frame = self._on_frame
            self.source = resolved
            is_cam = _looks_like_camera(resolved)
            self.mode = "stream" if is_cam else "offline"
            self.started_at = time.time()
            self.error = None

            # Smoother live preview for webcam; keep lighter FPS for offline clips.
            fps = target_fps
            if fps is None or fps <= 0:
                fps = 8.0 if is_cam else float(pipe.cfg.target_fps or Config.FRAME_RATE_FPS)

            def _run():
                try:
                    from modules.ingestion.stream import FrameSampler
                    from api.preview import annotate_preview, encode_jpeg

                    sampler = FrameSampler(
                        source=resolved,
                        target_fps=fps,
                        max_frames=max_frames or 0,
                    )
                    for frame in sampler:
                        if pipe is None or not pipe._running:
                            break
                        # Keep a preview copy before the pipeline zeroes the buffer.
                        preview_src = frame.image.copy()
                        result = pipe.process_frame(
                            frame.index, frame.timestamp, frame.image
                        )
                        annotated = annotate_preview(
                            preview_src,
                            result.overlays,
                            blur_faces=self.blur_faces,
                        )
                        jpeg = encode_jpeg(annotated)
                        if jpeg:
                            self._set_preview(jpeg)
                    try:
                        pipe.trend.analyze()
                    except Exception:
                        pass
                except Exception as e:
                    self.error = str(e)
                    logger.exception("Stream thread failed: %s", e)
                finally:
                    self.mode = "idle"
                    if pipe is not None:
                        pipe._running = False

            self._thread = threading.Thread(target=_run, daemon=True)
            self._thread.start()
            return {
                "started": True,
                "source": str(resolved),
                "mode": self.mode,
                "target_fps": fps,
                "blur_faces": self.blur_faces,
            }

    def start_browser_session(self, blur_faces: Optional[bool] = None) -> Dict[str, Any]:
        """Session driven by browser getUserMedia frames (no OpenCV camera)."""
        with self._lock:
            if self._thread and self._thread.is_alive():
                return {"started": False, "reason": "already_running"}
            if blur_faces is not None:
                self.blur_faces = bool(blur_faces)
            pipe = self.ensure_pipeline(reset=True)
            pipe.on_frame = self._on_frame
            self.source = "browser"
            self.mode = "browser"
            self.started_at = time.time()
            self.error = None
            self._browser_frame_index = 0
            return {
                "started": True,
                "source": "browser",
                "mode": "browser",
                "blur_faces": self.blur_faces,
            }

    def process_browser_frame(self, jpeg_bytes: bytes) -> Dict[str, Any]:
        """Decode a browser-uploaded JPEG, run the pipeline, update preview."""
        import cv2
        import numpy as np
        from api.preview import annotate_preview, encode_jpeg

        if self.mode != "browser" or self.pipeline is None or not self.pipeline._running:
            return {"ok": False, "error": "No active browser session. Click Start browser webcam."}

        arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
        image = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if image is None:
            return {"ok": False, "error": "Could not decode frame"}

        preview_src = image.copy()
        idx = getattr(self, "_browser_frame_index", 0)
        self._browser_frame_index = idx + 1
        result = self.pipeline.process_frame(idx, time.time(), image)
        annotated = annotate_preview(
            preview_src, result.overlays, blur_faces=self.blur_faces
        )
        jpeg = encode_jpeg(annotated)
        if jpeg:
            self._set_preview(jpeg)

        return {
            "ok": True,
            "frame_index": idx,
            "n_people": len(result.states),
            "states": [
                {
                    "track_id": s.track_id,
                    "state": s.state,
                    "engagement_score": s.engagement_score,
                    "confidence": s.confidence,
                }
                for s in result.states
            ],
            "live": self.last_live,
        }

    def stop_stream(self) -> Dict[str, Any]:
        with self._lock:
            if self.pipeline is not None:
                self.pipeline._running = False
                try:
                    self.pipeline.trend.analyze()
                except Exception:
                    pass
            self.mode = "idle"
            return {"stopped": True}

    def reset_session(self) -> Dict[str, Any]:
        with self._lock:
            if self._thread and self._thread.is_alive():
                if self.pipeline is not None:
                    self.pipeline._running = False
                self._thread.join(timeout=2.0)
            if self.pipeline is not None:
                self.pipeline.reset()
                self.pipeline._running = False
            self.source = None
            self.mode = "idle"
            self.error = None
            self.started_at = None
            self.frames_seen = 0
            self.last_live = {}
            self._browser_frame_index = 0
            self._set_preview(None)
            return {"reset": True}

    def report(self) -> dict:
        if self.pipeline is None:
            return {
                "summary": {},
                "series": [],
                "change_points": [],
                "insights": [],
                "privacy": {},
                "trend_points": [],
            }
        try:
            self.pipeline.trend.analyze()
        except Exception:
            pass
        return self.pipeline.report()

    def status(self) -> dict:
        thread_running = bool(
            self._thread and self._thread.is_alive() and self.pipeline and self.pipeline._running
        )
        browser_running = bool(
            self.mode == "browser" and self.pipeline is not None and self.pipeline._running
        )
        running = thread_running or browser_running
        model_path = Config.ENGAGEMENT_MODEL_PATH
        uses_model = False
        if self.pipeline is not None:
            uses_model = self.pipeline.classifier.uses_model
        elif model_path.exists():
            uses_model = True

        elapsed = None
        if self.started_at is not None and running:
            elapsed = round(time.time() - self.started_at, 1)
        elif self.started_at is not None and self.frames_seen:
            elapsed = round(time.time() - self.started_at, 1)

        return {
            "running": running,
            "mode": self.mode if running else "idle",
            "source": str(self.source) if self.source is not None else None,
            "uses_model": uses_model,
            "model_path": str(model_path),
            "model_exists": model_path.exists(),
            "frames_seen": self.frames_seen,
            "elapsed_sec": elapsed,
            "error": self.error,
            "project": Config.PROJECT_NAME,
            "code_name": Config.CODE_NAME,
            "version": Config.VERSION,
            "blur_faces": self.blur_faces,
            "has_preview": self._preview_jpeg is not None,
            "privacy": {
                "store_raw_frames": Config.STORE_RAW_FRAMES,
                "blur_on_save": Config.BLUR_FACES_ON_SAVE,
                "identity_storage": "none",
                "audit_log": Config.AUDIT_LOG,
                "preview_ephemeral": True,
            },
            "live": self.last_live,
        }

    def iter_mjpeg(self) -> Generator[bytes, None, None]:
        """Yield multipart MJPEG frames for the dashboard <img> stream."""
        boundary = b"--frame"
        last_version = -1
        idle = _placeholder_jpeg()
        while True:
            with self._preview_cond:
                if self._preview_version == last_version:
                    self._preview_cond.wait(timeout=0.5)
                jpeg = self._preview_jpeg
                version = self._preview_version
            if jpeg is None:
                jpeg = idle
            if version != last_version or jpeg is idle:
                last_version = version
                yield (
                    boundary
                    + b"\r\nContent-Type: image/jpeg\r\nContent-Length: "
                    + str(len(jpeg)).encode()
                    + b"\r\n\r\n"
                    + jpeg
                    + b"\r\n"
                )
            # Stop generator only when client disconnects (handled by Starlette).
            running = bool(self._thread and self._thread.is_alive())
            if not running and self._preview_jpeg is None:
                # Keep placeholder ticking slowly while idle.
                time.sleep(0.4)

    def list_samples(self, limit: int = 12) -> List[dict]:
        root = Config.INPUT_DIR / "DAiSEE" / "DataSet" / "Test"
        samples: List[dict] = []
        if not root.exists():
            return samples
        for avi in sorted(root.rglob("*.avi")):
            samples.append(
                {
                    "id": avi.stem,
                    "path": str(avi),
                    "label": avi.stem,
                }
            )
            if len(samples) >= limit:
                break
        return samples


def _looks_like_camera(source) -> bool:
    if isinstance(source, int):
        return True
    s = str(source)
    if s.isdigit():
        return True
    if s.startswith("/dev/video"):
        return True
    if s.startswith("rtsp://") or s.startswith("http://") or s.startswith("https://"):
        return True
    return False


def _placeholder_jpeg() -> bytes:
    import cv2
    import numpy as np
    from api.preview import encode_jpeg

    img = np.zeros((360, 640, 3), dtype=np.uint8)
    img[:] = (28, 21, 7)  # dark ink BGR
    cv2.putText(
        img, "FOCUS LAB", (210, 160),
        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (182, 196, 46), 2, cv2.LINE_AA,
    )
    cv2.putText(
        img, "Start webcam or a sample to see live preview", (90, 210),
        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (171, 176, 143), 1, cv2.LINE_AA,
    )
    return encode_jpeg(img, quality=70) or b""


STATE = AppState()


def _load_dashboard() -> str:
    if _DASHBOARD_PATH.exists():
        return _DASHBOARD_PATH.read_text(encoding="utf-8")
    return "<html><body><h1>Dashboard not found</h1></body></html>"


def create_app():
    from fastapi import FastAPI
    from fastapi.responses import HTMLResponse
    from fastapi.staticfiles import StaticFiles
    from api import routes

    app = FastAPI(title=Config.PROJECT_NAME, version=Config.VERSION)
    app.state.app_state = STATE
    app.include_router(routes.router)

    @app.get("/", response_class=HTMLResponse)
    def dashboard():
        return _load_dashboard()

    assets = Config.UI_DIR / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    if any(assets.iterdir()):
        app.mount("/assets", StaticFiles(directory=str(assets)), name="assets")

    return app


def serve(host: str = Config.API_HOST, port: int = Config.API_PORT):
    import uvicorn

    app = create_app()
    logger.info("Serving API on %s:%s", host, port)
    uvicorn.run(app, host=host, port=port)
