"""Stream ingestion with low-FPS frame sampling.

Privacy + compute saving: we do not pull 30 fps through the pipeline. A
target frame rate (default 1.5 fps) decouples inference cadence from the
camera's native rate. Frames are yielded as numpy arrays and are never
written to disk by this layer — that decision belongs to the privacy guard.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, List, Optional, Tuple

import cv2
import numpy as np

from core.config import Config

logger = logging.getLogger(__name__)


@dataclass
class Frame:
    index: int
    timestamp: float
    image: np.ndarray


def resolve_source(arg: Optional[str]) -> object:
    """Resolve a CLI/API source argument into a device index or path/URL.

    Critical: JSON/API always sends ``\"0\"`` as a string. OpenCV treats a
    string as a *filename*, so we must convert digit strings to ``int``.
    """
    if arg is None or arg == "":
        return Config.DEFAULT_DEVICE
    if isinstance(arg, int):
        return arg
    s = str(arg).strip()
    if s.isdigit():
        return int(s)
    if s.startswith("/dev/video") and s.replace("/dev/video", "").isdigit():
        return int(s.replace("/dev/video", ""))
    if s.startswith(("rtsp://", "http://", "https://")):
        return s
    p = Path(s)
    if p.exists():
        return str(p.resolve())
    return s


def list_cameras(max_index: int = 6) -> List[dict]:
    """Probe local camera indices that OpenCV can open."""
    found: List[dict] = []
    for idx in range(max_index):
        cap = _open_capture(idx)
        if cap is None:
            continue
        ok, frame = cap.read()
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        cap.release()
        found.append(
            {
                "index": idx,
                "label": f"Camera {idx}",
                "opened": True,
                "grabbed": bool(ok and frame is not None),
                "size": [w, h] if w and h else None,
            }
        )
    return found


def _open_capture(source) -> Optional[cv2.VideoCapture]:
    """Try several OpenCV backends / device paths for a camera index."""
    candidates: List[Tuple[object, Optional[int]]] = []
    if isinstance(source, int) or (isinstance(source, str) and str(source).isdigit()):
        idx = int(source)
        candidates.extend(
            [
                (idx, getattr(cv2, "CAP_V4L2", None)),
                (idx, getattr(cv2, "CAP_ANY", None)),
                (idx, None),
                (f"/dev/video{idx}", getattr(cv2, "CAP_V4L2", None)),
                (f"/dev/video{idx}", None),
            ]
        )
    else:
        candidates.append((source, None))

    for src, backend in candidates:
        try:
            cap = cv2.VideoCapture(src) if backend is None else cv2.VideoCapture(src, backend)
        except Exception as e:
            logger.debug("VideoCapture(%s, %s) raised: %s", src, backend, e)
            continue
        if cap is not None and cap.isOpened():
            # Warm up a couple of grabs — some webcams need it.
            for _ in range(3):
                ok, _frame = cap.read()
                if ok:
                    break
            if ok:
                return cap
            cap.release()
    return None


class StreamSource:
    """Thin wrapper around an OpenCV video capture."""

    def __init__(self, source):
        self._source = source
        self._cap: Optional[cv2.VideoCapture] = None

    def open(self) -> bool:
        self._cap = _open_capture(self._source)
        if self._cap is None:
            logger.error(
                "Could not open stream source: %s "
                "(no /dev/video device, busy camera, or permission denied)",
                self._source,
            )
            return False
        return True

    def read(self):
        if self._cap is None:
            return False, None
        return self._cap.read()

    def release(self):
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    @property
    def native_fps(self) -> float:
        if self._cap is None:
            return 0.0
        return float(self._cap.get(cv2.CAP_PROP_FPS) or 0.0)


class FrameSampler:
    """Reads frames from a source and yields them at a target frame rate.

    Parameters
    ----------
    source:
        ``int`` device index, an RTSP/HTTP URL string, or a path to a video
        file. ``None`` creates a sampler that must be given a source later.
    target_fps:
        Desired sampling rate. Frames between samples are dropped.
    max_frames:
        Stop after this many sampled frames (0 = unlimited).
    """

    def __init__(
        self,
        source=None,
        target_fps: float = Config.FRAME_RATE_FPS,
        max_frames: int = Config.MAX_FRAMES,
    ):
        self.source = resolve_source(source) if isinstance(source, str) else source
        self.target_fps = float(target_fps)
        self.max_frames = int(max_frames)
        self._stream: Optional[StreamSource] = None

    # ------------------------------------------------------------------
    def open(self, source=None) -> "FrameSampler":
        if source is not None:
            self.source = resolve_source(source) if isinstance(source, str) else source
        if self.source is None:
            raise ValueError("No stream source provided to FrameSampler.")
        self._stream = StreamSource(self.source)
        if not self._stream.open():
            raise RuntimeError(
                f"Failed to open stream: {self.source}. "
                "On Linux check /dev/video0 exists and is not used by another app. "
                "Prefer dashboard 'Browser webcam' mode if server cannot access the camera."
            )
        logger.info(
            "Stream opened (source=%s, native_fps=%.2f, target_fps=%.2f)",
            self.source, self._stream.native_fps, self.target_fps,
        )
        return self

    # ------------------------------------------------------------------
    def __iter__(self) -> Iterator[Frame]:
        if self._stream is None:
            self.open()

        native_fps = self._stream.native_fps
        # If the source reports a usable fps, skip frames accordingly.
        # Otherwise fall back to wall-clock pacing (webcam case).
        use_skip = native_fps and native_fps > 0 and native_fps <= 120
        skip = max(1, int(round(native_fps / self.target_fps))) if use_skip else 1

        index = 0
        emitted = 0
        start = time.monotonic()
        interval = 1.0 / max(self.target_fps, 0.1)
        next_emit = start

        try:
            while True:
                ok, frame_img = self._stream.read()
                if not ok or frame_img is None:
                    break

                now = time.monotonic()
                emit = False
                if use_skip:
                    emit = (index % skip == 0)
                else:
                    if now >= next_emit:
                        emit = True
                        next_emit = now + interval

                if emit:
                    ts = time.time()
                    yield Frame(index=index, timestamp=ts, image=frame_img)
                    emitted += 1
                    if self.max_frames and emitted >= self.max_frames:
                        break

                index += 1
        finally:
            self.release()

    # ------------------------------------------------------------------
    def release(self):
        if self._stream is not None:
            self._stream.release()
            self._stream = None
