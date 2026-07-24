"""Live preview rendering for the competition dashboard.

Preview frames are kept only in memory (latest JPEG) and never written to disk.
Face regions can optionally be blurred for privacy demos.
"""

from __future__ import annotations

from typing import Iterable, Optional, Tuple

import cv2
import numpy as np


def _as_bgr_color(state: str) -> Tuple[int, int, int]:
    # Convert intended RGB tuples to BGR for OpenCV drawing.
    rgb = {
        "engaged": (123, 211, 137),
        "neutral": (240, 162, 2),
        "distracted": (239, 93, 96),
    }.get(state, (46, 196, 182))
    return (rgb[2], rgb[1], rgb[0])


def blur_bboxes(image: np.ndarray, bboxes: Iterable[tuple], ksize: int = 51) -> np.ndarray:
    out = image
    for bbox in bboxes:
        x, y, w, h = [int(v) for v in bbox]
        x, y = max(0, x), max(0, y)
        sub = out[y:y + h, x:x + w]
        if sub.size:
            k = ksize if ksize % 2 == 1 else ksize + 1
            out[y:y + h, x:x + w] = cv2.GaussianBlur(sub, (k, k), 30)
    return out


def annotate_preview(
    image: np.ndarray,
    overlays: Iterable,
    blur_faces: bool = False,
    max_width: int = 960,
) -> np.ndarray:
    """Return an annotated copy suitable for dashboard streaming."""
    frame = image.copy()
    overlay_list = list(overlays or [])

    if blur_faces and overlay_list:
        blur_bboxes(frame, [o.bbox for o in overlay_list])

    for o in overlay_list:
        x, y, w, h = [int(v) for v in o.bbox]
        color = _as_bgr_color(getattr(o, "state", "neutral"))
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        label = f"#{getattr(o, 'track_id', '?')} {getattr(o, 'state', '?')}"
        score = getattr(o, "engagement_score", None)
        if score is not None:
            label += f" {float(score):.2f}"
        ty = max(22, y - 8)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.rectangle(frame, (x, ty - th - 8), (x + tw + 10, ty + 4), color, -1)
        cv2.putText(
            frame, label, (x + 5, ty - 2),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (20, 20, 20), 1, cv2.LINE_AA,
        )

    # HUD strip
    h, w = frame.shape[:2]
    cv2.rectangle(frame, (0, 0), (w, 34), (7, 21, 28), -1)
    cv2.putText(
        frame, "FOCUS LAB  ·  live preview  ·  not stored",
        (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (46, 196, 182), 1, cv2.LINE_AA,
    )

    if max_width and w > max_width:
        scale = max_width / float(w)
        frame = cv2.resize(frame, (max_width, int(h * scale)), interpolation=cv2.INTER_AREA)
    return frame


def encode_jpeg(image: np.ndarray, quality: int = 75) -> Optional[bytes]:
    ok, buf = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return None
    return buf.tobytes()
