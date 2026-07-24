"""Gaze direction estimation.

We approximate gaze from the iris-to-eye-corner geometry available in
MediaPipe FaceMesh (with refined landmarks). When iris landmarks are
unavailable we fall back to head yaw as a gaze proxy. The output is a
horizontal/vertical gaze offset in degrees relative to "looking straight
ahead", plus a boolean ``looking_forward``.
"""

from __future__ import annotations

import logging
import math
from typing import Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# FaceMesh iris indices (refined landmarks).
_LEFT_IRIS = 468
_RIGHT_IRIS = 473
_LEFT_EYE_CORNERS = (33, 133)   # outer, inner
_RIGHT_EYE_CORNERS = (362, 263)


def estimate_gaze(
    face_landmarks: Optional[np.ndarray],
    image_size: Tuple[int, int],
    gaze_center_tol_deg: float = 18.0,
) -> Tuple[float, float, bool]:
    """Return (horizontal_deg, vertical_deg, looking_forward).

    ``face_landmarks`` is normalized (x, y, z). If iris landmarks are missing
    or the array is too short, returns (0,0,False).
    """
    if face_landmarks is None or face_landmarks.shape[0] < 474:
        return 0.0, 0.0, False

    w, h = image_size
    # Iris centers.
    li = face_landmarks[_LEFT_IRIS][:2] * np.array([w, h])
    ri = face_landmarks[_RIGHT_IRIS][:2] * np.array([w, h])

    # Eye corner midpoints.
    l_corners = face_landmarks[list(_LEFT_EYE_CORNERS)][:, :2] * np.array([w, h])
    r_corners = face_landmarks[list(_RIGHT_EYE_CORNERS)][:, :2] * np.array([w, h])
    l_center = l_corners.mean(axis=0)
    r_center = r_corners.mean(axis=0)

    # Horizontal gaze offset: how far the iris is from the eye-center, relative
    # to eye width. Positive = looking right, negative = looking left.
    l_eye_w = np.linalg.norm(l_corners[1] - l_corners[0]) + 1e-6
    r_eye_w = np.linalg.norm(r_corners[1] - r_corners[0]) + 1e-6
    h_off = ((li[0] - l_center[0]) / l_eye_w + (ri[0] - r_center[0]) / r_eye_w) / 2.0
    # Vertical: iris above/below eye center.
    v_off = ((li[1] - l_center[1]) / l_eye_w + (ri[1] - r_center[1]) / r_eye_w) / 2.0

    # Convert normalized offsets to an approximate angle (empirical scale).
    h_deg = float(np.clip(h_off * 55.0, -90, 90))
    v_deg = float(np.clip(v_off * -55.0, -90, 90))  # image y is downward
    looking_forward = (abs(h_deg) <= gaze_center_tol_deg and abs(v_deg) <= gaze_center_tol_deg)
    return h_deg, v_deg, looking_forward
