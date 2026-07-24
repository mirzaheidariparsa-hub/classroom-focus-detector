"""Posture (slouch) estimation from pose landmarks.

Slouch is approximated by the vertical drop of the shoulder midpoint relative
to the ear/nose line, normalized by shoulder width. A larger positive value
means more slouched. Falls back to 0 when pose landmarks are unavailable.
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

# MediaPipe Pose landmark indices.
_NOSE = 0
_LEFT_SHOULDER = 11
_RIGHT_SHOULDER = 12
_LEFT_EAR = 7
_RIGHT_EAR = 8


def estimate_posture(pose_landmarks: Optional[np.ndarray]) -> float:
    """Return a normalized slouch score in roughly [0, ~0.4]."""
    if pose_landmarks is None or pose_landmarks.shape[0] <= _RIGHT_SHOULDER:
        return 0.0

    lm = pose_landmarks[:, :2]
    nose = lm[_NOSE]
    l_sh = lm[_LEFT_SHOULDER]
    r_sh = lm[_RIGHT_SHOULDER]
    l_ear = lm[_LEFT_EAR]
    r_ear = lm[_RIGHT_EAR]

    if np.any(np.isnan(nose)) or np.any(np.isnan(l_sh)) or np.any(np.isnan(r_sh)):
        return 0.0

    shoulder_mid = (l_sh + r_sh) / 2.0
    shoulder_w = np.linalg.norm(r_sh - l_sh) + 1e-6
    ear_mid = (l_ear + r_ear) / 2.0
    if np.any(np.isnan(ear_mid)):
        ear_mid = nose

    # Vertical distance (normalized image coords, y downward) between ear line
    # and shoulder line, normalized by shoulder width.
    drop = float((shoulder_mid[1] - ear_mid[1]) / shoulder_w)
    return drop
