"""Head-pose estimation via solvePnP.

Given 2D facial image points and a generic 3D head model, estimate yaw /
pitch / roll. These angles are the strongest single signal for "is the
student looking at the board/teacher vs. elsewhere".
"""

from __future__ import annotations

import logging
from typing import Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)


def estimate_head_pose(
    image_points: np.ndarray,
    model_points: np.ndarray,
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray,
) -> Tuple[Optional[np.ndarray], Tuple[float, float, float]]:
    """Return (rotation_vector, (yaw, pitch, roll)) in degrees.

    Uses solvePnP. On failure returns (None, (0,0,0)).
    """
    success, rvec, tvec = cv2.solvePnP(
        model_points, image_points, camera_matrix, dist_coeffs, flags=cv2.SOLVEPNP_ITERATIVE
    )
    if not success:
        return None, (0.0, 0.0, 0.0)

    rmat, _ = cv2.Rodrigues(rvec)
    # Decompose rotation matrix to Euler angles (YXZ convention -> yaw/pitch/roll).
    sy = np.sqrt(rmat[2, 1] ** 2 + rmat[2, 2] ** 2)
    pitch = float(np.degrees(np.arctan2(-rmat[2, 0], sy)))
    yaw = float(np.degrees(np.arctan2(rmat[1, 0], rmat[0, 0])))
    roll = float(np.degrees(np.arctan2(-rmat[2, 1], rmat[2, 2])))
    return rvec, (yaw, pitch, roll)


def default_camera_matrix(width: int, height: int) -> np.ndarray:
    """A reasonable default intrinsics matrix when calibration is unavailable."""
    focal = width
    cx, cy = width / 2.0, height / 2.0
    return np.array(
        [[focal, 0, cx], [0, focal, cy], [0, 0, 1]], dtype=np.float64
    )
