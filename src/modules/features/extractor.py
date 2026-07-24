"""Per-frame feature extraction orchestrator.

Combines gaze, head pose, posture, motion and phone-presence into a single
interpretable feature vector per detected person. The vector and its
human-readable breakdown are what the engagement classifier consumes and
what the dashboard surfaces as "why this score".
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from core.config import Config
from modules.detection.detector import Detection
from modules.features.gaze import estimate_gaze
from modules.features.head_pose import (
    default_camera_matrix,
    estimate_head_pose,
)
from modules.features.motion import MotionEstimator
from modules.features.objects import phone_presence_score
from modules.features.posture import estimate_posture

logger = logging.getLogger(__name__)

# Canonical, ordered feature names. The classifier and training pipeline must
# agree on this order.
FEATURE_NAMES = [
    "gaze_h_deg",
    "gaze_v_deg",
    "looking_forward",
    "head_yaw_deg",
    "head_pitch_deg",
    "head_roll_deg",
    "head_yaw_abs",
    "head_pitch_abs",
    "posture_slouch",
    "motion_mag",
    "phone_score",
    "face_visible",
]


@dataclass
class PersonFeatures:
    track_id: int
    bbox: tuple
    vector: np.ndarray
    breakdown: dict = field(default_factory=dict)


class FeatureExtractor:
    def __init__(self, motion_window: int = Config.MOTION_WINDOW):
        self.motion = MotionEstimator(window=motion_window)
        self._camera_matrix: Optional[np.ndarray] = None
        self._dist_coeffs = np.zeros((5, 1), dtype=np.float64)

    # ------------------------------------------------------------------
    def extract(
        self,
        image: np.ndarray,
        detections: List[Detection],
        track_map: Dict[int, int],
    ) -> List[PersonFeatures]:
        h, w = image.shape[:2]
        if self._camera_matrix is None:
            self._camera_matrix = default_camera_matrix(w, h)

        results: List[PersonFeatures] = []
        for det_idx, det in enumerate(detections):
            track_id = track_map.get(det_idx)
            if track_id is None:
                continue

            # --- Gaze ---
            gaze_h, gaze_v, looking_forward = estimate_gaze(
                det.face_landmarks, (w, h), Config.GAZE_CENTER_TOLERANCE_DEG
            )

            # --- Head pose ---
            if det.head_image_points is not None and det.head_model_points is not None:
                _, (yaw, pitch, roll) = estimate_head_pose(
                    det.head_image_points,
                    det.head_model_points,
                    self._camera_matrix,
                    self._dist_coeffs,
                )
            else:
                yaw = pitch = roll = 0.0

            # If gaze failed, use head yaw as a gaze proxy.
            if det.face_landmarks is None or det.face_landmarks.shape[0] < 474:
                gaze_h = yaw
                looking_forward = abs(yaw) <= Config.GAZE_CENTER_TOLERANCE_DEG

            # --- Posture ---
            slouch = estimate_posture(det.pose_landmarks)

            # --- Motion ---
            cx = det.bbox[0] + det.bbox[2] / 2.0
            cy = det.bbox[1] + det.bbox[3] / 2.0
            motion_mag = self.motion.update(track_id, np.array([cx, cy]))

            # --- Phone presence ---
            phone = phone_presence_score(image, det.bbox)

            face_visible = 1.0 if det.face_landmarks is not None else 0.0

            vector = np.array(
                [
                    gaze_h, gaze_v, float(looking_forward),
                    yaw, pitch, roll,
                    abs(yaw), abs(pitch),
                    slouch, motion_mag, phone, face_visible,
                ],
                dtype=np.float32,
            )

            breakdown = {
                "gaze_h_deg": round(gaze_h, 1),
                "gaze_v_deg": round(gaze_v, 1),
                "looking_forward": bool(looking_forward),
                "head_yaw_deg": round(yaw, 1),
                "head_pitch_deg": round(pitch, 1),
                "head_roll_deg": round(roll, 1),
                "posture_slouch": round(slouch, 3),
                "motion_mag": round(motion_mag, 2),
                "phone_score": round(phone, 2),
                "face_visible": bool(face_visible),
            }

            results.append(
                PersonFeatures(
                    track_id=track_id, bbox=det.bbox, vector=vector, breakdown=breakdown
                )
            )
        return results

    # ------------------------------------------------------------------
    def reset(self):
        self.motion.reset()
