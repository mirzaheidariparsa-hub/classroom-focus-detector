"""Person + landmark detection.

Backend selection (auto, in priority order):

1. **MediaPipe Tasks API** — the current MediaPipe API (``mediapipe>=0.10``).
   Uses ``face_landmarker.task`` + ``pose_landmarker_full.task``, downloaded
   once to ``models/weights`` and cached. Rich 478-point face landmarks
   (incl. iris) + 33-point pose.
2. **MediaPipe legacy ``solutions``** — for older installs that still ship
   ``mp.solutions.face_mesh`` / ``mp.solutions.pose``.
3. **OpenCV Haar cascade** — always available; reduced feature depth but the
   pipeline still runs end-to-end.

All returned landmarks are normalized image coordinates; no identity is ever
assigned or stored here.
"""

from __future__ import annotations

import logging
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np

from core.config import Config

logger = logging.getLogger(__name__)

# 3D model points for head-pose solvePnP (generic head model).
_HEAD_MODEL_3D = np.array(
    [
        (0.0, 0.0, 0.0),       # nose tip
        (0.0, -63.6, -12.5),   # chin
        (-43.3, 32.7, -26.0),  # left eye left corner
        (43.3, 32.7, -26.0),   # right eye right corner
        (-28.9, -28.9, -24.1),  # left mouth corner
        (28.9, -28.9, -24.1),  # right mouth corner
    ],
    dtype=np.float64,
)

# Face landmark indices corresponding to the model points above (478-pt model).
_MESH_REFS = [1, 152, 33, 263, 61, 291]

# MediaPipe Tasks model URLs.
_MODEL_URLS = {
    "face_landmarker.task": (
        "https://storage.googleapis.com/mediapipe-models/"
        "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
    ),
    "pose_landmarker_full.task": (
        "https://storage.googleapis.com/mediapipe-models/"
        "pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task"
    ),
}


@dataclass
class Detection:
    """A single detected person within a frame."""

    bbox: tuple
    confidence: float = 1.0
    pose_landmarks: Optional[np.ndarray] = None
    face_landmarks: Optional[np.ndarray] = None
    head_model_points: Optional[np.ndarray] = None
    head_image_points: Optional[np.ndarray] = None
    extra: dict = field(default_factory=dict)


def _ensure_model(name: str) -> Optional[Path]:
    """Download a MediaPipe Tasks model if missing; return its path or None."""
    dest = Config.WEIGHTS_DIR / name
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    url = _MODEL_URLS.get(name)
    if url is None:
        return None
    try:
        logger.info("Downloading MediaPipe model %s ...", name)
        dest.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(url, dest)
        logger.info("Saved model to %s", dest)
        return dest
    except Exception as e:
        logger.warning("Could not download %s (%s)", name, e)
        if dest.exists():
            try:
                dest.unlink()
            except OSError:
                pass
        return None


HEAD_MODEL_3D = _HEAD_MODEL_3D
MESH_REFS = _MESH_REFS


class Detector:
    """Detects people and extracts landmarks for a single frame.

    Stateless across frames (tracking is handled separately) but keeps the
    underlying models warm for performance.
    """

    def __init__(self, backend: str = Config.DETECTOR_BACKEND):
        self.backend = backend
        self._impl = None  # one of the backend objects below
        self._face_cascade = None
        self._ready = False

    # ------------------------------------------------------------------
    def start(self):
        if self.backend == "mediapipe":
            if self._start_tasks():
                return
            if self._start_legacy():
                return
            logger.warning("MediaPipe backends unavailable; falling back to cascade")
            self.backend = "cascade"

        if self.backend == "cascade":
            self._start_cascade()

    def stop(self):
        if self._impl is not None and hasattr(self._impl, "close"):
            try:
                self._impl.close()
            except Exception:
                pass
        self._impl = None
        self._ready = False

    # ------------------------------------------------------------------
    def detect(self, image: np.ndarray) -> List[Detection]:
        if not self._ready:
            self.start()
        if not self._ready:
            return []
        if self.backend == "mediapipe":
            return self._impl.detect(image)
        return self._detect_cascade(image)

    # ==================================================================
    # Backend: MediaPipe Tasks API
    # ==================================================================
    def _start_tasks(self) -> bool:
        try:
            import mediapipe as mp  # type: ignore
            from mediapipe.tasks import python as mp_python  # type: ignore
            from mediapipe.tasks.python import vision  # type: ignore
        except Exception as e:
            logger.debug("MediaPipe Tasks API unavailable: %s", e)
            return False

        face_path = _ensure_model("face_landmarker.task")
        pose_path = _ensure_model("pose_landmarker_full.task")
        if face_path is None:
            return False

        try:
            face_opts = vision.FaceLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(face_path)),
                running_mode=vision.RunningMode.IMAGE,
                num_faces=Config.MAX_NUM_FACES,
                min_face_detection_confidence=Config.MIN_DETECTION_CONFIDENCE,
                min_tracking_confidence=Config.MIN_TRACKING_CONFIDENCE,
            )
            face_lm = vision.FaceLandmarker.create_from_options(face_opts)

            pose_lm = None
            if pose_path is not None:
                pose_opts = vision.PoseLandmarkerOptions(
                    base_options=mp_python.BaseOptions(model_asset_path=str(pose_path)),
                    running_mode=vision.RunningMode.IMAGE,
                    min_pose_detection_confidence=Config.MIN_DETECTION_CONFIDENCE,
                    min_pose_presence_confidence=Config.MIN_TRACKING_CONFIDENCE,
                    min_tracking_confidence=Config.MIN_TRACKING_CONFIDENCE,
                )
                pose_lm = vision.PoseLandmarker.create_from_options(pose_opts)

            self._impl = _TasksBackend(face_lm, pose_lm, mp)
            self._ready = True
            logger.info("MediaPipe Tasks detector ready")
            return True
        except Exception as e:
            logger.warning("MediaPipe Tasks init failed: %s", e)
            return False

    # ==================================================================
    # Backend: MediaPipe legacy solutions
    # ==================================================================
    def _start_legacy(self) -> bool:
        try:
            import mediapipe as mp  # type: ignore
            from mediapipe import solutions as _sol  # noqa: F401
            face_mesh = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=False,
                max_num_faces=Config.MAX_NUM_FACES,
                refine_landmarks=True,
                min_detection_confidence=Config.MIN_DETECTION_CONFIDENCE,
                min_tracking_confidence=Config.MIN_TRACKING_CONFIDENCE,
            )
            pose = mp.solutions.pose.Pose(
                static_image_mode=False,
                model_complexity=Config.MODEL_COMPLEXITY,
                min_detection_confidence=Config.MIN_DETECTION_CONFIDENCE,
                min_tracking_confidence=Config.MIN_TRACKING_CONFIDENCE,
            )
            self._impl = _LegacyBackend(face_mesh, pose)
            self._ready = True
            logger.info("MediaPipe legacy detector ready")
            return True
        except Exception as e:
            logger.debug("MediaPipe legacy solutions unavailable: %s", e)
            return False

    # ==================================================================
    # Backend: OpenCV Haar cascade
    # ==================================================================
    def _start_cascade(self):
        cascade = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self._face_cascade = cv2.CascadeClassifier(cascade)
        self._ready = bool(self._face_cascade.load(cascade))
        if self._ready:
            logger.info("Cascade face detector ready")
        else:
            logger.error("Cascade detector failed to load")

    def _detect_cascade(self, image: np.ndarray) -> List[Detection]:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        boxes = self._face_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60)
        )
        return [
            Detection(bbox=(int(x), int(y), int(w), int(h)))
            for (x, y, w, h) in boxes
        ]


# ======================================================================
# Backend implementations
# ======================================================================
class _TasksBackend:
    """MediaPipe Tasks API backend (face + optional pose landmarker)."""

    def __init__(self, face_landmarker, pose_landmarker, mp):
        self._face = face_landmarker
        self._pose = pose_landmarker
        self._mp = mp

    def close(self):
        for lm in (self._face, self._pose):
            if lm is not None:
                try:
                    lm.close()
                except Exception:
                    pass

    def detect(self, image: np.ndarray) -> List[Detection]:
        h, w = image.shape[:2]
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        mp_image = self._mp.Image(
            image_format=self._mp.ImageFormat.SRGB, data=rgb
        )

        detections: List[Detection] = []
        face_result = None
        pose_result = None
        try:
            face_result = self._face.detect(mp_image)
        except Exception as e:
            logger.debug("Tasks face detect failed: %s", e)
        if self._pose is not None:
            try:
                pose_result = self._pose.detect(mp_image)
            except Exception as e:
                logger.debug("Tasks pose detect failed: %s", e)

        face_arrs = []
        if face_result is not None and face_result.face_landmarks:
            for fl in face_result.face_landmarks:
                arr = np.array(
                    [(lm.x, lm.y, lm.z) for lm in fl], dtype=np.float32
                )
                face_arrs.append(arr)

        pose_arrs = []
        if pose_result is not None and pose_result.pose_landmarks:
            for pl in pose_result.pose_landmarks:
                arr = np.array(
                    [(lm.x, lm.y, lm.z) for lm in pl], dtype=np.float32
                )
                pose_arrs.append(arr)

        for i, face in enumerate(face_arrs):
            xs, ys = face[:, 0] * w, face[:, 1] * h
            x_min, y_min = int(xs.min()), int(ys.min())
            x_max, y_max = int(xs.max()), int(ys.max())
            bbox = (x_min, y_min, x_max - x_min, y_max - y_min)
            image_points = np.array(
                [(face[r, 0] * w, face[r, 1] * h) for r in _MESH_REFS],
                dtype=np.float64,
            )
            det = Detection(
                bbox=bbox,
                confidence=1.0,
                face_landmarks=face,
                head_model_points=_HEAD_MODEL_3D.copy(),
                head_image_points=image_points,
            )
            if i < len(pose_arrs):
                det.pose_landmarks = pose_arrs[i]
            detections.append(det)

        if not detections and pose_arrs:
            for pl in pose_arrs:
                xs, ys = pl[:, 0] * w, pl[:, 1] * h
                x_min, y_min = int(xs.min()), int(ys.min())
                x_max, y_max = int(xs.max()), int(ys.max())
                detections.append(
                    Detection(bbox=(x_min, y_min, x_max - x_min, y_max - y_min),
                              pose_landmarks=pl)
                )
        return detections


class _LegacyBackend:
    """MediaPipe legacy ``solutions`` backend (FaceMesh + Pose)."""

    def __init__(self, face_mesh, pose):
        self._face_mesh = face_mesh
        self._pose = pose

    def close(self):
        for s in (self._face_mesh, self._pose):
            if s is not None:
                try:
                    s.close()
                except Exception:
                    pass

    def detect(self, image: np.ndarray) -> List[Detection]:
        h, w = image.shape[:2]
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        detections: List[Detection] = []

        face_results = self._face_mesh.process(rgb)
        pose_results = self._pose.process(rgb)

        face_arrs = []
        if face_results.multi_face_landmarks:
            for fl in face_results.multi_face_landmarks:
                arr = np.array(
                    [(lm.x, lm.y, lm.z) for lm in fl.landmark], dtype=np.float32
                )
                face_arrs.append(arr)

        pose_arr = None
        if pose_results.pose_landmarks:
            pose_arr = np.array(
                [(lm.x, lm.y, lm.z) for lm in pose_results.pose_landmarks.landmark],
                dtype=np.float32,
            )

        for i, face in enumerate(face_arrs):
            xs, ys = face[:, 0] * w, face[:, 1] * h
            x_min, y_min = int(xs.min()), int(ys.min())
            x_max, y_max = int(xs.max()), int(ys.max())
            bbox = (x_min, y_min, x_max - x_min, y_max - y_min)
            image_points = np.array(
                [(face[r, 0] * w, face[r, 1] * h) for r in _MESH_REFS],
                dtype=np.float64,
            )
            det = Detection(
                bbox=bbox, confidence=1.0, face_landmarks=face,
                head_model_points=_HEAD_MODEL_3D.copy(),
                head_image_points=image_points,
            )
            if i == 0 and pose_arr is not None:
                det.pose_landmarks = pose_arr
            detections.append(det)

        if not detections and pose_arr is not None:
            xs, ys = pose_arr[:, 0] * w, pose_arr[:, 1] * h
            x_min, y_min = int(xs.min()), int(ys.min())
            x_max, y_max = int(xs.max()), int(ys.max())
            detections.append(
                Detection(bbox=(x_min, y_min, x_max - x_min, y_max - y_min),
                          pose_landmarks=pose_arr)
            )
        return detections

