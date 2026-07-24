"""Engagement classifier.

Two modes, selected automatically:

1. **Trained model** — a scikit-learn gradient-boosting classifier trained on
   per-frame feature vectors aggregated over a short temporal window (mean +
   std). Loaded from ``Config.ENGAGEMENT_MODEL_PATH`` when present.
2. **Heuristic fallback** — a transparent, weighted rule over the same
   interpretable features. Used when no trained model is available (e.g. a
   fresh checkout) so the demo always runs.

States: ``engaged``, ``neutral``, ``distracted``.
"""

from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Deque, Dict, List, Optional

import numpy as np

from core.config import Config
from modules.features.extractor import FEATURE_NAMES

logger = logging.getLogger(__name__)

STATES = ("engaged", "neutral", "distracted")


@dataclass
class PersonState:
    track_id: int
    state: str
    engagement_score: float  # 0..1, higher = more engaged
    confidence: float
    reasons: List[str] = field(default_factory=list)
    window_size: int = 0


# Indices into FEATURE_NAMES for convenience.
_IDX = {name: i for i, name in enumerate(FEATURE_NAMES)}


class EngagementClassifier:
    def __init__(
        self,
        model_path: Path = Config.ENGAGEMENT_MODEL_PATH,
        window_sec: float = Config.TEMPORAL_WINDOW_SEC,
        frame_rate: float = Config.FRAME_RATE_FPS,
        min_frames: int = Config.MIN_FRAMES_FOR_PREDICTION,
    ):
        self.model_path = Path(model_path)
        self.window = max(min_frames, int(window_sec * frame_rate))
        self.min_frames = min_frames
        self._model = None
        self._classes: List[str] = list(STATES)
        self._decision_multipliers: Dict[str, float] = {
            "engaged": float(getattr(Config, "ENGAGED_DECISION_MULTIPLIER", 1.45)),
            "distracted": float(getattr(Config, "DISTRACTED_DECISION_MULTIPLIER", 1.35)),
            "neutral": 1.0,
        }
        self._history: Dict[int, Deque[np.ndarray]] = {}
        self._load_model()

    # ------------------------------------------------------------------
    def _load_model(self):
        if not self.model_path.exists():
            logger.info(
                "No trained engagement model at %s; using heuristic fallback.",
                self.model_path,
            )
            return
        try:
            import joblib
            bundle = joblib.load(self.model_path)
            if isinstance(bundle, dict):
                self._model = bundle.get("model")
                if bundle.get("classes"):
                    self._classes = [str(c) for c in bundle["classes"]]
                if bundle.get("decision_multipliers"):
                    self._decision_multipliers.update(
                        {str(k): float(v) for k, v in bundle["decision_multipliers"].items()}
                    )
            else:
                self._model = bundle
            logger.info(
                "Loaded engagement model from %s (multipliers=%s)",
                self.model_path,
                self._decision_multipliers,
            )
        except Exception as e:
            logger.warning("Could not load model (%s); using heuristic", e)
            self._model = None

    @property
    def uses_model(self) -> bool:
        return self._model is not None

    # ------------------------------------------------------------------
    def update(self, track_id: int, vector: np.ndarray) -> PersonState:
        hist = self._history.setdefault(track_id, deque(maxlen=self.window))
        hist.append(vector)
        return self.classify(track_id, list(hist))

    def classify(self, track_id: int, vectors: List[np.ndarray]) -> PersonState:
        if len(vectors) < self.min_frames:
            return PersonState(
                track_id=track_id, state="neutral", engagement_score=0.5,
                confidence=0.0, window_size=len(vectors),
            )

        agg = self._aggregate(vectors)
        if self._model is not None:
            return self._classify_model(track_id, agg, len(vectors))
        return self._classify_heuristic(track_id, vectors, len(vectors))

    # ------------------------------------------------------------------
    @staticmethod
    def _aggregate(vectors: List[np.ndarray]) -> np.ndarray:
        arr = np.asarray(vectors, dtype=np.float32)
        mean = arr.mean(axis=0)
        std = arr.std(axis=0)
        return np.concatenate([mean, std]).astype(np.float32)

    # ------------------------------------------------------------------
    def _classify_model(
        self, track_id: int, agg: np.ndarray, n: int
    ) -> PersonState:
        proba = self._model.predict_proba(agg.reshape(1, -1))[0]
        classes = list(getattr(self._model, "classes_", self._classes))
        classes = [str(c) for c in classes]

        # Decision multipliers (trained / configured) lift engaged & distracted
        # so the majority neutral class does not dominate close calls.
        scaled = []
        for i, cls in enumerate(classes):
            scaled.append(float(proba[i]) * float(self._decision_multipliers.get(cls, 1.0)))
        idx = int(np.argmax(scaled))
        state = classes[idx]
        conf = float(proba[idx])

        score_map = {"engaged": 1.0, "neutral": 0.5, "distracted": 0.0}
        # Soft score blends class center with probability mass on engaged.
        p_eng = float(proba[classes.index("engaged")]) if "engaged" in classes else 0.0
        p_dis = float(proba[classes.index("distracted")]) if "distracted" in classes else 0.0
        score = 0.5 + 0.5 * p_eng - 0.5 * p_dis
        score = float(np.clip(score, 0.0, 1.0))
        if state in score_map:
            # Pull toward the chosen class a bit for UI clarity.
            score = 0.6 * score + 0.4 * score_map[state]

        return PersonState(
            track_id=track_id, state=state, engagement_score=float(score),
            confidence=conf, window_size=n,
        )

    # ------------------------------------------------------------------
    def _classify_heuristic(
        self, track_id: int, vectors: List[np.ndarray], n: int
    ) -> PersonState:
        arr = np.asarray(vectors, dtype=np.float32)
        mean = arr.mean(axis=0)

        looking_fwd = mean[_IDX["looking_forward"]]
        yaw_abs = mean[_IDX["head_yaw_abs"]]
        pitch_abs = mean[_IDX["head_pitch_abs"]]
        slouch = mean[_IDX["posture_slouch"]]
        motion = mean[_IDX["motion_mag"]]
        phone = mean[_IDX["phone_score"]]
        face_visible = mean[_IDX["face_visible"]]

        # Weighted, transparent scoring in [0, 1].
        score = 0.0
        reasons: List[str] = []

        # Looking forward (gaze) — strongest signal.
        score += 0.40 * looking_fwd
        if looking_fwd < 0.5:
            reasons.append(f"gaze off-board (yaw~{yaw_abs:.0f}°)")

        # Head pose stability (small yaw/pitch).
        pose_stability = float(np.clip(1.0 - (yaw_abs + pitch_abs) / 90.0, 0, 1))
        score += 0.25 * pose_stability
        if pose_stability < 0.5:
            reasons.append(f"head turned (yaw~{yaw_abs:.0f}°, pitch~{pitch_abs:.0f}°)")

        # Posture: low slouch is better.
        posture_score = float(np.clip(1.0 - slouch / Config.POSTURE_SLOUCH_RATIO, 0, 1))
        score += 0.15 * posture_score
        if posture_score < 0.5:
            reasons.append("slouched posture")

        # Motion: moderate motion is fine; very high is distracting.
        motion_score = float(np.clip(1.0 - motion / 40.0, 0, 1))
        score += 0.10 * motion_score
        if motion_score < 0.4:
            reasons.append(f"high movement ({motion:.1f}px)")

        # Phone presence penalty.
        score += 0.10 * (1.0 - phone)
        if phone > 0.3:
            reasons.append("phone-like object detected")

        if face_visible < 0.5:
            reasons.append("face not clearly visible")
            score *= 0.8

        score = float(np.clip(score, 0.0, 1.0))

        if score >= 0.6:
            state = "engaged"
        elif score >= 0.35:
            state = "neutral"
        else:
            state = "distracted"

        if not reasons:
            reasons.append("signals within normal range")

        return PersonState(
            track_id=track_id, state=state, engagement_score=score,
            confidence=0.7, reasons=reasons, window_size=n,
        )

    # ------------------------------------------------------------------
    def drop(self, track_id: int):
        self._history.pop(track_id, None)

    def reset(self):
        self._history.clear()
