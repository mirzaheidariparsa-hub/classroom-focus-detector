"""Motion magnitude estimation.

Tracks per-person frame-to-frame displacement of the face/centroid, plus a
short rolling average. High sustained motion often correlates with
distraction (fidgeting, turning around), while near-zero motion for a long
time can correlate with disengagement (head down) — the classifier decides.
"""

from __future__ import annotations

from collections import deque
from typing import Deque, Dict, Optional

import numpy as np


class MotionEstimator:
    def __init__(self, window: int = 5):
        self.window = window
        self._prev_centroid: Dict[int, np.ndarray] = {}
        self._history: Dict[int, Deque[float]] = {}

    def update(self, track_id: int, centroid: np.ndarray) -> float:
        prev = self._prev_centroid.get(track_id)
        if prev is None:
            mag = 0.0
        else:
            mag = float(np.linalg.norm(centroid - prev))

        self._prev_centroid[track_id] = centroid
        hist = self._history.setdefault(track_id, deque(maxlen=self.window))
        hist.append(mag)
        return float(np.mean(hist))

    def reset(self):
        self._prev_centroid.clear()
        self._history.clear()
