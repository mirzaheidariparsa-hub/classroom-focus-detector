"""Classroom-level aggregation.

Consumes a stream of per-frame per-person states and produces:

* A running **snapshot** of the current window: % engaged / neutral /
  distracted, mean engagement score, headcount.
* A **time series** of binned snapshots (one per ``AGG_STEP_SEC``).
* A **lesson summary**: average engagement, peak/drop times, longest
  attentive stretch.

All outputs are classroom-level distributions — never per-individual.
"""

from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass, field, asdict
from typing import Deque, Dict, List, Optional

from core.config import Config
from modules.prediction.classifier import PersonState, STATES

logger = logging.getLogger(__name__)


@dataclass
class ClassroomSnapshot:
    timestamp: float
    n_people: int
    engaged_pct: float
    neutral_pct: float
    distracted_pct: float
    mean_engagement: float
    dominant_state: str


@dataclass
class LessonSummary:
    duration_sec: float
    avg_engagement: float
    peak_engagement: float
    peak_time: float
    lowest_engagement: float
    lowest_time: float
    longest_attentive_stretch_sec: float
    n_snapshots: int
    state_distribution: Dict[str, float] = field(default_factory=dict)


class ClassroomAggregator:
    def __init__(
        self,
        window_sec: float = Config.AGG_WINDOW_SEC,
        step_sec: float = Config.AGG_STEP_SEC,
        frame_rate: float = Config.FRAME_RATE_FPS,
    ):
        self.window_sec = window_sec
        self.step_sec = step_sec
        self.frame_rate = frame_rate
        self._window: Deque[dict] = deque()  # (timestamp, states)
        self._series: List[ClassroomSnapshot] = []
        self._last_emit: Optional[float] = None

    # ------------------------------------------------------------------
    def add_frame(self, timestamp: float, states: List[PersonState]) -> Optional[ClassroomSnapshot]:
        entry = {"t": timestamp, "states": states}
        self._window.append(entry)
        # Trim window.
        cutoff = timestamp - self.window_sec
        while self._window and self._window[0]["t"] < cutoff:
            self._window.popleft()

        snapshot = None
        if self._last_emit is None or timestamp - self._last_emit >= self.step_sec:
            snapshot = self._snapshot(timestamp)
            self._series.append(snapshot)
            self._last_emit = timestamp
        return snapshot

    # ------------------------------------------------------------------
    def _snapshot(self, timestamp: float) -> ClassroomSnapshot:
        # Use the most recent state per track_id within the window.
        latest: Dict[int, PersonState] = {}
        for entry in self._window:
            for st in entry["states"]:
                latest[st.track_id] = st  # later entries overwrite

        n = len(latest)
        if n == 0:
            return ClassroomSnapshot(
                timestamp=timestamp, n_people=0,
                engaged_pct=0.0, neutral_pct=0.0, distracted_pct=0.0,
                mean_engagement=0.0, dominant_state="neutral",
            )

        counts = {s: 0 for s in STATES}
        score_sum = 0.0
        for st in latest.values():
            counts[st.state] = counts.get(st.state, 0) + 1
            score_sum += st.engagement_score

        pct = {s: 100.0 * counts.get(s, 0) / n for s in STATES}
        dominant = max(STATES, key=lambda s: pct[s])
        return ClassroomSnapshot(
            timestamp=timestamp,
            n_people=n,
            engaged_pct=round(pct["engaged"], 1),
            neutral_pct=round(pct["neutral"], 1),
            distracted_pct=round(pct["distracted"], 1),
            mean_engagement=round(score_sum / n, 3),
            dominant_state=dominant,
        )

    # ------------------------------------------------------------------
    @property
    def series(self) -> List[ClassroomSnapshot]:
        return list(self._series)

    def summary(self) -> LessonSummary:
        if not self._series:
            return LessonSummary(0, 0, 0, 0, 0, 0, 0, 0, {})

        eng = [s.mean_engagement for s in self._series]
        ts = [s.timestamp for s in self._series]
        duration = ts[-1] - ts[0] if len(ts) > 1 else 0.0

        peak_i = int(max(range(len(eng)), key=lambda i: eng[i]))
        low_i = int(min(range(len(eng)), key=lambda i: eng[i]))

        # Longest attentive stretch: consecutive snapshots with engaged_pct >= 50.
        longest = 0.0
        run_start: Optional[int] = None
        for i, s in enumerate(self._series):
            attentive = s.engaged_pct >= 50.0
            if attentive and run_start is None:
                run_start = i
            elif not attentive and run_start is not None:
                stretch = self._series[run_start].timestamp - self._series[i - 1].timestamp if i > run_start else 0.0
                longest = max(longest, abs(stretch))
                run_start = None
        if run_start is not None:
            stretch = ts[-1] - self._series[run_start].timestamp
            longest = max(longest, abs(stretch))

        dist = {
            "engaged": round(float(np_mean([s.engaged_pct for s in self._series])), 1),
            "neutral": round(float(np_mean([s.neutral_pct for s in self._series])), 1),
            "distracted": round(float(np_mean([s.distracted_pct for s in self._series])), 1),
        }

        return LessonSummary(
            duration_sec=round(duration, 1),
            avg_engagement=round(float(np_mean(eng)), 3),
            peak_engagement=round(eng[peak_i], 3),
            peak_time=round(ts[peak_i], 1),
            lowest_engagement=round(eng[low_i], 3),
            lowest_time=round(ts[low_i], 1),
            longest_attentive_stretch_sec=round(longest, 1),
            n_snapshots=len(self._series),
            state_distribution=dist,
        )

    def reset(self):
        self._window.clear()
        self._series.clear()
        self._last_emit = None


def np_mean(values):
    import numpy as np
    return np.mean(values) if values else 0.0


def snapshot_to_dict(s: ClassroomSnapshot) -> dict:
    return asdict(s)
