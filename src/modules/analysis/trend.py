"""Trend analysis.

Detects sudden focus drops/spikes over the lesson using:

* A rolling mean of classroom engagement (smooths the time series).
* Change-point detection via ``ruptures`` (if installed) with a graceful
  fallback to a simple z-score-based jump detector.

Also produces "learning environment insights" — plain-text observations
derived from the series (e.g. "focus dropped sharply ~15 min into the
lesson").
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, asdict
from typing import List, Optional

import numpy as np

from core.config import Config
from modules.aggregation.aggregator import ClassroomSnapshot

logger = logging.getLogger(__name__)


@dataclass
class TrendPoint:
    timestamp: float
    raw: float
    rolling_mean: float


@dataclass
class ChangePoint:
    timestamp: float
    index: int
    delta: float  # change in engagement across the point
    direction: str  # "drop" | "spike"


class TrendAnalyzer:
    def __init__(
        self,
        rolling_window_sec: float = Config.TREND_ROLLING_WINDOW_SEC,
        step_sec: float = Config.AGG_STEP_SEC,
        penalty: float = Config.CHANGEPOINT_PENALTY,
    ):
        self.rolling_window = max(2, int(rolling_window_sec / max(step_sec, 1e-6)))
        self.penalty = penalty
        self._points: List[TrendPoint] = []
        self._change_points: List[ChangePoint] = []

    # ------------------------------------------------------------------
    def add_snapshot(self, snap: ClassroomSnapshot) -> Optional[ChangePoint]:
        raw = snap.mean_engagement
        self._points.append(
            TrendPoint(timestamp=snap.timestamp, raw=raw, rolling_mean=raw)
        )
        # Recompute rolling mean over the last N points.
        window = self._points[-self.rolling_window:]
        means = [p.raw for p in window]
        self._points[-1].rolling_mean = float(np.mean(means))
        return None  # change points computed in batch for stability

    # ------------------------------------------------------------------
    @property
    def points(self) -> List[TrendPoint]:
        return list(self._points)

    @property
    def change_points(self) -> List[ChangePoint]:
        return list(self._change_points)

    # ------------------------------------------------------------------
    def analyze(self) -> List[ChangePoint]:
        if len(self._points) < 4:
            self._change_points = []
            return self._change_points

        series = np.array([p.rolling_mean for p in self._points], dtype=np.float64)
        idxs = self._detect_changepoints(series)
        cps: List[ChangePoint] = []
        for i in idxs:
            if 0 < i < len(series):
                before = float(np.mean(series[max(0, i - 3):i]))
                after = float(np.mean(series[i:min(len(series), i + 3)]))
                delta = after - before
                if abs(delta) < 0.08:
                    continue
                direction = "spike" if delta > 0 else "drop"
                cps.append(
                    ChangePoint(
                        timestamp=self._points[i].timestamp,
                        index=i,
                        delta=round(delta, 3),
                        direction=direction,
                    )
                )
        self._change_points = cps
        return cps

    # ------------------------------------------------------------------
    def _detect_changepoints(self, series: np.ndarray) -> List[int]:
        candidates: List[int] = []
        try:
            import ruptures as rpt  # type: ignore
            algo = rpt.Pelt(model="rbf").fit(series)
            bkps = algo.predict(pen=self.penalty)
            # ruptures returns the last index as a breakpoint (end of signal).
            candidates = [b - 1 for b in bkps if 0 < b - 1 < len(series)]
        except Exception as e:
            logger.debug("ruptures unavailable (%s); using z-score detector", e)

        # Merge with the z-score detector: ruptures can miss gradual shifts
        # that a rolling mean smooths out, and can also return spurious end
        # points. The union is filtered by effect size in ``analyze``.
        merged = sorted(set(candidates) | set(self._zscore_jumps(series)))
        return merged

    @staticmethod
    def _zscore_jumps(series: np.ndarray, threshold: float = 1.5) -> List[int]:
        diffs = np.abs(np.diff(series))
        if diffs.size == 0:
            return []
        std = float(np.std(diffs)) + 1e-6
        return [int(i + 1) for i, d in enumerate(diffs) if d / std > threshold]

    # ------------------------------------------------------------------
    def insights(self) -> List[str]:
        cps = self.change_points or self.analyze()
        out: List[str] = []
        if not self._points:
            return out

        for cp in cps:
            mins = cp.timestamp / 60.0
            if cp.direction == "drop":
                out.append(
                    f"Focus dropped by {abs(cp.delta)*100:.0f}% ~{mins:.1f} min into the lesson."
                )
            else:
                out.append(
                    f"Focus rose by {cp.delta*100:.0f}% ~{mins:.1f} min into the lesson."
                )

        # Overall trend slope.
        if len(self._points) >= 5:
            x = np.arange(len(self._points))
            y = np.array([p.rolling_mean for p in self._points])
            slope = float(np.polyfit(x, y, 1)[0])
            if slope < -0.002:
                out.append("Overall engagement is declining across the lesson.")
            elif slope > 0.002:
                out.append("Overall engagement is rising across the lesson.")
        return out

    # ------------------------------------------------------------------
    def reset(self):
        self._points.clear()
        self._change_points.clear()


def change_point_to_dict(cp: ChangePoint) -> dict:
    return asdict(cp)
