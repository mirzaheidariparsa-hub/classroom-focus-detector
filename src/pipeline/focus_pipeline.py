"""Focus detection pipeline.

Wires the layers together:

    frame -> detect -> track -> extract features -> classify
          -> aggregate -> trend -> (privacy guard zeroes frame)

The same orchestrator runs both real-time (webcam/RTSP) and offline (video
file) — the only difference is the ingestion source and whether results are
streamed or batched into a report.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Callable, List, Optional

import numpy as np

from core.config import Config
from modules.aggregation.aggregator import (
    ClassroomAggregator,
    ClassroomSnapshot,
)
from modules.analysis.trend import TrendAnalyzer
from modules.detection.detector import Detector
from modules.features.extractor import FeatureExtractor
from modules.ingestion.stream import FrameSampler
from modules.prediction.classifier import EngagementClassifier, PersonState
from modules.privacy.guard import PrivacyGuard
from modules.tracking.tracker import CentroidTracker

logger = logging.getLogger(__name__)


@dataclass
class PipelineConfig:
    target_fps: float = Config.FRAME_RATE_FPS
    max_frames: int = Config.MAX_FRAMES
    detector_backend: str = Config.DETECTOR_BACKEND
    show_preview: bool = False


@dataclass
class OverlayBox:
    """Anonymous session overlay for live preview (no identity)."""

    track_id: int
    bbox: tuple
    state: str
    engagement_score: float
    confidence: float


@dataclass
class FrameResult:
    frame_index: int
    timestamp: float
    states: List[PersonState]
    snapshot: Optional[ClassroomSnapshot] = None
    overlays: List[OverlayBox] = field(default_factory=list)


class FocusPipeline:
    def __init__(
        self,
        cfg: Optional[PipelineConfig] = None,
        on_frame: Optional[Callable[[FrameResult], None]] = None,
        on_snapshot: Optional[Callable[[ClassroomSnapshot], None]] = None,
    ):
        self.cfg = cfg or PipelineConfig()
        self.on_frame = on_frame
        self.on_snapshot = on_snapshot

        self.detector = Detector(backend=self.cfg.detector_backend)
        self.tracker = CentroidTracker()
        self.extractor = FeatureExtractor()
        self.classifier = EngagementClassifier()
        self.aggregator = ClassroomAggregator()
        self.trend = TrendAnalyzer()
        self.privacy = PrivacyGuard()

        self._running = False

    # ------------------------------------------------------------------
    def start(self):
        self.detector.start()
        self._running = True
        logger.info("FocusPipeline started")

    def stop(self):
        self._running = False
        self.detector.stop()
        logger.info("FocusPipeline stopped")

    def reset(self):
        self.tracker.reset()
        self.extractor.reset()
        self.classifier.reset()
        self.aggregator.reset()
        self.trend.reset()

    # ------------------------------------------------------------------
    def process_frame(self, frame_index: int, timestamp: float, image: np.ndarray) -> FrameResult:
        detections = self.detector.detect(image)
        track_map = self.tracker.update([d.bbox for d in detections])
        feats = self.extractor.extract(image, detections, track_map)

        states: List[PersonState] = []
        overlays: List[OverlayBox] = []
        for pf in feats:
            st = self.classifier.update(pf.track_id, pf.vector)
            states.append(st)
            overlays.append(
                OverlayBox(
                    track_id=st.track_id,
                    bbox=pf.bbox,
                    state=st.state,
                    engagement_score=st.engagement_score,
                    confidence=st.confidence,
                )
            )

        # Drop stale tracks from classifier history.
        active = set(track_map.values())
        for tid in list(self.classifier._history.keys()):
            if tid not in active:
                self.classifier.drop(tid)

        snapshot = self.aggregator.add_frame(timestamp, states)
        if snapshot is not None:
            self.trend.add_snapshot(snapshot)
            if self.on_snapshot:
                self.on_snapshot(snapshot)

        result = FrameResult(
            frame_index=frame_index,
            timestamp=timestamp,
            states=states,
            snapshot=snapshot,
            overlays=overlays,
        )
        if self.on_frame:
            self.on_frame(result)

        # Privacy: zero the frame buffer once we've extracted features.
        self.privacy.on_frame_processed(len(states))
        self.privacy.zero_frame(image)
        return result

    # ------------------------------------------------------------------
    def run(self, source, max_frames: Optional[int] = None) -> List[ClassroomSnapshot]:
        self.start()
        try:
            sampler = FrameSampler(source=source, target_fps=self.cfg.target_fps,
                                   max_frames=max_frames or self.cfg.max_frames)
            for frame in sampler:
                if not self._running:
                    break
                self.process_frame(frame.index, frame.timestamp, frame.image)
        finally:
            self.stop()
        self.trend.analyze()
        return self.aggregator.series

    # ------------------------------------------------------------------
    def report(self) -> dict:
        summary = self.aggregator.summary()
        return {
            "summary": summary.__dict__,
            "series": [s.__dict__ for s in self.aggregator.series],
            "trend_points": [t.__dict__ for t in self.trend.points],
            "change_points": [c.__dict__ for c in self.trend.change_points],
            "insights": self.trend.insights(),
            "privacy": self.privacy.report(),
        }
