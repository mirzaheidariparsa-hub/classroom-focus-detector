"""Tests for the Classroom Focus Detector.

These tests run without a camera and without the heavy ML deps installed —
they exercise the pure-Python logic (tracker, aggregator, trend, classifier
heuristic, privacy guard) with synthetic data.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

# Ensure project root is importable.
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from modules.tracking.tracker import CentroidTracker
from modules.aggregation.aggregator import ClassroomAggregator
from modules.analysis.trend import TrendAnalyzer
from modules.prediction.classifier import EngagementClassifier, STATES
from modules.privacy.guard import PrivacyGuard
from modules.features.extractor import FEATURE_NAMES


def test_tracker_assigns_and_reuses_ids():
    t = CentroidTracker()
    m1 = t.update([(100, 100, 40, 40), (300, 300, 40, 40)])
    assert len(m1) == 2
    # Same bboxes slightly moved -> same ids.
    m2 = t.update([(105, 102, 40, 40), (298, 305, 40, 40)])
    assert m2[0] == m1[0] and m2[1] == m1[1]
    # New bbox -> new id.
    m3 = t.update([(500, 500, 40, 40)])
    assert m3[0] not in set(m1.values())


def test_classifier_heuristic_engaged():
    clf = EngagementClassifier()
    # "looking forward" + stable head + good posture + low motion + no phone.
    vec = np.zeros(len(FEATURE_NAMES), dtype=np.float32)
    vec[FEATURE_NAMES.index("looking_forward")] = 1.0
    # feed enough frames
    for _ in range(12):
        st = clf.update(0, vec)
    assert st.state == "engaged"
    assert st.engagement_score >= 0.6


def test_classifier_heuristic_distracted():
    clf = EngagementClassifier()
    vec = np.zeros(len(FEATURE_NAMES), dtype=np.float32)
    vec[FEATURE_NAMES.index("looking_forward")] = 0.0
    vec[FEATURE_NAMES.index("head_yaw_abs")] = 70.0
    vec[FEATURE_NAMES.index("head_pitch_abs")] = 30.0
    vec[FEATURE_NAMES.index("motion_mag")] = 50.0
    vec[FEATURE_NAMES.index("phone_score")] = 0.8
    for _ in range(12):
        st = clf.update(0, vec)
    assert st.state == "distracted"
    assert st.engagement_score < 0.35


def test_aggregator_percentages_sum_to_100():
    from modules.prediction.classifier import PersonState
    agg = ClassroomAggregator(window_sec=30, step_sec=1)
    states = [
        PersonState(track_id=0, state="engaged", engagement_score=0.9, confidence=1.0),
        PersonState(track_id=1, state="engaged", engagement_score=0.8, confidence=1.0),
        PersonState(track_id=2, state="distracted", engagement_score=0.1, confidence=1.0),
        PersonState(track_id=3, state="neutral", engagement_score=0.5, confidence=1.0),
    ]
    snap = agg.add_frame(0.0, states)
    assert snap is not None
    total = snap.engaged_pct + snap.neutral_pct + snap.distracted_pct
    assert abs(total - 100.0) < 0.5
    assert snap.n_people == 4


def test_trend_detects_drop():
    from modules.aggregation.aggregator import ClassroomSnapshot
    ta = TrendAnalyzer(rolling_window_sec=30, step_sec=10, penalty=5)
    # High engagement then sudden drop.
    for i in range(6):
        ta.add_snapshot(ClassroomSnapshot(i * 10, 10, 90, 5, 5, 0.9, "engaged"))
    for i in range(6):
        ta.add_snapshot(ClassroomSnapshot((6 + i) * 10, 10, 10, 20, 70, 0.2, "distracted"))
    cps = ta.analyze()
    assert len(cps) >= 1
    assert any(cp.direction == "drop" for cp in cps)


def test_privacy_guard_blocks_raw_save(tmp_path):
    guard = PrivacyGuard(store_raw=False, blur_on_save=True)
    img = np.full((100, 100, 3), 200, dtype=np.uint8)
    ok = guard.safe_save_frame(img, [], tmp_path / "x.png")
    assert ok is False
    report = guard.report()
    assert report["raw_save_attempts"] == 1
    assert report["identity_storage"].startswith("none")


def test_privacy_guard_zeroes_frame():
    guard = PrivacyGuard()
    img = np.full((10, 10, 3), 255, dtype=np.uint8)
    guard.zero_frame(img)
    assert img.sum() == 0
    assert guard.report()["frames_zeroed"] == 1


def test_pipeline_runs_on_synthetic_frames():
    # End-to-end smoke test: pipeline must run even with no faces detected.
    from pipeline.focus_pipeline import FocusPipeline
    fp = FocusPipeline()
    fp.start()
    for i in range(15):
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        fp.process_frame(i, float(i), img)
    fp.stop()
    report = fp.report()
    assert "summary" in report
    assert "privacy" in report
    assert report["privacy"]["frames_zeroed"] == 15
