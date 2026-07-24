"""Centroid-based multi-object tracker.

Important privacy property: track IDs are *session-only ephemeral integers*.
They exist solely to keep a per-person feature history coherent across
frames within one run. They are never derived from biometrics, never written
to disk, and reset on every pipeline restart.
"""

from __future__ import annotations

import logging
from collections import OrderedDict
from typing import Dict, List, Tuple

import numpy as np

from core.config import Config

logger = logging.getLogger(__name__)


class CentroidTracker:
    def __init__(
        self,
        max_missed: int = Config.TRACK_MAX_MISSED,
        max_distance: float = Config.TRACK_MAX_DISTANCE,
    ):
        self.max_missed = max_missed
        self.max_distance = max_distance
        self._next_id = 0
        self.tracks: "OrderedDict[int, dict]" = OrderedDict()

    # ------------------------------------------------------------------
    def _centroid(self, bbox: Tuple[int, int, int, int]) -> np.ndarray:
        x, y, w, h = bbox
        return np.array([x + w / 2.0, y + h / 2.0], dtype=np.float32)

    def update(self, bboxes: List[Tuple[int, int, int, int]]) -> Dict[int, int]:
        """Map each input bbox index to a session track id.

        Returns ``{detection_index: track_id}``.
        """
        if len(bboxes) == 0:
            # Mark all as missed; drop stale ones.
            for tid in list(self.tracks.keys()):
                self.tracks[tid]["missed"] += 1
                if self.tracks[tid]["missed"] > self.max_missed:
                    self.tracks.pop(tid)
            return {}

        new_centroids = np.array([self._centroid(b) for b in bboxes])

        if not self.tracks:
            mapping: Dict[int, int] = {}
            for i, c in enumerate(new_centroids):
                mapping[i] = self._register(c)
            return mapping

        track_ids = list(self.tracks.keys())
        prev_centroids = np.array([self.tracks[t]["centroid"] for t in track_ids])

        # Greedy nearest-neighbor assignment by distance.
        dists = np.linalg.norm(
            prev_centroids[:, None, :] - new_centroids[None, :, :], axis=2
        )
        used_prev, used_new = set(), set()
        order = np.dstack(np.unravel_index(np.argsort(dists, axis=None), dists.shape))[0]

        mapping: Dict[int, int] = {}
        for pi, ni in order:
            pi, ni = int(pi), int(ni)
            if pi in used_prev or ni in used_new:
                continue
            if dists[pi, ni] > self.max_distance:
                break
            tid = track_ids[pi]
            self.tracks[tid]["centroid"] = new_centroids[ni]
            self.tracks[tid]["missed"] = 0
            used_prev.add(pi)
            used_new.add(ni)
            mapping[ni] = tid

        # Unmatched new detections -> new tracks.
        for ni in range(len(bboxes)):
            if ni not in used_new:
                tid = self._register(new_centroids[ni])
                mapping[ni] = tid

        # Unmatched previous tracks -> increment missed.
        for pi, tid in enumerate(track_ids):
            if pi not in used_prev:
                self.tracks[tid]["missed"] += 1
                if self.tracks[tid]["missed"] > self.max_missed:
                    self.tracks.pop(tid)

        return mapping

    # ------------------------------------------------------------------
    def _register(self, centroid: np.ndarray) -> int:
        tid = self._next_id
        self._next_id += 1
        self.tracks[tid] = {"centroid": centroid, "missed": 0}
        return tid

    def reset(self):
        self.tracks.clear()
        self._next_id = 0
