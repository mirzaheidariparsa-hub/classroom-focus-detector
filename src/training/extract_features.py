"""Extract per-clip feature sequences from DAiSEE videos.

Features are cached to ``data/cache/daisee_features/`` so re-runs skip
already-processed clips.
"""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from core.config import Config
from modules.detection.detector import Detector
from modules.features.extractor import FeatureExtractor
from modules.ingestion.stream import FrameSampler
from modules.tracking.tracker import CentroidTracker
from training.prepare_daisee import LabeledClip

logger = logging.getLogger(__name__)

LABEL_MAP = {0: "distracted", 1: "distracted", 2: "neutral", 3: "engaged"}
CACHE_DIR = Config.CACHE_DIR / "daisee_features"


def clip_to_label(clip: LabeledClip) -> str:
    return LABEL_MAP.get(clip.engagement, "neutral")


def _cache_path(clip: LabeledClip, target_fps: float, max_frames: int) -> Path:
    key = f"{clip.clip_id}|{clip.video_path.stat().st_mtime}|fps={target_fps}|mf={max_frames}"
    digest = hashlib.md5(key.encode()).hexdigest()
    return CACHE_DIR / f"{digest}.npy"


def extract_clip_features(
    clip: LabeledClip,
    detector: Detector,
    extractor: FeatureExtractor,
    target_fps: float = 1.0,
    max_frames: int = 30,
    use_cache: bool = True,
) -> Optional[np.ndarray]:
    """Return a single (2*n_features,) descriptor for a clip, or None."""
    cache_file = _cache_path(clip, target_fps, max_frames)
    if use_cache and cache_file.exists():
        try:
            return np.load(cache_file)
        except Exception:
            pass

    tracker = CentroidTracker()
    vectors: List[np.ndarray] = []

    try:
        sampler = FrameSampler(
            source=str(clip.video_path),
            target_fps=target_fps,
            max_frames=max_frames,
        )
        for frame in sampler:
            dets = detector.detect(frame.image)
            track_map = tracker.update([d.bbox for d in dets])
            feats = extractor.extract(frame.image, dets, track_map)
            if feats:
                vectors.append(feats[0].vector)
    except Exception as e:
        logger.warning("Failed to process %s: %s", clip.clip_id, e)
        return None

    if len(vectors) < 2:
        return None

    arr = np.asarray(vectors, dtype=np.float32)
    desc = np.concatenate([arr.mean(axis=0), arr.std(axis=0)]).astype(np.float32)

    if use_cache:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache_file, desc)

    return desc


def build_dataset(
    clips: List[LabeledClip],
    target_fps: float = 1.0,
    max_frames: int = 30,
    use_cache: bool = True,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    detector = Detector()
    detector.start()
    extractor = FeatureExtractor()

    X: List[np.ndarray] = []
    y: List[str] = []
    ids: List[str] = []
    skipped = 0

    for i, clip in enumerate(clips):
        if i % 10 == 0:
            logger.info("Extracting %d/%d — %s", i, len(clips), clip.clip_id)
        desc = extract_clip_features(
            clip, detector, extractor, target_fps, max_frames, use_cache
        )
        if desc is None:
            skipped += 1
            continue
        X.append(desc)
        y.append(clip_to_label(clip))
        ids.append(clip.clip_id)

    detector.stop()
    logger.info("Done: %d extracted, %d skipped", len(X), skipped)
    if not X:
        return np.empty((0, 0)), np.array([]), []
    return np.stack(X), np.array(y), ids
