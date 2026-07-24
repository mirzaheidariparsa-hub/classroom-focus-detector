"""DAiSEE dataset preparation.

Expected layout (your upload)::

    DAiSEE/
      Labels/
        TrainLabels.csv
        ValidationLabels.csv
        TestLabels.csv
      DataSet/
        Train/<user>/<clip_id>/<clip_id>.avi
        Validation/...
        Test/...
"""

from __future__ import annotations

import csv
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Optional

logger = logging.getLogger(__name__)

LABEL_FILES = {
    "train": "TrainLabels.csv",
    "val": "ValidationLabels.csv",
    "test": "TestLabels.csv",
}

VIDEO_EXTS = (".avi", ".mp4", ".mov", ".webm", ".mkv")

# Built once per root; maps "1100011002.avi" and "1100011002" -> Path
_CLIP_INDEX: Dict[str, Path] = {}
_INDEX_ROOT: Optional[Path] = None


@dataclass
class LabeledClip:
    clip_id: str
    split: str
    video_path: Path
    engagement: int  # 0..3
    boredom: int
    confusion: int
    frustration: int


def _find_csv(root: Path, name: str) -> Optional[Path]:
    for candidate in [root / "Labels" / name, root / name]:
        if candidate.exists():
            return candidate
    matches = list(root.rglob(name))
    return matches[0] if matches else None


def build_clip_index(root: Path) -> Dict[str, Path]:
    """Scan video files once and build a fast lookup table."""
    global _CLIP_INDEX, _INDEX_ROOT
    root = Path(root)
    if _INDEX_ROOT == root and _CLIP_INDEX:
        return _CLIP_INDEX

    index: Dict[str, Path] = {}
    search_roots = [
        root / "DataSet",
        root / "Data",
        root,
    ]
    for base in search_roots:
        if not base.exists():
            continue
        for ext in VIDEO_EXTS:
            for path in base.rglob(f"*{ext}"):
                name = path.name
                stem = path.stem
                index[name] = path
                index[stem] = path

    _CLIP_INDEX = index
    _INDEX_ROOT = root
    logger.info("Clip index built: %d entries under %s", len(index), root)
    return index


def _find_clip(root: Path, clip_id: str, index: Optional[Dict[str, Path]] = None) -> Optional[Path]:
    index = index or build_clip_index(root)
    clip_id = clip_id.strip()
    if clip_id in index:
        return index[clip_id]
    stem = Path(clip_id).stem
    if stem in index:
        return index[stem]
    for ext in VIDEO_EXTS:
        key = stem + ext
        if key in index:
            return index[key]
    return None


def load_split(root: Path, split: str, max_clips: int = 0) -> List[LabeledClip]:
    root = Path(root)
    csv_name = LABEL_FILES.get(split)
    if csv_name is None:
        raise ValueError(f"Unknown split: {split}")

    csv_path = _find_csv(root, csv_name)
    if csv_path is None:
        raise FileNotFoundError(f"Could not find {csv_name} under {root}")

    index = build_clip_index(root)
    clips: List[LabeledClip] = []
    missing = 0

    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            clip_id = (row.get("ClipID") or row.get("clipID") or row.get("clip_id") or "").strip()
            if not clip_id:
                continue
            video = _find_clip(root, clip_id, index)
            if video is None:
                missing += 1
                continue
            clips.append(
                LabeledClip(
                    clip_id=clip_id,
                    split=split,
                    video_path=video,
                    engagement=int(float(row.get("Engagement", 0))),
                    boredom=int(float(row.get("Boredom", 0))),
                    confusion=int(float(row.get("Confusion", 0))),
                    frustration=int(float(row.get("Frustration", 0))),
                )
            )
            if max_clips and len(clips) >= max_clips:
                break

    if missing:
        logger.warning("Split %s: %d clips in CSV had no matching video file", split, missing)
    logger.info("Loaded %d clips for split=%s", len(clips), split)
    return clips


def dataset_stats(root: Path) -> dict:
    """Quick summary for Step 1 verification."""
    root = Path(root)
    index = build_clip_index(root)
    stats = {"root": str(root), "indexed_videos": len(set(index.values())), "splits": {}}
    for split in LABEL_FILES:
        try:
            clips = load_split(root, split)
            labels = {"engaged": 0, "neutral": 0, "distracted": 0}
            for c in clips:
                if c.engagement >= 3:
                    labels["engaged"] += 1
                elif c.engagement == 2:
                    labels["neutral"] += 1
                else:
                    labels["distracted"] += 1
            stats["splits"][split] = {"clips": len(clips), "labels": labels}
        except FileNotFoundError as e:
            stats["splits"][split] = {"error": str(e)}
    return stats


def iter_splits(root: Path) -> Iterator[tuple]:
    for split in LABEL_FILES:
        try:
            yield split, load_split(root, split)
        except FileNotFoundError as e:
            logger.warning("%s", e)
