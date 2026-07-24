"""Phone / object presence detection.

A lightweight heuristic: a phone is usually a small bright rectangular object
held in the lower half of the frame near a person. We use a simple
edge-density + aspect-ratio contour heuristic. This is intentionally cheap
and explainable rather than a trained detector — it provides a *signal*, not
a verdict. Returns a probability in [0, 1].
"""

from __future__ import annotations

import logging
from typing import Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)


def phone_presence_score(
    image: np.ndarray, bbox: Tuple[int, int, int, int]
) -> float:
    """Estimate likelihood a phone-like object is near the person bbox."""
    h, w = image.shape[:2]
    x, y, bw, bh = bbox
    # Search region: lower-center area in front of the person.
    x0 = max(0, int(x - 0.15 * bw))
    y0 = max(0, int(y + 0.4 * bh))
    x1 = min(w, int(x + 1.15 * bw))
    y1 = min(h, int(y + 1.6 * bh))
    if x1 <= x0 or y1 <= y0:
        return 0.0

    roi = image[y0:y1, x0:x1]
    if roi.size == 0:
        return 0.0

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 80, 180)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    best = 0.0
    roi_area = float(roi.shape[0] * roi.shape[1])
    for c in contours:
        a = cv2.contourArea(c)
        if a < 80 or a > 0.15 * roi_area:
            continue
        _, _, cw, ch = cv2.boundingRect(c)
        ar = cw / float(ch + 1e-6)
        if 0.35 < ar < 2.2:  # phones are roughly rectangular
            score = min(1.0, a / (0.02 * roi_area + 1e-6))
            best = max(best, score)
    return float(best)
