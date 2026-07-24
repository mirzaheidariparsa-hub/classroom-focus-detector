"""Privacy guard.

Enforces the project's anonymity-by-construction principle:

* **No raw frame persistence.** After feature extraction the frame buffer
  is explicitly zeroed so it cannot be accidentally logged or dumped.
* **No identity storage.** Track IDs are session-only; this guard records
  that fact in the audit log and refuses to serialize per-person identities.
* **Optional face blurring** for any debug frame that *must* be saved (off
  by default; ``STORE_RAW_FRAMES`` must be explicitly enabled).
* **Audit log** of privacy-relevant events (frame processed, frame zeroed,
  raw-save attempted, etc.) written to ``logs/privacy_audit.log``.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import List, Optional

import numpy as np

from core.config import Config
from modules.detection.detector import Detection

logger = logging.getLogger(__name__)


class PrivacyGuard:
    def __init__(
        self,
        audit_path: Optional[Path] = None,
        store_raw: bool = Config.STORE_RAW_FRAMES,
        blur_on_save: bool = Config.BLUR_FACES_ON_SAVE,
    ):
        self.store_raw = store_raw
        self.blur_on_save = blur_on_save
        self.audit_path = Path(audit_path or Config.LOG_DIR / "privacy_audit.log")
        self.audit_path.parent.mkdir(parents=True, exist_ok=True)
        self._frames_processed = 0
        self._frames_zeroed = 0
        self._raw_save_attempts = 0

    # ------------------------------------------------------------------
    def _audit(self, event: str, payload: Optional[dict] = None):
        if not Config.AUDIT_LOG:
            return
        record = {"t": time.time(), "event": event}
        if payload:
            record.update(payload)
        try:
            with open(self.audit_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")
        except Exception as e:
            logger.warning("Could not write audit log: %s", e)

    # ------------------------------------------------------------------
    def on_frame_processed(self, n_people: int):
        self._frames_processed += 1
        self._audit("frame_processed", {"n_people": n_people})

    def zero_frame(self, frame: np.ndarray) -> np.ndarray:
        """Overwrite the frame buffer in place and return a zeroed array."""
        if frame is not None:
            frame.fill(0)
            self._frames_zeroed += 1
        self._audit("frame_zeroed")
        return frame

    # ------------------------------------------------------------------
    def safe_save_frame(self, frame: np.ndarray, detections: List[Detection], path: Path) -> bool:
        """Save a frame only if raw storage is enabled; blurs faces first."""
        self._raw_save_attempts += 1
        if not self.store_raw:
            self._audit("raw_save_blocked", {"reason": "STORE_RAW_FRAMES=False", "path": str(path)})
            logger.info("Raw frame save blocked by privacy policy.")
            return False

        out = frame.copy()
        if self.blur_on_save:
            out = self._blur_faces(out, detections)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        import cv2
        ok = cv2.imwrite(str(path), out)
        self._audit("raw_save_allowed", {"path": str(path), "blurred": self.blur_on_save, "ok": ok})
        return ok

    @staticmethod
    def _blur_faces(image: np.ndarray, detections: List[Detection]) -> np.ndarray:
        import cv2
        for det in detections:
            x, y, w, h = det.bbox
            x, y = max(0, x), max(0, y)
            sub = image[y:y + h, x:x + w]
            if sub.size:
                image[y:y + h, x:x + w] = cv2.GaussianBlur(sub, (51, 51), 30)
        return image

    # ------------------------------------------------------------------
    def strip_identities(self, per_person: list) -> list:
        """Remove ephemeral track ids before any persistence/export."""
        cleaned = []
        for item in per_person:
            if isinstance(item, dict):
                item = {k: v for k, v in item.items() if k != "track_id"}
            cleaned.append(item)
        self._audit("identities_stripped", {"n": len(cleaned)})
        return cleaned

    # ------------------------------------------------------------------
    def report(self) -> dict:
        return {
            "frames_processed": self._frames_processed,
            "frames_zeroed": self._frames_zeroed,
            "raw_save_attempts": self._raw_save_attempts,
            "store_raw_frames": self.store_raw,
            "blur_on_save": self.blur_on_save,
            "identity_storage": "none (track ids are session-only)",
        }
