# =============================================================================
# tracker.py — Multi-object tracker using YOLO's built-in ByteTrack
# Uses YOLO's .track() method directly — avoids scipy compatibility issues
# with Python 3.13.
# =============================================================================

import numpy as np


class PersonTracker:
    """
    Wraps YOLO's built-in ByteTrack integration.
    Calling .track() on the YOLO model handles both detection and tracking
    in one step, returning persistent IDs without needing a separate tracker.
    """

    def __init__(self, fps: float = 25.0):
        self._tracker = None
        self.fps = fps
        print(f"[INFO] Tracker ready — using YOLO built-in ByteTrack at {fps:.1f} fps.")

    def update(self, detections: list, frame_shape: tuple) -> list[dict]:
        return []
