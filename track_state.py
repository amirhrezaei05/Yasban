# =============================================================================
# track_state.py — Per-track state manager
# Stores color, bounding box history, and head position for each tracked ID.
# =============================================================================

from collections import deque
from utils.color_utils import id_to_color


class TrackState:
    """
    Holds the visual and historical state for a single tracked person.

    Attributes:
        track_id:   The stable integer ID from ByteTrack.
        color:      BGR color tuple, deterministic from the ID.
        history:    Deque of past head positions (x, y) — used for trails.
        head_point: The most recently estimated head position (x, y).
        bbox:       The most recent bounding box (x1, y1, x2, y2).
    """

    def __init__(self, track_id: int, trail_length: int):
        """
        Args:
            track_id:     ByteTrack integer ID.
            trail_length: Maximum number of head positions to remember.
        """
        self.track_id   = track_id
        self.color      = id_to_color(track_id)
        self.history    = deque(maxlen=trail_length)
        self.head_point = None
        self.bbox       = None

    def update(self, bbox: tuple[int, int, int, int]) -> None:
        """
        Update the stored bounding box and compute the head point.
        Also appends the new head point to the trajectory history.

        Args:
            bbox: (x1, y1, x2, y2) in pixel coordinates.
        """
        self.bbox = bbox
        self.head_point = self._estimate_head(bbox)
        self.history.append(self.head_point)

    @staticmethod
    def _estimate_head(bbox: tuple[int, int, int, int]) -> tuple[int, int]:
        """
        Estimate the head position from a bounding box.

        Simple heuristic: top-center of the bounding box.
        Works well for overhead camera views where heads are at the top
        of the detected rectangle.

        Args:
            bbox: (x1, y1, x2, y2)

        Returns:
            (cx, y1) — horizontal center, top edge.
        """
        x1, y1, x2, y2 = bbox
        cx = (x1 + x2) // 2
        return (cx, y1)


class TrackStateManager:
    """
    Manages TrackState objects for all currently active tracked people.
    Creates new states on first sight of an ID, updates existing ones.
    """

    def __init__(self, trail_length: int):
        """
        Args:
            trail_length: Passed to each TrackState for history size.
        """
        self.trail_length = trail_length
        self._states: dict[int, TrackState] = {}

    def update(self, tracks: list[dict]) -> list[TrackState]:
        """
        Update state for all active tracks this frame.

        New IDs get a fresh TrackState.
        Existing IDs get their bbox and history updated.

        Args:
            tracks: List of track dicts from tracker.py:
                    [{"id": int, "bbox": (x1,y1,x2,y2), "conf": float}, ...]

        Returns:
            List of TrackState objects — one per active track this frame.
        """
        active_states = []

        for track in tracks:
            tid  = track["id"]
            bbox = track["bbox"]

            # Create a new state object the first time we see this ID
            if tid not in self._states:
                self._states[tid] = TrackState(tid, self.trail_length)

            state = self._states[tid]
            state.update(bbox)
            active_states.append(state)

        return active_states

    def get(self, track_id: int) -> TrackState | None:
        """Retrieve a specific track's state by ID, or None if not found."""
        return self._states.get(track_id)
