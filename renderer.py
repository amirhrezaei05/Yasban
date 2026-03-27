# =============================================================================
# renderer.py — Frame annotation: boxes, trails, head points, labels, lines
# All drawing is done here so main.py stays clean.
# =============================================================================

import cv2
import numpy as np
from track_state import TrackState


class Renderer:
    """
    Draws all visual overlays onto a video frame for one frame worth of tracks.
    Configured entirely from config.py values passed at construction time.
    """

    def __init__(
        self,
        box_thickness:    int,
        label_font_scale: float,
        label_thickness:  int,
        trail_thickness:  int,
        head_radius:      int,
        show_trails:      bool,
        show_head_point:  bool,
        show_head_lines:  bool,
        fixed_point:      tuple[int, int] | None,
    ):
        self.box_thickness    = box_thickness
        self.label_font_scale = label_font_scale
        self.label_thickness  = label_thickness
        self.trail_thickness  = trail_thickness
        self.head_radius      = head_radius
        self.show_trails      = show_trails
        self.show_head_point  = show_head_point
        self.show_head_lines  = show_head_lines
        self.fixed_point      = fixed_point  # Set at first frame if None

    def render(
        self,
        frame:  np.ndarray,
        states: list[TrackState],
    ) -> np.ndarray:
        """
        Annotate a frame with all active track overlays.

        Drawing order (back to front):
            1. Trajectory trails      (drawn first so boxes render on top)
            2. Head-to-fixed-point lines
            3. Bounding boxes
            4. Head point dots
            5. ID labels

        Args:
            frame:  BGR image array to annotate (modified in-place).
            states: List of active TrackState objects for this frame.

        Returns:
            The annotated frame (same object as input).
        """
        # Resolve fixed point to frame center if not configured
        if self.fixed_point is None:
            h, w = frame.shape[:2]
            self.fixed_point = (w // 2, 0)

        # --- Pass 1: Trails (drawn underneath everything else) ---
        if self.show_trails:
            for state in states:
                self._draw_trail(frame, state)

        # --- Pass 2: Head lines (connecting fixed room point to each head) ---
        if self.show_head_lines:
            for state in states:
                self._draw_head_line(frame, state)

        # --- Pass 3: Bounding boxes + labels + head points ---
        for state in states:
            self._draw_box(frame, state)

            if self.show_head_point and state.head_point:
                self._draw_head_point(frame, state)

            self._draw_label(frame, state)

        return frame

    # -------------------------------------------------------------------------
    # Private drawing methods
    # -------------------------------------------------------------------------

    def _draw_box(self, frame: np.ndarray, state: TrackState) -> None:
        """Draw a colored bounding rectangle around the person."""
        x1, y1, x2, y2 = state.bbox
        cv2.rectangle(
            frame,
            (x1, y1), (x2, y2),
            state.color,
            self.box_thickness,
        )

    def _draw_label(self, frame: np.ndarray, state: TrackState) -> None:
        """Draw the track ID as a small filled label above the bounding box."""
        if state.bbox is None:
            return

        x1, y1, _, _ = state.bbox
        label = f"ID {state.track_id}"

        # Measure text so we can size the background rectangle
        (text_w, text_h), baseline = cv2.getTextSize(
            label,
            cv2.FONT_HERSHEY_SIMPLEX,
            self.label_font_scale,
            self.label_thickness,
        )

        # Position label above the box; clamp to frame top if needed
        label_y = max(y1 - 6, text_h + 4)

        # Filled background pill for readability
        cv2.rectangle(
            frame,
            (x1, label_y - text_h - 4),
            (x1 + text_w + 6, label_y + baseline),
            state.color,
            cv2.FILLED,
        )

        # White text on colored background
        cv2.putText(
            frame,
            label,
            (x1 + 3, label_y - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            self.label_font_scale,
            (255, 255, 255),
            self.label_thickness,
            cv2.LINE_AA,
        )

    def _draw_trail(self, frame: np.ndarray, state: TrackState) -> None:
        """
        Draw the trajectory trail as a series of connected line segments.
        """
        pts = list(state.history)
        if len(pts) < 2:
            return

        for i in range(1, len(pts)):
            cv2.line(
                frame,
                pts[i - 1],
                pts[i],
                state.color,
                self.trail_thickness,
                cv2.LINE_AA,
            )

    def _draw_head_point(self, frame: np.ndarray, state: TrackState) -> None:
        """Draw a filled circle at the estimated head position."""
        cv2.circle(
            frame,
            state.head_point,
            self.head_radius,
            state.color,
            cv2.FILLED,
        )
        # White outline for visibility on varied backgrounds
        cv2.circle(
            frame,
            state.head_point,
            self.head_radius,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    def _draw_head_line(self, frame: np.ndarray, state: TrackState) -> None:
        """Draw a dashed line from the fixed room point to the person's head."""
        if state.head_point is None:
            return

        self._draw_dashed_line(
            frame,
            self.fixed_point,
            state.head_point,
            state.color,
            thickness=1,
            dash_length=10,
            gap_length=6,
        )

    @staticmethod
    def _draw_dashed_line(
        frame:       np.ndarray,
        pt1:         tuple[int, int],
        pt2:         tuple[int, int],
        color:       tuple[int, int, int],
        thickness:   int   = 1,
        dash_length: int   = 10,
        gap_length:  int   = 6,
    ) -> None:
        """Draw a dashed line between two points using short solid segments."""
        x1, y1 = pt1
        x2, y2 = pt2
        dx, dy  = x2 - x1, y2 - y1
        length  = np.hypot(dx, dy)

        if length == 0:
            return

        # Unit vector along the line
        ux, uy = dx / length, dy / length
        step    = dash_length + gap_length
        pos     = 0.0

        while pos < length:
            start_x = int(x1 + ux * pos)
            start_y = int(y1 + uy * pos)
            end_pos = min(pos + dash_length, length)
            end_x   = int(x1 + ux * end_pos)
            end_y   = int(y1 + uy * end_pos)

            cv2.line(frame, (start_x, start_y), (end_x, end_y), color, thickness, cv2.LINE_AA)
            pos += step
