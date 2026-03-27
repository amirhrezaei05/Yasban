# =============================================================================
# detector.py — YOLO-based person detector
# Wraps Ultralytics YOLOv8. Only returns detections for the "person" class.
# =============================================================================

import sys
import numpy as np

# Lazy import so a missing ultralytics gives a clear error message
try:
    from ultralytics import YOLO
except ImportError:
    print("[ERROR] 'ultralytics' is not installed.")
    print("  → Run: pip install ultralytics")
    sys.exit(1)


# COCO class index for "person"
PERSON_CLASS_ID = 0


class PersonDetector:
    """
    Loads a YOLO model and runs inference on video frames,
    returning only bounding boxes that correspond to people.
    """

    def __init__(self, model_path: str, conf: float, iou: float):
        """
        Args:
            model_path: Path to the YOLO weights file (e.g. 'yolov8n.pt').
                        If not found locally, ultralytics will auto-download it.
            conf:       Minimum confidence threshold for detections.
            iou:        IoU threshold used for non-max suppression.
        """
        print(f"[INFO] Loading YOLO model from '{model_path}' …")
        try:
            self.model = YOLO(model_path)
        except Exception as e:
            print(f"[ERROR] Failed to load YOLO model: {e}")
            sys.exit(1)

        self.conf = conf
        self.iou  = iou
        print("[INFO] YOLO model loaded successfully.")

    def detect(self, frame: np.ndarray):
        """
        Run YOLO inference on a single frame and return person detections.

        Args:
            frame: A BGR image as a NumPy array (H, W, 3).

        Returns:
            A list of [x1, y1, x2, y2, confidence] for each detected person.
            Coordinates are in pixel space.
        """
        results = self.model.predict(
            source=frame,
            conf=self.conf,
            iou=self.iou,
            classes=[PERSON_CLASS_ID],  # Only detect people
            verbose=False,              # Suppress per-frame console spam
        )

        detections = []
        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue
            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                conf = float(box.conf[0])
                detections.append([x1, y1, x2, y2, conf])

        return detections
