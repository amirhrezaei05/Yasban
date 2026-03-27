# =============================================================================
# main.py — Entry point for the multi-person tracking system
# Uses YOLO built-in ByteTrack (.track()) — compatible with Python 3.13
#ahhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhh

import os
import sys
import cv2

import config
from detector    import PersonDetector
from tracker     import PersonTracker
from track_state import TrackStateManager
from renderer    import Renderer
from utils.video_io import open_video, get_video_properties, open_writer


def ensure_output_dir(path: str) -> None:
    directory = os.path.dirname(path)
    if directory and not os.path.exists(directory):
        os.makedirs(directory, exist_ok=True)
        print(f"[INFO] Created output directory: {directory}")


def main() -> None:
    print("=" * 60)
    print("  Multi-Person Tracking System")
    print("=" * 60)

    if not os.path.exists(config.INPUT_PATH):
        print(f"[ERROR] Input video not found: '{config.INPUT_PATH}'")
        print("  -> Update INPUT_PATH in config.py")
        sys.exit(1)

    cap   = open_video(config.INPUT_PATH)
    props = get_video_properties(cap)

    ensure_output_dir(config.OUTPUT_PATH)
    writer = open_writer(
        config.OUTPUT_PATH,
        fps=props["fps"],
        width=props["width"],
        height=props["height"],
        codec=config.VIDEO_CODEC,
    )

    detector = PersonDetector(
        model_path=config.MODEL_PATH,
        conf=config.CONFIDENCE_THRESH,
        iou=config.IOU_THRESH,
    )

    tracker = PersonTracker(fps=props["fps"])

    state_manager = TrackStateManager(trail_length=config.TRAIL_LENGTH)

    renderer = Renderer(
        box_thickness    = config.BOX_THICKNESS,
        label_font_scale = config.LABEL_FONT_SCALE,
        label_thickness  = config.LABEL_THICKNESS,
        trail_thickness  = config.TRAIL_THICKNESS,
        head_radius      = config.HEAD_RADIUS,
        show_trails      = config.SHOW_TRAILS,
        show_head_point  = config.SHOW_HEAD_POINT,
        show_head_lines  = config.SHOW_HEAD_LINES,
        fixed_point      = config.FIXED_POINT,
    )

    print("\n[INFO] Processing started. Press 'q' to quit live preview.\n")

    frame_idx    = 0
    total_frames = props["total_frames"]

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1

        if frame_idx % 50 == 0 or frame_idx == 1:
            pct = (frame_idx / total_frames * 100) if total_frames > 0 else 0
            print(f"  Frame {frame_idx:>5} / {total_frames}  ({pct:5.1f}%)")

        # Detect + track using YOLO built-in ByteTrack
        results = detector.model.track(
            source=frame,
            conf=config.CONFIDENCE_THRESH,
            iou=config.IOU_THRESH,
            classes=[0],
            tracker="bytetrack.yaml",
            persist=True,
            verbose=False,
        )

        tracks = []
        for result in results:
            boxes = result.boxes
            if boxes is None or boxes.id is None:
                continue
            for box, tid in zip(boxes, boxes.id):
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                tracks.append({
                    "id":   int(tid),
                    "bbox": (x1, y1, x2, y2),
                    "conf": float(box.conf[0]),
                })

        active_states = state_manager.update(tracks)
        annotated     = renderer.render(frame, active_states)
        writer.write(annotated)

        if config.SHOW_LIVE:
            preview = annotated
            h, w = annotated.shape[:2]
            if w > 1280:
                scale   = 1280 / w
                preview = cv2.resize(annotated, (1280, int(h * scale)))

            cv2.imshow("Person Tracker — press Q to quit", preview)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                print("\n[INFO] Quit requested by user.")
                break

    cap.release()
    writer.release()
    cv2.destroyAllWindows()

    print(f"\n[INFO] Done. Output saved to: {config.OUTPUT_PATH}")
    print(f"[INFO] Processed {frame_idx} frames total.")


if __name__ == "__main__":
    main()
