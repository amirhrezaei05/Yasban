# =============================================================================
# config.py — All tunable parameters for the person tracking system
# Edit these values to customize behavior without touching any other file.
# =============================================================================

# -----------------------------------------------------------------------------
# Paths
# -----------------------------------------------------------------------------
INPUT_PATH = r"C:\Users\Amir Hossein\project\yasban\person-tracker\input\first.mp4"   # Path to your source video
OUTPUT_PATH = "output/tracked.mp4" # Where the processed video will be saved

# -----------------------------------------------------------------------------
# Model settings
# -----------------------------------------------------------------------------
MODEL_PATH        = "yolov8n.pt"  # YOLO model weight file (auto-downloads if missing)
CONFIDENCE_THRESH = 0.4           # Minimum detection confidence (0.0 – 1.0)
IOU_THRESH        = 0.5           # IoU threshold for non-max suppression

# -----------------------------------------------------------------------------
# Tracker settings
# -----------------------------------------------------------------------------
TRACKER_CONFIG = "bytetrack.yaml"  # ByteTrack config bundled with ultralytics

# -----------------------------------------------------------------------------
# Visualization settings
# -----------------------------------------------------------------------------
BOX_THICKNESS        = 2     # Bounding box line thickness (pixels)
LABEL_FONT_SCALE     = 0.55  # Size of the ID label text
LABEL_THICKNESS      = 1     # Label text stroke thickness
TRAIL_LENGTH         = 40    # Max number of past head positions kept per track
TRAIL_THICKNESS      = 2     # Trajectory line thickness (pixels)
HEAD_RADIUS          = 5     # Circle radius drawn at estimated head position

# -----------------------------------------------------------------------------
# Feature flags
# -----------------------------------------------------------------------------
SHOW_TRAILS      = True   # Draw trajectory trail lines per tracked person
SHOW_HEAD_POINT  = True   # Draw a dot at the estimated head position
SHOW_HEAD_LINES  = False  # Draw a line from a fixed room point to each head
SHOW_LIVE        = True   # Display a live preview window while processing

# -----------------------------------------------------------------------------
# "Camera" fixed point — used when SHOW_HEAD_LINES is True
# This is a pixel coordinate in the video frame (e.g. top-center of room).
# Set to None to auto-use the frame center.
# -----------------------------------------------------------------------------
FIXED_POINT = None  # e.g. (640, 0) for top-center of a 1280-wide frame

# -----------------------------------------------------------------------------
# Output video codec
# Fallback order: mp4v → XVID (in video_io.py)
# -----------------------------------------------------------------------------
VIDEO_CODEC = "mp4v"
