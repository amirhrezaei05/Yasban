#  Multi-Person Tracking System

A local multi-person tracking system built with **YOLOv8** + **ByteTrack** + **OpenCV**.

Designed for overhead camera footage (workplaces, classrooms, kitchens).  
No cloud. No subscriptions. Runs on a normal laptop.



---

#  Features

- **Multi-person detection** — YOLOv8 Nano, people only
- **Persistent IDs** — ByteTrack keeps the same ID through occlusions
- **Per-person colors** — deterministic, stable color per track ID
- **Trajectory trails** — movement history drawn per person
- **Head point estimation** — top-center of bounding box
- **Optional room lines** — line from a fixed camera point to each head
- **Saves output video** — annotated MP4, ready to share

---

# Project Structure

```
person_tracker/
├── config.py           ← All parameters here — start here
├── main.py             ← Run this
├── detector.py         ← YOLOv8 person detection
├── tracker.py          ← ByteTrack ID assignment (via YOLO built-in)
├── track_state.py      ← Per-ID color, history, head point
├── renderer.py         ← All drawing logic
├── utils/
│   ├── __init__.py
│   ├── color_utils.py  ← Deterministic colors from ID
│   └── video_io.py     ← VideoCapture / VideoWriter helpers
├── input/              ← Put your source video here
├── output/             ← Processed video saved here
└── models/             ← YOLO weights auto-downloaded here
```

---

# Quick Start

### 1. Clone & set up

```bash
git clone https://github.com/YOUR_USERNAME/person_tracker.git
cd person_tracker

python -m venv venv
```

**Activate the venv:**

- Mac/Linux: `source venv/bin/activate`
- Windows (PowerShell): `venv\Scripts\activate`

> **Windows users:** If you get a script execution error, run this first:
> ```
> Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
> ```
> Then try activating again.

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

Then install the tracking dependency:

```bash
venv\Scripts\pip.exe install lapx   # Windows
pip install lapx                    # Mac/Linux
```

> **Why `lapx`?** The `lap` package (required by ByteTrack) has compatibility
> issues with Python 3.13. `lapx` is a drop-in replacement that works reliably.
> Always use `venv\Scripts\pip.exe` on Windows to make sure it installs
> inside the venv, not your system Python.

### 3. Add your video

```bash
# Copy any MP4 into the input folder
cp /path/to/your/video.mp4 input/sample.mp4
```

Good test footage: search **"overhead people walking"** or **"top view crowd"**
on [Pexels](https://www.pexels.com) — free to download, no account needed.

### 4. Run

**Windows:**
```bash
venv\Scripts\python.exe main.py
```

**Mac/Linux:**
```bash
python main.py
```

Output is saved to `output/tracked.mp4`.  
Press **Q** to quit the live preview window early.

---

# Key Parameters (`config.py`)

| Parameter | Default | Description |
|---|---|---|
| `INPUT_PATH` | `input/sample.mp4` | Source video path |
| `OUTPUT_PATH` | `output/tracked.mp4` | Output video path |
| `CONFIDENCE_THRESH` | `0.4` | YOLO detection confidence |
| `TRAIL_LENGTH` | `80` | Max past positions per trail |
| `SHOW_TRAILS` | `True` | Draw trajectory trails |
| `SHOW_HEAD_POINT` | `True` | Draw dot at head position |
| `SHOW_HEAD_LINES` | `False` | Draw line from fixed point to head |
| `SHOW_LIVE` | `True` | Show preview window while processing |
| `FIXED_POINT` | `None` | Room anchor point (auto = frame center-top) |

---

# Dependencies

```
ultralytics >= 8.0.0    # YOLOv8 + ByteTrack (built-in)
opencv-python >= 4.8.0  # Video I/O and drawing
numpy >= 1.24.0
lapx                    # Linear assignment for ByteTrack (Python 3.13 compatible)
```

YOLO weights (`yolov8n.pt`, ~6 MB) are auto-downloaded on first run.

---

# Troubleshooting


### Tracking is unstable at the start of the video
This is normal — ByteTrack needs a few seconds to warm up and build
confidence on each track. Performance improves as motion history accumulates.
To reduce early instability, try lowering the confidence threshold in `config.py`:
```python
CONFIDENCE_THRESH = 0.35
TRAIL_LENGTH = 80
```

---

Then find the **Roadmap** section and add one new item:
```markdown
- [ ] Warm-up frame skip — option to discard the first N frames from output
```

---

And finally, find this line in the intro at the very top:
```markdown
Designed for overhead camera footage (workplaces, classrooms, kitchens).
```

Replace it with:
```markdown
Designed for overhead camera footage (workplaces, classrooms, kitchens).
Works best with bright, stable footage and 2–10 people in frame.
Note: ByteTrack has a natural warm-up period — tracking stabilises after
the first few seconds as motion history builds up.
```

Save the file and you're ready to publish! Want me to walk you through pushing to GitHub now?
# Windows: script execution error on `venv\Scripts\activate`
```
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```
# `No module named 'lap'`
ByteTrack requires `lap` for linear assignment. Install it using the venv pip directly:
```bash
venv\Scripts\pip.exe install lapx   # Windows
pip install lapx                    # Mac/Linux
```
Always use `venv\Scripts\pip.exe` on Windows — running plain `pip install`
can install into your system Python instead of the venv.

# `No module named 'scipy'` or scipy errors on Python 3.13
This project uses YOLO's built-in tracking path (`.track()`) which avoids
importing scipy directly. If you see scipy errors, make sure you're using
the latest `main.py` and `tracker.py` from this repo.

# People not being detected
Lower the confidence threshold in `config.py`:
```python
CONFIDENCE_THRESH = 0.25
```

# Trails not visible
Make sure in `config.py`:
```python
SHOW_TRAILS  = True
TRAIL_LENGTH = 80
```

# Codec error on output video
Change the codec in `config.py`:
```python
VIDEO_CODEC = "XVID"
```

# Live preview window doesn't appear
```python
SHOW_LIVE = False   # set in config.py — common on some Windows setups
```

# Very slow processing
Normal on CPU — `yolov8n` is already the fastest/smallest YOLO model.
Expect 5–15 FPS processing speed on a typical laptop.
For faster processing, try a shorter video first or reduce resolution.

---

# Roadmap

- [ ] Colab demo notebook
- [ ] Heatmap overlay of movement density
- [ ] Person count + dwell time statistics (CSV export)
- [ ] Webcam / RTSP stream support
- [ ] Zone-based entry/exit detection

---

# License
MIT
