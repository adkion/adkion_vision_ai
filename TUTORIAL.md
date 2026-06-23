# 📚 Complete Beginner Tutorial — YOLO + SORT Person Counter

> **Who is this for?** Anyone new to computer vision who wants to understand how YOLO
> object detection and SORT tracking work, and how to set up and run this project from
> scratch using the terminal.

---

## Table of Contents

1. [What Does This Project Do?](#1-what-does-this-project-do)
2. [Understanding YOLO — Object Detection](#2-understanding-yolo--object-detection)
3. [Understanding SORT — Object Tracking](#3-understanding-sort--object-tracking)
4. [How YOLO + SORT Work Together](#4-how-yolo--sort-work-together)
5. [Prerequisites — What You Need Before Starting](#5-prerequisites--what-you-need-before-starting)
6. [Step-by-Step Setup (Terminal Commands)](#6-step-by-step-setup-terminal-commands)
7. [How to Run the Project](#7-how-to-run-the-project)
8. [Understanding the Code — File by File](#8-understanding-the-code--file-by-file)
9. [Configuration & Tuning](#9-configuration--tuning)
10. [Keyboard Controls While Running](#10-keyboard-controls-while-running)
11. [Common Errors & Troubleshooting](#11-common-errors--troubleshooting)
12. [Next Steps & Learning Resources](#12-next-steps--learning-resources)

---

## 1. What Does This Project Do?

This project opens your **webcam** (or a video file), and in real-time:

1. **Detects people** in every frame using **YOLOv11**
2. **Tracks each person** across frames using **SORT** (so each person gets a unique ID)
3. **Classifies gender** (Male/Female) using a lightweight OpenCV DNN face model
4. **Displays a dashboard** showing live person count, gender stats, and FPS

```
┌──────────────────────────────────────────────────┐
│                                                  │
│   Webcam Feed with:                              │
│   • Bounding boxes around each person            │
│   • Unique ID labels (ID:1, ID:2, ...)           │
│   • Gender labels (Male/Female)                  │
│   • Live dashboard (count, FPS, gender stats)    │
│                                                  │
└──────────────────────────────────────────────────┘
```

---

## 2. Understanding YOLO — Object Detection

### What is YOLO?

**YOLO** stands for **"You Only Look Once"**. It is a deep learning model that can
detect objects in an image in a single pass.

### How Does YOLO Work? (Simple Explanation)

Traditional object detectors scan an image in pieces. YOLO is different — it looks at
the **entire image once** and predicts all objects simultaneously.

```
Input Image ──► YOLO Neural Network ──► List of Detections
                                         │
                                         ├── Person at (x1, y1, x2, y2) conf: 0.95
                                         ├── Person at (x1, y1, x2, y2) conf: 0.87
                                         └── Car at (x1, y1, x2, y2) conf: 0.92
```

**Step-by-step:**

1. **Divide** the image into a grid (e.g., 13×13 cells)
2. Each cell **predicts** bounding boxes and confidence scores
3. Each cell also predicts **class probabilities** (person, car, dog, etc.)
4. **Non-Maximum Suppression (NMS)** removes duplicate/overlapping boxes
5. Final output: a list of objects with their **bounding box coordinates** and **class**

### Key YOLO Concepts

| Concept | Meaning |
|---------|---------|
| **Bounding Box** | A rectangle `[x1, y1, x2, y2]` around a detected object |
| **Confidence Score** | How sure the model is (0.0 to 1.0) that the box contains an object |
| **Class** | What type of object it is (person = class 0 in COCO dataset) |
| **NMS** | Post-processing to remove duplicate overlapping boxes |

### YOLO Versions Used Here

This project uses **YOLOv11 nano** (`yolo11n.pt`), which is:
- **Ultralytics** implementation (Python library: `ultralytics`)
- **Nano model** — the smallest and fastest variant (~5.6 MB)
- Trained on the **COCO dataset** (80 object classes, including "person")

### YOLO in This Project's Code

In `person_counter.py`, YOLO detection happens in the `_detect_persons()` method:

```python
# Load the model (done once at startup)
self.model = YOLO("yolo11n.pt")

# Run detection on a frame
results = self.model(frame, verbose=False, conf=0.5)

# Extract person detections (class ID 0 = person)
for result in results:
    for box in result.boxes:
        cls = int(box.cls[0])           # Class ID
        if cls == 0:                     # 0 = person
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()  # Bounding box
            conf = float(box.conf[0])    # Confidence score
            detections.append([x1, y1, x2, y2, conf])
```

### Available YOLO Model Sizes

| Model | File | Size | Speed | Accuracy |
|-------|------|------|-------|----------|
| Nano | `yolo11n.pt` | ~5.6 MB | ⚡ Fastest | Good |
| Small | `yolo11s.pt` | ~19 MB | Fast | Better |
| Medium | `yolo11m.pt` | ~67 MB | Medium | Great |
| Large | `yolo11l.pt` | ~175 MB | Slow | Excellent |
| XLarge | `yolo11x.pt` | ~350 MB | Slowest | Best |

> **Tip:** Start with `yolo11n.pt` (nano). If you need higher accuracy and have a good
> GPU, try `yolo11s.pt` or `yolo11m.pt`.

---

## 3. Understanding SORT — Object Tracking

### The Problem: Why Tracking?

YOLO detects objects **per frame**, but it doesn't know that the person in Frame 1 is
the **same** person in Frame 2. Without tracking:

```
Frame 1: Person detected at (100, 200)  ← Who is this?
Frame 2: Person detected at (105, 203)  ← Same person? New person?
Frame 3: Person detected at (110, 205)  ← ???
```

**SORT solves this** by assigning a **unique ID** to each person and following them
across frames.

### What is SORT?

**SORT** = **Simple Online and Realtime Tracking**

It uses two classic algorithms:

1. **Kalman Filter** — Predicts where an object will be in the next frame
2. **Hungarian Algorithm** — Matches new detections to existing tracks

### How SORT Works (Step-by-Step)

```
Frame N detections          Existing Tracks (from Frame N-1)
  ┌─────────────┐            ┌─────────────┐
  │ Detection A  │            │ Track 1 (predicted pos) │
  │ Detection B  │            │ Track 2 (predicted pos) │
  │ Detection C  │            │ Track 3 (predicted pos) │
  └─────────────┘            └─────────────┘
         │                           │
         └─────────┬─────────────────┘
                   │
           ┌───────▼───────┐
           │  Hungarian     │  ← Match detections to tracks
           │  Algorithm     │    using IOU (overlap)
           │  (IOU matrix)  │
           └───────┬───────┘
                   │
        ┌──────────┼──────────┐
        ▼          ▼          ▼
   Matched     Unmatched    Unmatched
   Pairs       Detections   Tracks
     │              │           │
     ▼              ▼           ▼
   Update      Create new   Keep alive or
   Kalman      Track        delete if too old
   Filter
```

**In plain English:**

1. **Predict**: For each existing track, the Kalman Filter predicts where it will be in
   the next frame
2. **Match**: Compare new detections with predicted positions using **IOU** (Intersection
   over Union — how much two boxes overlap)
3. **Update**: Matched tracks get updated with the new detection position
4. **Create**: Unmatched detections become new tracks (new person appeared)
5. **Delete**: Tracks with no match for too many frames are removed (person left)

### Key SORT Concepts

| Concept | Meaning |
|---------|---------|
| **Kalman Filter** | A mathematical model that predicts an object's next position based on its velocity |
| **IOU (Intersection over Union)** | Measures overlap between two boxes (0 = no overlap, 1 = perfect overlap) |
| **Hungarian Algorithm** | Finds the optimal one-to-one matching between detections and tracks |
| **Track Age** | How many frames a track has existed |
| **Max Age** | How long to keep a "lost" track before deleting it (default: 30 frames) |
| **Min Hits** | Minimum detections before a track is considered "confirmed" (default: 3) |

### IOU Explained Visually

```
  ┌────────────┐
  │   Box A    │
  │   ┌────────┼────────┐
  │   │ OVER-  │        │
  │   │  LAP   │ Box B  │
  └───┼────────┘        │
      │                 │
      └─────────────────┘

IOU = Area of Overlap / Area of Union

IOU = 0.0  → No overlap at all (different objects)
IOU = 0.5  → Half overlapping (probably same object)
IOU = 1.0  → Identical boxes (definitely same object)
```

### SORT in This Project's Code

The tracking is implemented in `sort_tracker.py`. Here's the key flow:

```python
# Initialize the tracker
tracker = Sort(max_age=30, min_hits=3, iou_threshold=0.3)

# Every frame:
detections = np.array([
    [x1, y1, x2, y2, confidence],   # Person 1
    [x1, y1, x2, y2, confidence],   # Person 2
])

# Update tracker → returns tracked objects with IDs
tracked = tracker.update(detections)
# tracked = [[x1, y1, x2, y2, track_id], ...]
```

### Kalman Filter State in This Project

The Kalman Filter tracks each person using 7 state variables:

```
State = [x_center, y_center, area, aspect_ratio, vx, vy, v_area]
         ────────────────────────────────────────  ──────────────
         Position & shape                          Velocities
```

This lets the filter predict not just where a person **is**, but where they're
**going** based on their velocity.

---

## 4. How YOLO + SORT Work Together

Here's the complete pipeline that runs **every single frame**:

```
┌─────────────────────────────────────────────────────────────────┐
│                    PER-FRAME PIPELINE                           │
│                                                                 │
│  ┌──────────┐    ┌──────────────┐    ┌──────────────────────┐  │
│  │  Webcam   │──►│  YOLOv11     │──►│  SORT Tracker         │  │
│  │  Frame    │   │  Detection   │   │  (Kalman + Hungarian) │  │
│  └──────────┘    └──────────────┘   └──────────┬───────────┘  │
│                                                  │              │
│                        ┌─────────────────────────┘              │
│                        ▼                                        │
│              ┌──────────────────┐                               │
│              │  Gender Classify  │  (face detection + gender    │
│              │  (OpenCV DNN)     │   classification on crop)    │
│              └────────┬─────────┘                               │
│                       ▼                                         │
│              ┌──────────────────┐                               │
│              │  Draw on Frame    │  (boxes, IDs, labels,       │
│              │  + Dashboard      │   dashboard overlay)         │
│              └────────┬─────────┘                               │
│                       ▼                                         │
│              ┌──────────────────┐                               │
│              │  Display Window   │                              │
│              └──────────────────┘                               │
└─────────────────────────────────────────────────────────────────┘
```

In code (`person_counter.py` → `process_frame` method):

```python
def process_frame(self, frame):
    # Step 1: YOLO detects all persons → [[x1,y1,x2,y2,conf], ...]
    detections = self._detect_persons(frame)

    # Step 2: SORT assigns/updates track IDs → [[x1,y1,x2,y2,id], ...]
    tracked_objects = self.tracker.update(detections)

    # Step 3: For each tracked person, classify gender & draw
    for obj in tracked_objects:
        bbox = obj[:4]
        track_id = int(obj[4])
        gender_info = self.gender_classifier.classify(frame, bbox, track_id)
        Visualizer.draw_person_box(frame, bbox, track_id, gender_info)

    # Step 4: Draw the stats dashboard overlay
    Visualizer.draw_dashboard(frame, stats, self.fps, ...)
```

---

## 5. Prerequisites — What You Need Before Starting

### Required Software

| Software | Version | Purpose | Download Link |
|----------|---------|---------|---------------|
| **Python** | 3.9 – 3.12 | Programming language | [python.org](https://www.python.org/downloads/) |
| **pip** | (bundled) | Python package manager | Comes with Python |
| **Git** | Any | Version control (optional) | [git-scm.com](https://git-scm.com/) |

### Hardware Requirements

| Component | Minimum | Recommended |
|-----------|---------|-------------|
| **CPU** | Any modern CPU | Intel i5 / AMD Ryzen 5 or better |
| **RAM** | 4 GB | 8 GB+ |
| **GPU** | Not required | NVIDIA GPU with CUDA (for faster inference) |
| **Webcam** | Built-in or USB webcam | Any working webcam |

### Verify Python is Installed

Open your terminal (PowerShell on Windows) and run:

```powershell
python --version
```

Expected output:

```
Python 3.11.x    (or any version from 3.9 to 3.12)
```

If Python is not installed, download it from [python.org](https://www.python.org/downloads/).
**Important**: During installation, check ✅ **"Add Python to PATH"**.

---

## 6. Step-by-Step Setup (Terminal Commands)

### Step 1: Open Terminal

- **Windows**: Press `Win + R`, type `powershell`, press Enter
- Or open **VS Code** and use the integrated terminal (`Ctrl + ~`)

### Step 2: Navigate to the Project Folder

```powershell
cd E:\AG_Workspace\DemoAi
```

### Step 3: Create a Virtual Environment

A **virtual environment** keeps this project's packages separate from your system Python.

```powershell
# Create a virtual environment called "venv"
python -m venv venv
```

### Step 4: Activate the Virtual Environment

```powershell
# Windows (PowerShell)
.\venv\Scripts\Activate.ps1
```

> **Note:** If you get a "running scripts is disabled" error, run this first:
> ```powershell
> Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
> ```

After activation, you'll see `(venv)` at the beginning of your prompt:

```
(venv) PS E:\AG_Workspace\DemoAi>
```

### Step 5: Install Dependencies

```powershell
pip install -r requirements.txt
```

This installs all required packages:

| Package | What It Does |
|---------|-------------|
| `ultralytics` | YOLOv11 object detection framework |
| `opencv-python` | Image/video processing (OpenCV) |
| `numpy` | Numerical arrays and math |
| `filterpy` | Kalman Filter implementation (used by SORT) |
| `scipy` | Hungarian Algorithm for matching (used by SORT) |
| `lap` | Linear Assignment Problem solver (alternative matching) |
| `deepface` | Face analysis library (optional, for gender classification) |
| `tf-keras` | TensorFlow/Keras backend for DeepFace |

> ⏱️ **This may take 5–15 minutes** depending on your internet speed. The `ultralytics`
> and `deepface` packages are the largest.

### Step 6: Download Gender Classification Models

The gender classification feature needs additional model files (~55 MB total):

```powershell
# Primary method (uses Google Drive via gdown)
python download_models.py
```

If that fails (Google Drive rate limit), use the alternative:

```powershell
# Backup method (uses GitHub raw links)
python quick_download.py
```

### Step 7: Download the YOLO Model (Automatic)

The YOLO model (`yolo11n.pt`) downloads **automatically** the first time you run the
app. If the file already exists in the project folder, it won't re-download.

### ✅ Setup Complete!

Your project folder should now look like this:

```
DemoAi/
├── venv/                    ← Virtual environment (created in Step 3)
├── models/                  ← Gender classification models (Step 6)
│   ├── face_deploy.prototxt
│   ├── face_net.caffemodel
│   ├── gender_deploy.prototxt
│   └── gender_net.caffemodel
├── screenshots/             ← Saved screenshots (auto-created)
├── person_counter.py        ← Main application
├── sort_tracker.py          ← SORT tracking algorithm
├── download_models.py       ← Model download script
├── quick_download.py        ← Backup model download script
├── requirements.txt         ← Python dependencies
├── yolo11n.pt               ← YOLO model file
├── README.md                ← Project readme
└── TUTORIAL.md              ← This tutorial
```

---

## 7. How to Run the Project

> **Important**: Always make sure your virtual environment is activated first!
> ```powershell
> .\venv\Scripts\Activate.ps1
> ```

### Basic Run (Default Webcam)

```powershell
python person_counter.py
```

This will:
1. Load the YOLOv11 nano model
2. Open your default webcam (camera index 0)
3. Start detecting and tracking people
4. Show a live window with bounding boxes and dashboard

### Run with a Different Camera

If you have multiple cameras:

```powershell
# Use camera 1 (second camera)
python person_counter.py --source 1

# Use camera 2 (third camera)
python person_counter.py --source 2
```

### Run on a Video File

```powershell
# Use a local video file
python person_counter.py --source "C:\Users\YourName\Videos\test_video.mp4"

# Use a video in the project folder
python person_counter.py --source my_video.avi
```

### Use a Bigger YOLO Model (More Accurate)

```powershell
# Use the "small" model (automatically downloads if not present)
python person_counter.py --model yolo11s.pt

# Use the "medium" model
python person_counter.py --model yolo11m.pt
```

### Adjust Detection Confidence

```powershell
# Lower confidence = detect more objects (but more false positives)
python person_counter.py --confidence 0.3

# Higher confidence = fewer detections (but more reliable)
python person_counter.py --confidence 0.7
```

### Disable Gender Classification (Faster)

```powershell
python person_counter.py --no-gender
```

### Combine Multiple Options

```powershell
# Video file + small model + low confidence + no gender
python person_counter.py --source video.mp4 --model yolo11s.pt --confidence 0.4 --no-gender
```

### Full Command-Line Help

```powershell
python person_counter.py --help
```

Output:

```
usage: person_counter.py [-h] [--source SOURCE] [--model MODEL]
                         [--confidence CONFIDENCE] [--no-gender]

Person Counter with Gender Classification (YOLOv11 + SORT)

options:
  -h, --help            show this help message and exit
  --source SOURCE       Video source: camera index (0, 1, ...) or video file path
  --model MODEL         YOLOv11 model to use (default: yolo11n.pt)
  --confidence CONFIDENCE
                        Detection confidence threshold (default: 0.5)
  --no-gender           Disable gender classification
```

---

## 8. Understanding the Code — File by File

### 📄 `person_counter.py` — Main Application

This is the heart of the project. It contains 4 main classes:

| Class | Purpose |
|-------|---------|
| `Config` | Stores all settings (model paths, colors, thresholds) |
| `GenderClassifier` | Detects faces and classifies gender using OpenCV DNN |
| `Visualizer` | Draws bounding boxes, labels, and the dashboard on frames |
| `PersonCounter` | Main loop: captures frames, detects, tracks, draws, displays |

**Key methods in `PersonCounter`:**

```python
__init__()          # Loads YOLO model, initializes SORT tracker
_detect_persons()   # Runs YOLO on a frame, returns person detections
process_frame()     # Full pipeline: detect → track → classify → draw
run()               # Main loop: read camera → process → display → handle keys
reset()             # Resets all counters and tracker state
save_screenshot()   # Saves current frame as a JPEG image
```

### 📄 `sort_tracker.py` — SORT Tracking Algorithm

Contains the tracking logic with 3 main components:

| Component | Purpose |
|-----------|---------|
| `iou_batch()` | Computes IOU between two sets of bounding boxes |
| `associate_detections_to_trackers()` | Matches detections to tracks using Hungarian algorithm |
| `KalmanBoxTracker` | Manages a single tracked object's Kalman Filter state |
| `Sort` | Main tracker class: manages all `KalmanBoxTracker` instances |

**Key methods in `Sort`:**

```python
update(detections)  # Feed new detections, get back tracked objects with IDs
reset()             # Clear all tracks and start fresh
```

### 📄 `download_models.py` — Model Downloader

Downloads the face detection and gender classification models:

- `face_deploy.prototxt` + `face_net.caffemodel` — SSD face detector
- `gender_deploy.prototxt` + `gender_net.caffemodel` — Gender classifier

### 📄 `quick_download.py` — Backup Model Downloader

Same as above but uses alternative GitHub URLs (if Google Drive is blocked).

### 📄 `requirements.txt` — Dependencies

Lists all Python packages needed. Used by `pip install -r requirements.txt`.

---

## 9. Configuration & Tuning

All settings are in the `Config` class inside `person_counter.py`:

### YOLO Settings

```python
YOLO_MODEL = "yolo11n.pt"    # Model file to use
YOLO_CONFIDENCE = 0.5        # Minimum confidence (0.0 - 1.0)
PERSON_CLASS_ID = 0           # COCO class ID for "person"
```

- **Lower `YOLO_CONFIDENCE`** (e.g., 0.3) → detects more people, but may have false positives
- **Higher `YOLO_CONFIDENCE`** (e.g., 0.7) → fewer detections, but more accurate

### SORT Settings

```python
SORT_MAX_AGE = 30            # Frames before a lost track is deleted
SORT_MIN_HITS = 3            # Frames before a new track is confirmed
SORT_IOU_THRESHOLD = 0.3     # Minimum overlap to match detection to track
```

- **`MAX_AGE`**: If a person is hidden behind something for 30 frames, their track
  survives. Increase this for crowded scenes where people are frequently occluded.
- **`MIN_HITS`**: A person must be detected in 3 consecutive frames before they get
  a track ID. This prevents false tracks from noise.
- **`IOU_THRESHOLD`**: How much overlap is needed to say "this detection is the same
  person as that track." Lower values match more loosely.

### Gender Classification Settings

```python
GENDER_ENABLED = True         # Enable/disable gender classification
GENDER_ANALYSIS_INTERVAL = 10 # Re-analyze every 10 frames (not every frame)
GENDER_CONFIDENCE_THRESHOLD = 0.55  # Minimum confidence to assign gender
```

- **`GENDER_ANALYSIS_INTERVAL`**: Gender doesn't change frame-to-frame, so analyzing
  every 10 frames saves CPU while being accurate enough.

---

## 10. Keyboard Controls While Running

Once the application window is open, use these keyboard shortcuts:

| Key | Action | Description |
|-----|--------|-------------|
| **Q** | Quit | Closes the application |
| **ESC** | Quit | Same as Q |
| **R** | Reset | Resets all person counters and tracker |
| **S** | Screenshot | Saves current frame to `screenshots/` folder |
| **G** | Gender Toggle | Turns gender classification on/off |

When you quit (Q or ESC), the terminal prints **final statistics**:

```
========================================
  FINAL STATISTICS
========================================
  Total persons tracked: 12
  Male:                  7
  Female:                5
========================================
```

---

## 11. Common Errors & Troubleshooting

### ❌ "python is not recognized as an internal or external command"

**Cause:** Python is not in your system PATH.

**Fix:**
1. Reinstall Python from [python.org](https://www.python.org/downloads/)
2. Check ✅ **"Add Python to PATH"** during installation
3. Restart your terminal

### ❌ "ModuleNotFoundError: No module named 'ultralytics'"

**Cause:** Dependencies are not installed, or venv is not activated.

**Fix:**
```powershell
# Make sure venv is activated
.\venv\Scripts\Activate.ps1

# Reinstall dependencies
pip install -r requirements.txt
```

### ❌ "Could not open video source!"

**Cause:** No webcam connected, or wrong camera index.

**Fix:**
- Make sure your webcam is plugged in and not used by another app
- Try a different camera index: `python person_counter.py --source 1`
- Test with a video file instead: `python person_counter.py --source video.mp4`

### ❌ "Gender models not found. Run: python download_models.py"

**Cause:** The gender classification model files are missing.

**Fix:**
```powershell
python download_models.py
# OR if that fails:
python quick_download.py
```

### ❌ "Running scripts is disabled on this system" (PowerShell)

**Cause:** PowerShell execution policy blocks the venv activation script.

**Fix:**
```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

### ❌ Application is very slow (low FPS)

**Possible fixes:**
1. Disable gender classification: `python person_counter.py --no-gender`
2. Use the nano model (default): `--model yolo11n.pt`
3. Lower camera resolution by modifying `Config` in `person_counter.py`
4. Install CUDA-enabled PyTorch if you have an NVIDIA GPU

### ❌ "pip install" is very slow or fails

**Fix:**
```powershell
# Use a faster mirror
pip install -r requirements.txt -i https://pypi.org/simple/

# Or install packages one by one to isolate the issue
pip install ultralytics
pip install opencv-python
pip install filterpy scipy lap
```

---

## 12. Next Steps & Learning Resources

### Want to Learn More About YOLO?

| Resource | Link |
|----------|------|
| Ultralytics YOLO Docs | [docs.ultralytics.com](https://docs.ultralytics.com/) |
| YOLOv11 Paper | Search for "YOLOv11 Ultralytics" on Google Scholar |
| COCO Dataset (80 classes) | [cocodataset.org](https://cocodataset.org/) |
| Train Custom YOLO Model | [Ultralytics Training Guide](https://docs.ultralytics.com/modes/train/) |

### Want to Learn More About SORT?

| Resource | Link |
|----------|------|
| Original SORT Paper | [arxiv.org/abs/1602.00763](https://arxiv.org/abs/1602.00763) |
| Deep SORT (improved) | [arxiv.org/abs/1703.07402](https://arxiv.org/abs/1703.07402) |
| Kalman Filter Tutorial | [www.kalmanfilter.net](https://www.kalmanfilter.net/) |
| Hungarian Algorithm | [Wikipedia](https://en.wikipedia.org/wiki/Hungarian_algorithm) |

### Try These Experiments

1. **Count vehicles instead of people:**
   Change `PERSON_CLASS_ID = 0` to `2` (car), `5` (bus), or `7` (truck) in `Config`

2. **Use a RTSP camera stream:**
   ```powershell
   python person_counter.py --source "rtsp://username:password@ip:port/stream"
   ```

3. **Use a YouTube video:**
   ```powershell
   # Install yt-dlp first
   pip install yt-dlp
   # Download video, then run
   python person_counter.py --source downloaded_video.mp4
   ```

4. **Train YOLO on your own dataset:**
   Follow the [Ultralytics custom training guide](https://docs.ultralytics.com/modes/train/)

5. **git setup**
      # Navigate to your project (you're already here)
      cd E:\AG_Workspace\DemoAi

      # Initialize git
      git init

      # Add all files (gitignore will exclude venv, models, etc.)
      git add .

      # Verify what's being committed (optional but recommended)
      git status

      # Commit
      git commit -m "Initial commit: Person Counter with YOLOv11 + SORT + Gender Classification"

      # Add your GitHub repo as remote (replace YOUR_USERNAME with your GitHub username)
      git remote add origin https://github.com/YOUR_USERNAME/DemoAi.git

      # Push to GitHub
      git push -u origin master

---

## Quick Reference Card

```
┌─────────────────────────────────────────────────────────┐
│              QUICK REFERENCE                            │
├─────────────────────────────────────────────────────────┤
│                                                         │
│  SETUP:                                                 │
│    cd E:\AG_Workspace\DemoAi                            │
│    python -m venv venv                                  │
│    .\venv\Scripts\Activate.ps1                          │
│    pip install -r requirements.txt                      │
│    python download_models.py                            │
│                                                         │
│  RUN:                                                   │
│    python person_counter.py                             │
│    python person_counter.py --source video.mp4          │
│    python person_counter.py --model yolo11s.pt          │
│    python person_counter.py --no-gender                 │
│    python person_counter.py --confidence 0.3            │
│                                                         │
│  CONTROLS:                                              │
│    Q / ESC  →  Quit                                     │
│    R        →  Reset counters                           │
│    S        →  Save screenshot                          │
│    G        →  Toggle gender classification             │
│                                                         │
└─────────────────────────────────────────────────────────┘
```

---

*Tutorial created for the DemoAi Person Counter project.*
*Last updated: June 2026*
