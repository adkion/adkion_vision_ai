# Person Counter - YOLOv11 + SORT + Gender Classification 
#
# YOLOv11 Object Detection on Custom Dataset | Step-by-Step Guide
# https://www.youtube.com/watch?v=A1V8yYlGEkI

Real-time person counting and gender classification using webcam.

## Tech Stack

| Component | Technology |
|---|---|
| Object Detection | YOLOv11 (Ultralytics) |
| Object Tracking | SORT (Simple Online Realtime Tracking) |
| Gender Classification | DeepFace |
| Video Processing | OpenCV |

## Setup

```bash
# Activate virtual environment
.\venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Usage

```bash
# Run with default webcam
python person_counter.py

# Use a specific camera
python person_counter.py --source 1

# Use a video file
python person_counter.py --source video.mp4

# Use a larger YOLO model (more accurate, slower)
python person_counter.py --model yolo11s.pt

# Disable gender classification (faster)
python person_counter.py --no-gender
```

## Controls

| Key | Action |
|-----|--------|
| `Q` / `ESC` | Quit |
| `R` | Reset counters |
| `S` | Save screenshot |
| `G` | Toggle gender classification |

## Project Structure

```
DemoAi/
├── venv/                  # Python virtual environment
├── person_counter.py      # Main application
├── sort_tracker.py        # SORT tracking algorithm
├── requirements.txt       # Python dependencies
├── screenshots/           # Saved screenshots
└── README.md              # This file
```
