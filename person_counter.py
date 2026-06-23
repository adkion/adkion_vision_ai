"""
Person Counter with Gender Classification
==========================================
Uses YOLOv11 for person detection, SORT for tracking,
and OpenCV DNN (Caffe models) for gender classification.

Controls:
    Q / ESC  - Quit
    R        - Reset counters
    S        - Save screenshot
    G        - Toggle gender classification (on/off)

Press 'Q' or 'ESC' to exit the application.
"""

import cv2
import numpy as np
import time
import os
import sys
from datetime import datetime

from ultralytics import YOLO
from sort_tracker import Sort


# ─── Configuration ──────────────────────────────────────────────────────────────

class Config:
    """Application configuration."""
    # YOLO Settings
    YOLO_MODEL = "yolo11n.pt"          # YOLOv11 nano (fast)
    YOLO_CONFIDENCE = 0.5               # Minimum detection confidence
    PERSON_CLASS_ID = 0                  # COCO class ID for 'person'

    # SORT Tracker Settings
    SORT_MAX_AGE = 30                    # Max frames to keep a lost track
    SORT_MIN_HITS = 3                    # Min detections before track confirmed
    SORT_IOU_THRESHOLD = 0.3             # IOU threshold for matching

    # Gender Classification Settings
    GENDER_ENABLED = True                # Enable gender classification
    GENDER_ANALYSIS_INTERVAL = 10        # Analyze gender every N frames
    GENDER_CONFIDENCE_THRESHOLD = 0.55   # Minimum confidence for gender

    # Model paths
    MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
    FACE_PROTO = os.path.join(MODELS_DIR, "face_deploy.prototxt")
    FACE_MODEL = os.path.join(MODELS_DIR, "face_net.caffemodel")
    GENDER_PROTO = os.path.join(MODELS_DIR, "gender_deploy.prototxt")
    GENDER_MODEL = os.path.join(MODELS_DIR, "gender_net.caffemodel")

    # Display Settings
    WINDOW_NAME = "Person Counter - YOLOv11 + SORT"
    FONT = cv2.FONT_HERSHEY_SIMPLEX
    FONT_SCALE = 0.6
    FONT_THICKNESS = 2

    # Colors (BGR format)
    COLOR_MALE = (255, 150, 50)          # Orange-blue
    COLOR_FEMALE = (147, 100, 255)       # Purple-pink
    COLOR_UNKNOWN = (0, 255, 255)        # Yellow
    COLOR_PANEL_BG = (30, 30, 30)        # Dark panel background
    COLOR_TEXT = (255, 255, 255)          # White text
    COLOR_ACCENT = (0, 200, 150)         # Teal accent


# ─── Gender Classifier (OpenCV DNN - Lightweight) ──────────────────────────────

GENDER_LIST = ["Male", "Female"]

class GenderClassifier:
    """
    Gender classification using OpenCV DNN with lightweight Caffe models.
    Uses SSD face detector + gender classification network.
    Total model size: ~55MB (vs 537MB for DeepFace).
    """

    def __init__(self):
        self.cache = {}           # track_id -> {"gender": str, "confidence": float}
        self.frame_counter = 0
        self.enabled = Config.GENDER_ENABLED
        self.face_net = None
        self.gender_net = None
        self._loaded = False

        if self.enabled:
            self._load_models()

    def _load_models(self):
        """Load the face detection and gender classification models."""
        try:
            if not os.path.exists(Config.FACE_MODEL) or not os.path.exists(Config.GENDER_MODEL):
                print("[WARNING] Gender models not found. Run: python download_models.py")
                print(f"[WARNING] Expected models in: {Config.MODELS_DIR}")
                self.enabled = False
                return

            print("[INFO] Loading face detection model...")
            self.face_net = cv2.dnn.readNet(Config.FACE_MODEL, Config.FACE_PROTO)

            print("[INFO] Loading gender classification model...")
            self.gender_net = cv2.dnn.readNet(Config.GENDER_MODEL, Config.GENDER_PROTO)

            self._loaded = True
            print("[INFO] Gender classification models loaded!")

        except Exception as e:
            print(f"[WARNING] Failed to load gender models: {e}")
            self.enabled = False

    def _detect_face_in_crop(self, crop):
        """
        Detect face in a person crop using SSD face detector.
        Returns the face bounding box or None.
        """
        h, w = crop.shape[:2]
        blob = cv2.dnn.blobFromImage(
            crop, 1.0, (300, 300),
            (104.0, 177.0, 123.0), swapRB=False, crop=False
        )
        self.face_net.setInput(blob)
        detections = self.face_net.forward()

        best_face = None
        best_conf = 0.0

        for i in range(detections.shape[2]):
            confidence = detections[0, 0, i, 2]
            if confidence > 0.5 and confidence > best_conf:
                x1 = int(detections[0, 0, i, 3] * w)
                y1 = int(detections[0, 0, i, 4] * h)
                x2 = int(detections[0, 0, i, 5] * w)
                y2 = int(detections[0, 0, i, 6] * h)

                # Clamp
                x1 = max(0, x1)
                y1 = max(0, y1)
                x2 = min(w, x2)
                y2 = min(h, y2)

                if (x2 - x1) > 20 and (y2 - y1) > 20:
                    best_face = (x1, y1, x2, y2)
                    best_conf = confidence

        return best_face

    def classify(self, frame, bbox, track_id):
        """
        Classify gender for a person crop.

        Args:
            frame: Full frame (BGR)
            bbox: [x1, y1, x2, y2] bounding box
            track_id: Unique track ID

        Returns:
            dict with 'gender' and 'confidence' keys
        """
        if not self.enabled or not self._loaded:
            return {"gender": "Unknown", "confidence": 0.0}

        self.frame_counter += 1

        # Return cached result if not time to re-analyze
        if track_id in self.cache and self.frame_counter % Config.GENDER_ANALYSIS_INTERVAL != 0:
            return self.cache[track_id]

        try:
            x1, y1, x2, y2 = [int(v) for v in bbox]
            h, w = frame.shape[:2]

            # Clamp coordinates
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(w, x2)
            y2 = min(h, y2)

            # Ensure minimum crop size
            if (x2 - x1) < 40 or (y2 - y1) < 40:
                return self.cache.get(track_id, {"gender": "Unknown", "confidence": 0.0})

            # Crop person region - focus on upper body for face
            body_h = y2 - y1
            crop_y2 = min(y1 + int(body_h * 0.55), y2)
            person_crop = frame[y1:crop_y2, x1:x2]

            if person_crop.size == 0:
                return self.cache.get(track_id, {"gender": "Unknown", "confidence": 0.0})

            # Step 1: Detect face in the person crop
            face_box = self._detect_face_in_crop(person_crop)

            if face_box is None:
                return self.cache.get(track_id, {"gender": "Unknown", "confidence": 0.0})

            # Step 2: Crop face region with padding
            fx1, fy1, fx2, fy2 = face_box
            face_w = fx2 - fx1
            face_h = fy2 - fy1
            pad = int(0.2 * max(face_w, face_h))

            fy1_padded = max(0, fy1 - pad)
            fy2_padded = min(person_crop.shape[0], fy2 + pad)
            fx1_padded = max(0, fx1 - pad)
            fx2_padded = min(person_crop.shape[1], fx2 + pad)

            face_crop = person_crop[fy1_padded:fy2_padded, fx1_padded:fx2_padded]

            if face_crop.size == 0:
                return self.cache.get(track_id, {"gender": "Unknown", "confidence": 0.0})

            # Step 3: Classify gender
            blob = cv2.dnn.blobFromImage(
                face_crop, 1.0, (227, 227),
                (78.4263377603, 87.7689143744, 114.895847746),
                swapRB=False, crop=False
            )
            self.gender_net.setInput(blob)
            gender_preds = self.gender_net.forward()

            gender_idx = gender_preds[0].argmax()
            confidence = float(gender_preds[0][gender_idx])
            gender = GENDER_LIST[gender_idx]

            if confidence >= Config.GENDER_CONFIDENCE_THRESHOLD:
                info = {"gender": gender, "confidence": confidence}
            else:
                info = self.cache.get(track_id, {"gender": "Unknown", "confidence": confidence})

            self.cache[track_id] = info
            return info

        except Exception:
            pass

        return self.cache.get(track_id, {"gender": "Unknown", "confidence": 0.0})

    def remove_track(self, track_id):
        """Remove cached data for a lost track."""
        self.cache.pop(track_id, None)

    def toggle(self):
        """Toggle gender classification on/off."""
        if self._loaded:
            self.enabled = not self.enabled
            return self.enabled
        return False


# ─── Visualization ───────────────────────────────────────────────────────────────

class Visualizer:
    """Handles all drawing operations on frames."""

    @staticmethod
    def draw_person_box(frame, bbox, track_id, gender_info):
        """Draw bounding box and label for a tracked person."""
        x1, y1, x2, y2 = [int(v) for v in bbox]
        gender = gender_info.get("gender", "Unknown")
        confidence = gender_info.get("confidence", 0.0)

        # Choose color based on gender
        if gender == "Male":
            color = Config.COLOR_MALE
        elif gender == "Female":
            color = Config.COLOR_FEMALE
        else:
            color = Config.COLOR_UNKNOWN

        # Draw box with rounded corners effect
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        # Corner accents
        corner_len = min(20, (x2 - x1) // 4, (y2 - y1) // 4)
        cv2.line(frame, (x1, y1), (x1 + corner_len, y1), color, 3)
        cv2.line(frame, (x1, y1), (x1, y1 + corner_len), color, 3)
        cv2.line(frame, (x2, y1), (x2 - corner_len, y1), color, 3)
        cv2.line(frame, (x2, y1), (x2, y1 + corner_len), color, 3)
        cv2.line(frame, (x1, y2), (x1 + corner_len, y2), color, 3)
        cv2.line(frame, (x1, y2), (x1, y2 - corner_len), color, 3)
        cv2.line(frame, (x2, y2), (x2 - corner_len, y2), color, 3)
        cv2.line(frame, (x2, y2), (x2, y2 - corner_len), color, 3)

        # Label
        if gender != "Unknown":
            label = f"ID:{int(track_id)} {gender} ({confidence:.0%})"
        else:
            label = f"ID:{int(track_id)} Person"

        label_size, _ = cv2.getTextSize(label, Config.FONT, Config.FONT_SCALE, Config.FONT_THICKNESS)
        label_w, label_h = label_size

        # Label background
        cv2.rectangle(
            frame,
            (x1, y1 - label_h - 10),
            (x1 + label_w + 10, y1),
            color,
            -1,
        )
        cv2.putText(
            frame,
            label,
            (x1 + 5, y1 - 5),
            Config.FONT,
            Config.FONT_SCALE,
            (0, 0, 0),
            Config.FONT_THICKNESS,
        )

    @staticmethod
    def draw_dashboard(frame, stats, fps, gender_enabled):
        """Draw the statistics dashboard overlay."""
        h, w = frame.shape[:2]

        # Dashboard panel (top-right)
        panel_w = 280
        panel_h = 200
        panel_x = w - panel_w - 15
        panel_y = 15

        # Semi-transparent background
        overlay = frame.copy()
        cv2.rectangle(
            overlay,
            (panel_x, panel_y),
            (panel_x + panel_w, panel_y + panel_h),
            Config.COLOR_PANEL_BG,
            -1,
        )
        cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)

        # Border
        cv2.rectangle(
            frame,
            (panel_x, panel_y),
            (panel_x + panel_w, panel_y + panel_h),
            Config.COLOR_ACCENT,
            2,
        )

        # Title
        cv2.putText(
            frame,
            "PERSON COUNTER",
            (panel_x + 15, panel_y + 30),
            Config.FONT,
            0.7,
            Config.COLOR_ACCENT,
            2,
        )

        # Divider line
        cv2.line(
            frame,
            (panel_x + 15, panel_y + 40),
            (panel_x + panel_w - 15, panel_y + 40),
            Config.COLOR_ACCENT,
            1,
        )

        # Stats
        y_offset = panel_y + 65
        line_gap = 28

        stats_lines = [
            (f"Current Count: {stats['current']}", Config.COLOR_TEXT),
            (f"Total Tracked: {stats['total']}", Config.COLOR_TEXT),
            (f"Male:   {stats['male']}", Config.COLOR_MALE),
            (f"Female: {stats['female']}", Config.COLOR_FEMALE),
            (f"FPS: {fps:.1f}", Config.COLOR_ACCENT),
        ]

        for text, color in stats_lines:
            cv2.putText(frame, text, (panel_x + 20, y_offset), Config.FONT, 0.55, color, 1)
            y_offset += line_gap

        # Gender classification status (bottom-left)
        status_text = f"Gender: {'ON' if gender_enabled else 'OFF'} [G]"
        cv2.putText(frame, status_text, (15, h - 15), Config.FONT, 0.5, Config.COLOR_ACCENT, 1)

        # Controls hint
        controls = "Q:Quit | R:Reset | S:Screenshot | G:Gender"
        cv2.putText(frame, controls, (15, h - 40), Config.FONT, 0.4, (150, 150, 150), 1)


# ─── Main Application ───────────────────────────────────────────────────────────

class PersonCounter:
    """Main application class for person counting with gender classification."""

    def __init__(self):
        print("\n" + "=" * 60)
        print("  PERSON COUNTER - YOLOv11 + SORT + Gender Classification")
        print("=" * 60)

        # Initialize YOLO model
        print(f"\n[INFO] Loading YOLOv11 model: {Config.YOLO_MODEL}")
        self.model = YOLO(Config.YOLO_MODEL)
        print("[INFO] Model loaded successfully!")

        # Initialize SORT tracker
        self.tracker = Sort(
            max_age=Config.SORT_MAX_AGE,
            min_hits=Config.SORT_MIN_HITS,
            iou_threshold=Config.SORT_IOU_THRESHOLD,
        )
        print("[INFO] SORT tracker initialized.")

        # Initialize gender classifier
        self.gender_classifier = GenderClassifier()

        # Tracking state
        self.tracked_ids = set()         # All IDs ever seen
        self.active_ids = set()          # Currently visible IDs
        self.gender_counts = {"Male": 0, "Female": 0, "Unknown": 0}
        self.id_genders = {}             # track_id -> last known gender

        # FPS tracking
        self.fps = 0.0
        self.frame_times = []

        # Screenshots directory
        self.screenshot_dir = os.path.join(os.path.dirname(__file__), "screenshots")
        os.makedirs(self.screenshot_dir, exist_ok=True)

    def _update_fps(self):
        """Update FPS calculation."""
        current_time = time.time()
        self.frame_times.append(current_time)
        self.frame_times = self.frame_times[-30:]
        if len(self.frame_times) >= 2:
            self.fps = len(self.frame_times) / (self.frame_times[-1] - self.frame_times[0])

    def _detect_persons(self, frame):
        """Run YOLOv11 detection and return person detections."""
        results = self.model(frame, verbose=False, conf=Config.YOLO_CONFIDENCE)
        detections = []

        for result in results:
            boxes = result.boxes
            for box in boxes:
                cls = int(box.cls[0])
                if cls == Config.PERSON_CLASS_ID:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    conf = float(box.conf[0])
                    detections.append([x1, y1, x2, y2, conf])

        if len(detections) > 0:
            return np.array(detections)
        return np.empty((0, 5))

    def _update_gender_counts(self):
        """Recalculate gender counts from tracked IDs."""
        self.gender_counts = {"Male": 0, "Female": 0, "Unknown": 0}
        for tid, gender in self.id_genders.items():
            if gender in self.gender_counts:
                self.gender_counts[gender] += 1

    def _get_stats(self):
        """Get current statistics."""
        return {
            "current": len(self.active_ids),
            "total": len(self.tracked_ids),
            "male": self.gender_counts["Male"],
            "female": self.gender_counts["Female"],
        }

    def reset(self):
        """Reset all counters and tracker."""
        self.tracker.reset()
        self.tracked_ids.clear()
        self.active_ids.clear()
        self.gender_counts = {"Male": 0, "Female": 0, "Unknown": 0}
        self.id_genders.clear()
        self.gender_classifier.cache.clear()
        print("[INFO] Counters reset!")

    def save_screenshot(self, frame):
        """Save current frame as screenshot."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = os.path.join(self.screenshot_dir, f"screenshot_{timestamp}.jpg")
        cv2.imwrite(filename, frame)
        print(f"[INFO] Screenshot saved: {filename}")

    def process_frame(self, frame):
        """Process a single frame: detect, track, classify, draw."""
        self._update_fps()

        # Step 1: Detect persons with YOLO
        detections = self._detect_persons(frame)

        # Step 2: Update SORT tracker
        tracked_objects = self.tracker.update(detections)

        # Step 3: Process each tracked person
        current_active = set()

        for obj in tracked_objects:
            bbox = obj[:4]
            track_id = int(obj[4])
            current_active.add(track_id)
            self.tracked_ids.add(track_id)

            # Gender classification
            gender_info = self.gender_classifier.classify(frame, bbox, track_id)
            gender = gender_info.get("gender", "Unknown")

            # Update gender for this track
            if gender != "Unknown" or track_id not in self.id_genders:
                self.id_genders[track_id] = gender

            # Draw on frame
            Visualizer.draw_person_box(frame, bbox, track_id, gender_info)

        self.active_ids = current_active
        self._update_gender_counts()

        # Draw dashboard
        stats = self._get_stats()
        Visualizer.draw_dashboard(
            frame, stats, self.fps, self.gender_classifier.enabled
        )

        return frame

    def run(self, source=0):
        """
        Run the person counter application.

        Args:
            source: Camera index (0 for default webcam) or video file path
        """
        print(f"\n[INFO] Opening video source: {source}")
        cap = cv2.VideoCapture(source)

        if not cap.isOpened():
            print("[ERROR] Could not open video source!")
            print("        Make sure your webcam is connected.")
            sys.exit(1)

        # Set camera resolution
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"[INFO] Camera resolution: {actual_w}x{actual_h}")
        print(f"\n[INFO] Application started! Press 'Q' or 'ESC' to quit.\n")

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    print("[WARNING] Failed to grab frame. Retrying...")
                    time.sleep(0.1)
                    continue

                # Process the frame
                display_frame = self.process_frame(frame)

                # Show the frame
                cv2.imshow(Config.WINDOW_NAME, display_frame)

                # Handle keyboard input
                key = cv2.waitKey(1) & 0xFF

                if key == ord("q") or key == 27:  # Q or ESC
                    print("\n[INFO] Quitting...")
                    break
                elif key == ord("r"):  # Reset
                    self.reset()
                elif key == ord("s"):  # Screenshot
                    self.save_screenshot(display_frame)
                elif key == ord("g"):  # Toggle gender
                    enabled = self.gender_classifier.toggle()
                    print(f"[INFO] Gender classification: {'ON' if enabled else 'OFF'}")

        except KeyboardInterrupt:
            print("\n[INFO] Interrupted by user.")

        finally:
            # Print final statistics
            stats = self._get_stats()
            print("\n" + "=" * 40)
            print("  FINAL STATISTICS")
            print("=" * 40)
            print(f"  Total persons tracked: {stats['total']}")
            print(f"  Male:                  {stats['male']}")
            print(f"  Female:                {stats['female']}")
            print("=" * 40)

            cap.release()
            cv2.destroyAllWindows()


# ─── Entry Point ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Person Counter with Gender Classification (YOLOv11 + SORT)"
    )
    parser.add_argument(
        "--source",
        type=str,
        default="0",
        help="Video source: camera index (0, 1, ...) or video file path (default: 0)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="yolo11n.pt",
        help="YOLOv11 model to use (default: yolo11n.pt)",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=0.5,
        help="Detection confidence threshold (default: 0.5)",
    )
    parser.add_argument(
        "--no-gender",
        action="store_true",
        help="Disable gender classification",
    )

    args = parser.parse_args()

    # Apply arguments
    Config.YOLO_MODEL = args.model
    Config.YOLO_CONFIDENCE = args.confidence
    if args.no_gender:
        Config.GENDER_ENABLED = False

    # Determine source
    source = int(args.source) if args.source.isdigit() else args.source

    # Run the application
    app = PersonCounter()
    app.run(source=source)
