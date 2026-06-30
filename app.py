import cv2
import numpy as np
import time
import threading
import random
from datetime import datetime
import os
from flask import Flask, Response, render_template, jsonify, send_file
from ultralytics import YOLO

# ──────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────
CLS_MODEL_PATH = "models/best.pt"         # Classification model (accident / no accident)
DET_MODEL_PATH = "yolo11n.pt"             # Detection model (bounding boxes for objects)
CAMERA_INDEX = 0
CONFIDENCE_THRESHOLD = 0.5   # Min confidence to trigger accident alert
DET_CONFIDENCE = 0.35        # Min confidence for object detection boxes
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720

# ──────────────────────────────────────────────────────────────
# Initialize Flask App
# ──────────────────────────────────────────────────────────────
app = Flask(__name__)

# ──────────────────────────────────────────────────────────────
# Load YOLO Models
# ──────────────────────────────────────────────────────────────
print("[INFO] Loading YOLO11m-cls classification model...")
cls_model = YOLO(CLS_MODEL_PATH)
class_names = cls_model.names
print(f"[INFO] Classification model loaded. Raw classes: {class_names}")

print("[INFO] Loading YOLO11n detection model for bounding boxes...")
det_model = YOLO(DET_MODEL_PATH)
det_class_names = det_model.names
print(f"[INFO] Detection model loaded. Object classes: {len(det_class_names)} classes")

# ── Human-readable class name mapping for classification ──
DISPLAY_NAMES = {}
ACCIDENT_CLASSES = set()

for idx, name in class_names.items():
    lower = name.lower().strip()
    if lower in ("accident", "severe", "moderate", "severe-moderate", "0"):
        DISPLAY_NAMES[idx] = "Accident"
        ACCIDENT_CLASSES.add(idx)
    elif lower in ("no_accident", "no accident", "normal", "safe", "1"):
        DISPLAY_NAMES[idx] = "No Accident"
    elif "accident" in lower and "no" not in lower:
        DISPLAY_NAMES[idx] = name.title()
        ACCIDENT_CLASSES.add(idx)
    else:
        DISPLAY_NAMES[idx] = name.title() if not name.isnumeric() else f"Class {name}"

if not ACCIDENT_CLASSES:
    ACCIDENT_CLASSES.add(0)
    DISPLAY_NAMES[0] = "Accident"

print(f"[INFO] Display names: {DISPLAY_NAMES}")
print(f"[INFO] Accident class indices: {ACCIDENT_CLASSES}")

# ── Generate bright random colors for each detection class ──
np.random.seed(42)
DET_COLORS = {}
BRIGHT_COLORS = [
    (0, 255, 0), (255, 255, 0), (0, 255, 255), (255, 0, 255),
    (255, 128, 0), (128, 255, 0), (0, 128, 255), (255, 0, 128),
    (128, 0, 255), (0, 255, 128), (255, 255, 128), (128, 255, 255),
    (255, 128, 255), (255, 200, 0), (0, 200, 255), (200, 255, 0),
]
for idx in det_class_names:
    DET_COLORS[idx] = BRIGHT_COLORS[idx % len(BRIGHT_COLORS)]

# ──────────────────────────────────────────────────────────────
# Shared State (thread-safe)
# ──────────────────────────────────────────────────────────────
lock = threading.Lock()
current_state = {
    "label": "Initializing...",
    "confidence": 0.0,
    "is_accident": False,
    "all_probs": {},
    "total_frames": 0,
    "accident_frames": 0,
    "normal_frames": 0,
    "start_time": time.time(),
    "alerts": [],
    "fps": 0.0,
    "detected_objects": [],  # List of detected object names
}


def get_accident_confidence(probs):
    """Sum probabilities of all accident-related classes."""
    total = 0.0
    for idx in ACCIDENT_CLASSES:
        if idx < len(probs.data):
            total += probs.data[idx].item()
    return min(total, 1.0)


# ──────────────────────────────────────────────────────────────
# Draw bounding boxes on frame (like the reference image)
# ──────────────────────────────────────────────────────────────
def draw_detection_boxes(frame, det_results, is_accident):
    """
    Draw YOLO detection bounding boxes with labels on the frame.
    When accident: boxes are drawn in red/orange tones.
    When normal: boxes are drawn in bright class-specific colors.
    """
    detected_objects = []

    for result in det_results:
        boxes = result.boxes
        if boxes is None:
            continue

        for box in boxes:
            # Get box coordinates
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
            conf = box.conf[0].item()
            cls_id = int(box.cls[0].item())
            label = det_class_names.get(cls_id, f"obj_{cls_id}")

            detected_objects.append(label)

            # Choose color based on accident state
            if is_accident:
                # Red/orange tones during accident
                color = (0, 0, 255)  # Red
                label_bg = (0, 0, 200)
            else:
                # Bright class-specific colors when normal
                color = DET_COLORS.get(cls_id, (0, 255, 0))
                label_bg = color

            # ── Draw bounding box ──
            thickness = 3 if is_accident else 2
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)

            # ── Draw label background + text ──
            label_text = f"{label} {conf:.0%}"
            (text_w, text_h), baseline = cv2.getTextSize(
                label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
            )

            # Label background rectangle
            label_y1 = max(y1 - text_h - 10, 0)
            label_y2 = max(y1, text_h + 10)
            cv2.rectangle(frame, (x1, label_y1), (x1 + text_w + 8, label_y2), label_bg, -1)

            # Label text
            cv2.putText(frame, label_text, (x1 + 4, label_y2 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    return frame, detected_objects


# ──────────────────────────────────────────────────────────────
# Draw status overlay (ACCIDENT / NO ACCIDENT message)
# ──────────────────────────────────────────────────────────────
def draw_status_overlay(frame, label, confidence, is_accident, all_probs, fps, detected_objects):
    """Draw the HUD status overlay on the video frame."""
    h, w = frame.shape[:2]
    overlay = frame.copy()

    # ── Top bar ──
    cv2.rectangle(overlay, (0, 0), (w, 70), (15, 15, 15), -1)
    cv2.addWeighted(overlay, 0.8, frame, 0.2, 0, frame)

    # Title
    cv2.putText(frame, "ACCIDENT DETECTION SYSTEM", (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)
    # FPS
    cv2.putText(frame, f"FPS: {fps:.1f}", (w - 150, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100, 200, 255), 1)
    # Timestamp
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cv2.putText(frame, timestamp, (15, 55),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)

    # Objects detected count
    obj_count = len(detected_objects)
    cv2.putText(frame, f"Objects: {obj_count}", (w - 300, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100, 255, 200), 1)

    if is_accident:
        # ── ACCIDENT ALERT ──
        # Pulsing red border
        pulse = int(abs(np.sin(time.time() * 4)) * 255)
        border_color = (0, 0, pulse)
        cv2.rectangle(frame, (0, 0), (w - 1, h - 1), border_color, 6)

        # Big ACCIDENT banner at bottom
        banner_overlay = frame.copy()
        cv2.rectangle(banner_overlay, (0, h - 120), (w, h), (0, 0, 180), -1)
        cv2.addWeighted(banner_overlay, 0.75, frame, 0.25, 0, frame)

        # Main message
        msg = "ACCIDENT"
        (msg_w, msg_h), _ = cv2.getTextSize(msg, cv2.FONT_HERSHEY_SIMPLEX, 2.0, 4)
        msg_x = (w - msg_w) // 2
        cv2.putText(frame, msg, (msg_x, h - 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 2.0, (255, 255, 255), 4)
        cv2.putText(frame, f"Confidence: {confidence * 100:.1f}%", (msg_x, h - 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 255), 2)

        # Red recording dot
        cv2.circle(frame, (w - 30, 55), 8, (0, 0, 255), -1)
        cv2.putText(frame, "ALERT", (w - 80, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
    else:
        # ── NO ACCIDENT ──
        cv2.rectangle(frame, (0, 0), (w - 1, h - 1), (0, 180, 0), 2)

        # Green banner at bottom
        status_overlay = frame.copy()
        cv2.rectangle(status_overlay, (0, h - 70), (w, h), (0, 100, 0), -1)
        cv2.addWeighted(status_overlay, 0.6, frame, 0.4, 0, frame)

        msg = "NO ACCIDENT"
        (msg_w, msg_h), _ = cv2.getTextSize(msg, cv2.FONT_HERSHEY_SIMPLEX, 1.5, 3)
        msg_x = (w - msg_w) // 2
        cv2.putText(frame, msg, (msg_x, h - 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (200, 255, 200), 3)

    # ── Confidence bar (right side) ──
    bar_x = w - 50
    bar_top = 80
    bar_bottom = h - 130
    bar_height = bar_bottom - bar_top
    fill_height = int(bar_height * confidence)

    bar_overlay = frame.copy()
    cv2.rectangle(bar_overlay, (bar_x - 5, bar_top - 5), (bar_x + 30, bar_bottom + 5), (30, 30, 30), -1)
    cv2.addWeighted(bar_overlay, 0.6, frame, 0.4, 0, frame)

    if confidence > 0:
        bar_color = (0, 0, 255) if is_accident else (0, 200, 0)
        cv2.rectangle(frame, (bar_x, bar_bottom - fill_height), (bar_x + 25, bar_bottom), bar_color, -1)

    cv2.putText(frame, f"{confidence * 100:.0f}%", (bar_x - 10, bar_top - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    # ── Class probabilities panel (left side) ──
    panel_overlay = frame.copy()
    panel_h = len(all_probs) * 30 + 15
    cv2.rectangle(panel_overlay, (10, 80), (280, 80 + panel_h), (20, 20, 20), -1)
    cv2.addWeighted(panel_overlay, 0.6, frame, 0.4, 0, frame)

    y_offset = 105
    for cls_name, prob in all_probs.items():
        bar_w = int(200 * prob)
        color = (0, 0, 255) if "accident" in cls_name.lower() and "no" not in cls_name.lower() else (0, 200, 100)
        cv2.rectangle(frame, (130, y_offset - 12), (130 + bar_w, y_offset + 4), color, -1)
        cv2.putText(frame, f"{cls_name}: {prob * 100:.1f}%", (20, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1)
        y_offset += 30

    return frame


# ──────────────────────────────────────────────────────────────
# Video streaming generator
# ──────────────────────────────────────────────────────────────
def generate_frames():
    """Capture webcam frames, run YOLO inference, and yield MJPEG stream."""
    cap = cv2.VideoCapture(CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    if not cap.isOpened():
        print("[ERROR] Could not open webcam!")
        return

    print(f"[INFO] Webcam opened (index={CAMERA_INDEX})")
    prev_time = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[WARN] Failed to read frame, retrying...")
            time.sleep(0.1)
            continue

        # ── 1) Run YOLO classification (accident / no accident) ──
        cls_results = cls_model(frame, verbose=False)
        cls_result = cls_results[0]
        probs = cls_result.probs

        # ── 2) Run YOLO detection (bounding boxes for objects) ──
        det_results = det_model(frame, verbose=False, conf=DET_CONFIDENCE)

        if probs is not None:
            top1_idx = probs.top1
            top1_conf = probs.top1conf.item()
            top1_label = DISPLAY_NAMES.get(top1_idx, class_names[top1_idx])

            # Get all class probabilities with display names
            all_probs = {}
            for idx, name in class_names.items():
                display = DISPLAY_NAMES.get(idx, name)
                prob_val = probs.data[idx].item()
                if display in all_probs:
                    all_probs[display] += prob_val
                else:
                    all_probs[display] = prob_val

            # Determine if accident
            accident_conf = get_accident_confidence(probs)
            is_accident = accident_conf >= CONFIDENCE_THRESHOLD

            # ── Calculate FPS ──
            curr_time = time.time()
            fps = 1.0 / max(curr_time - prev_time, 0.001)
            prev_time = curr_time

            # ── 3) Draw detection bounding boxes FIRST ──
            frame, detected_objects = draw_detection_boxes(frame, det_results, is_accident)

            # ── 4) Draw status overlay ON TOP ──
            frame = draw_status_overlay(frame, top1_label, top1_conf, is_accident, all_probs, fps, detected_objects)

            # ── Update shared state ──
            with lock:
                current_state["label"] = top1_label
                current_state["confidence"] = top1_conf
                current_state["is_accident"] = is_accident
                current_state["all_probs"] = all_probs
                current_state["total_frames"] += 1
                current_state["fps"] = fps
                current_state["detected_objects"] = detected_objects

                if is_accident:
                    current_state["accident_frames"] += 1
                    current_state["alerts"].insert(0, {
                        "timestamp": datetime.now().strftime("%H:%M:%S"),
                        "confidence": round(accident_conf * 100, 1),
                        "label": top1_label,
                    })
                    current_state["alerts"] = current_state["alerts"][:50]
                else:
                    current_state["normal_frames"] += 1

        # ── Encode and yield frame ──
        ret_enc, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if ret_enc:
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')

    cap.release()


# ──────────────────────────────────────────────────────────────
# Flask Routes
# ──────────────────────────────────────────────────────────────
@app.route('/')
def index():
    """Serve the main dashboard page."""
    return render_template('index.html')


@app.route('/video_feed')
def video_feed():
    """Stream MJPEG video feed."""
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/status')
def status():
    """Return current detection status as JSON."""
    with lock:
        uptime_secs = int(time.time() - current_state["start_time"])
        hours = uptime_secs // 3600
        minutes = (uptime_secs % 3600) // 60
        seconds = uptime_secs % 60

        total = current_state["total_frames"]
        accident_pct = (current_state["accident_frames"] / total * 100) if total > 0 else 0
        normal_pct = (current_state["normal_frames"] / total * 100) if total > 0 else 0

        return jsonify({
            "label": current_state["label"],
            "confidence": round(current_state["confidence"] * 100, 1),
            "is_accident": current_state["is_accident"],
            "all_probs": {k: round(v * 100, 1) for k, v in current_state["all_probs"].items()},
            "total_frames": total,
            "accident_frames": current_state["accident_frames"],
            "normal_frames": current_state["normal_frames"],
            "accident_pct": round(accident_pct, 1),
            "normal_pct": round(normal_pct, 1),
            "uptime": f"{hours:02d}:{minutes:02d}:{seconds:02d}",
            "fps": round(current_state["fps"], 1),
            "alerts": current_state["alerts"][:20],
            "model_classes": {str(k): v for k, v in class_names.items()},
            "detected_objects": current_state["detected_objects"],
        })


@app.route('/alarm_sound')
def alarm_sound():
    """Serve the alarm.wav audio file."""
    alarm_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'alarm.wav')
    if os.path.exists(alarm_path):
        return send_file(alarm_path, mimetype='audio/wav')
    return '', 404


# ──────────────────────────────────────────────────────────────
# Main Entry Point
# ──────────────────────────────────────────────────────────────
if __name__ == '__main__':
    print("=" * 60)
    print("  AI Road Accident Detection System")
    print("  Classification Model: YOLO11m-cls (best.pt)")
    print("  Detection Model: YOLO11n (bounding boxes)")
    print(f"  Classes: {class_names}")
    print("  Dashboard: http://localhost:5000")
    print("=" * 60)
    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)
