"""
test_detect.py  –  Standalone Accident Detection Tester
=======================================================
Feed images from disk (or drag-and-drop paths) and see whether
the best.pt classification model detects an accident.

Usage:
    python test_detect.py                          # interactive prompt
    python test_detect.py image1.jpg image2.png    # batch mode via CLI args
    python test_detect.py --folder path/to/images  # run on an entire folder

No webcam. No OpenCV video capture. Just pure image → model → result.
"""

import os
import sys
import glob
import argparse
from datetime import datetime

from ultralytics import YOLO
from PIL import Image

# ──────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────
MODEL_PATH = "models/best.pt"
CONFIDENCE_THRESHOLD = 0.5          # Minimum confidence to flag as accident
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff", ".tif"}

# ──────────────────────────────────────────────────────────────
# Load Model
# ──────────────────────────────────────────────────────────────
print("=" * 60)
print("  Accident Detection – Image Tester")
print(f"  Model : {MODEL_PATH}")
print("=" * 60)

if not os.path.exists(MODEL_PATH):
    print(f"\n[ERROR] Model file not found at '{MODEL_PATH}'")
    print("        Make sure best.pt is inside the 'models/' folder.")
    sys.exit(1)

model = YOLO(MODEL_PATH)
class_names = model.names
print(f"[INFO] Model loaded.  Classes: {class_names}\n")

# ── Figure out which class indices mean "accident" ──
ACCIDENT_INDICES = set()
DISPLAY_NAMES = {}

for idx, name in class_names.items():
    lower = name.lower().strip()
    if lower in ("accident", "severe", "moderate", "severe-moderate", "0"):
        DISPLAY_NAMES[idx] = "Accident"
        ACCIDENT_INDICES.add(idx)
    elif lower in ("no_accident", "no accident", "normal", "safe", "1"):
        DISPLAY_NAMES[idx] = "No Accident"
    elif "accident" in lower and "no" not in lower:
        DISPLAY_NAMES[idx] = name.title()
        ACCIDENT_INDICES.add(idx)
    else:
        DISPLAY_NAMES[idx] = name.title() if not name.isnumeric() else f"Class {name}"

if not ACCIDENT_INDICES:
    ACCIDENT_INDICES.add(0)
    DISPLAY_NAMES[0] = "Accident"

print(f"[INFO] Accident class indices : {ACCIDENT_INDICES}")
print(f"[INFO] Display names          : {DISPLAY_NAMES}\n")


# ──────────────────────────────────────────────────────────────
# Core Detection Function
# ──────────────────────────────────────────────────────────────
def detect_accident(image_path: str) -> dict:
    """
    Run the classification model on a single image and return a result dict.

    Returns
    -------
    dict with keys:
        file       – original path
        label      – predicted display label
        confidence – top-1 confidence (0-1)
        is_accident – bool
        all_probs  – {display_label: probability}
    """
    # Validate file
    if not os.path.isfile(image_path):
        return {"file": image_path, "error": "File not found"}

    ext = os.path.splitext(image_path)[1].lower()
    if ext not in SUPPORTED_EXTENSIONS:
        return {"file": image_path, "error": f"Unsupported format '{ext}'"}

    # Quick sanity check – can PIL open it?
    try:
        img = Image.open(image_path)
        img.verify()  # will raise if corrupt
    except Exception as e:
        return {"file": image_path, "error": f"Cannot open image – {e}"}

    # Run inference
    results = model(image_path, verbose=False)
    probs = results[0].probs

    if probs is None:
        return {"file": image_path, "error": "Model returned no probabilities (wrong task type?)"}

    top1_idx = probs.top1
    top1_conf = probs.top1conf.item()
    top1_label = DISPLAY_NAMES.get(top1_idx, class_names[top1_idx])

    # Aggregate accident confidence
    accident_conf = 0.0
    for idx in ACCIDENT_INDICES:
        if idx < len(probs.data):
            accident_conf += probs.data[idx].item()
    accident_conf = min(accident_conf, 1.0)

    is_accident = accident_conf >= CONFIDENCE_THRESHOLD

    # All probabilities
    all_probs = {}
    for idx, name in class_names.items():
        display = DISPLAY_NAMES.get(idx, name)
        prob_val = probs.data[idx].item()
        all_probs[display] = all_probs.get(display, 0.0) + prob_val

    return {
        "file": image_path,
        "label": top1_label,
        "confidence": round(top1_conf, 4),
        "accident_confidence": round(accident_conf, 4),
        "is_accident": is_accident,
        "all_probs": {k: round(v, 4) for k, v in all_probs.items()},
    }


# ──────────────────────────────────────────────────────────────
# Pretty-print a single result
# ──────────────────────────────────────────────────────────────
def print_result(result: dict):
    """Print a nicely formatted result to the console."""
    print("-" * 60)
    print(f"  File : {result['file']}")

    if "error" in result:
        print(f"  ❌  ERROR: {result['error']}")
        print("-" * 60)
        return

    is_acc = result["is_accident"]
    tag = "🚨 ACCIDENT DETECTED" if is_acc else "✅ NO ACCIDENT"

    print(f"  Result      : {tag}")
    print(f"  Top Label   : {result['label']}")
    print(f"  Top Conf    : {result['confidence'] * 100:.1f}%")
    print(f"  Accident %  : {result['accident_confidence'] * 100:.1f}%")
    print(f"  All Probs   :")
    for cls_name, prob in result["all_probs"].items():
        bar = "█" * int(prob * 30)
        print(f"      {cls_name:20s}  {prob * 100:6.1f}%  {bar}")
    print("-" * 60)


# ──────────────────────────────────────────────────────────────
# Collect images from a folder
# ──────────────────────────────────────────────────────────────
def collect_images_from_folder(folder: str) -> list:
    """Return a sorted list of supported image paths inside *folder*."""
    images = []
    for ext in SUPPORTED_EXTENSIONS:
        images.extend(glob.glob(os.path.join(folder, f"*{ext}")))
        images.extend(glob.glob(os.path.join(folder, f"*{ext.upper()}")))
    return sorted(set(images))


# ──────────────────────────────────────────────────────────────
# Interactive mode – keep asking for paths
# ──────────────────────────────────────────────────────────────
def interactive_mode():
    """Prompt the user for image paths one at a time."""
    print("\n📂  Interactive Mode")
    print("    Type an image path (or 'quit' / 'exit' to stop).\n")

    while True:
        try:
            path = input("Image path ▸ ").strip().strip('"').strip("'")
        except (EOFError, KeyboardInterrupt):
            print("\n\nBye!")
            break

        if not path or path.lower() in ("quit", "exit", "q"):
            print("\nBye!")
            break

        result = detect_accident(path)
        print_result(result)


# ──────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────
def main():
    global CONFIDENCE_THRESHOLD
    parser = argparse.ArgumentParser(
        description="Test accident detection on static images using best.pt",
    )
    parser.add_argument(
        "images",
        nargs="*",
        help="One or more image file paths to test",
    )
    parser.add_argument(
        "--folder",
        type=str,
        default=None,
        help="Path to a folder of images to test in batch",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=CONFIDENCE_THRESHOLD,
        help=f"Accident confidence threshold (default {CONFIDENCE_THRESHOLD})",
    )
    args = parser.parse_args()

    # Override global threshold if specified
    CONFIDENCE_THRESHOLD = args.threshold

    image_paths = list(args.images)

    # Collect from folder if given
    if args.folder:
        if not os.path.isdir(args.folder):
            print(f"[ERROR] Folder '{args.folder}' not found.")
            sys.exit(1)
        folder_images = collect_images_from_folder(args.folder)
        print(f"[INFO] Found {len(folder_images)} images in '{args.folder}'")
        image_paths.extend(folder_images)

    if image_paths:
        # ── Batch mode ──
        print(f"\n🔍  Processing {len(image_paths)} image(s)...\n")
        accidents = 0
        normals = 0
        errors = 0

        for path in image_paths:
            result = detect_accident(path)
            print_result(result)
            if "error" in result:
                errors += 1
            elif result["is_accident"]:
                accidents += 1
            else:
                normals += 1

        # Summary
        print("\n" + "=" * 60)
        print("  SUMMARY")
        print(f"    Total images   : {len(image_paths)}")
        print(f"    🚨 Accidents   : {accidents}")
        print(f"    ✅ No Accident : {normals}")
        print(f"    ❌ Errors      : {errors}")
        print("=" * 60)
    else:
        # ── Interactive mode ──
        interactive_mode()


if __name__ == "__main__":
    main()
