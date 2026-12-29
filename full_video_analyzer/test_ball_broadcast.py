
import cv2
import csv
import math
from pathlib import Path
from ultralytics import YOLO
from PIL import Image, ImageDraw

# ---------------- CONFIGURATION ----------------

VIDEO_PATH = "../../../basketball_partB.mp4"
MODEL_PATH = "./runs/detect/ball_train-2/weights/best.pt"

# Separate output folder to preserve the 640px results
OUTPUT_DIR = Path("ball_test_broadcast_1280_v1")
ANNOTATED_DIR = OUTPUT_DIR / "annotated"

SAMPLE_COUNT = 100
CONFIDENCE = 0.15
IMAGE_SIZE = 1280
DEVICE = "mps"

# ------------------------------------------------

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
ANNOTATED_DIR.mkdir(parents=True, exist_ok=True)

print("Loading basketball detector...")
model = YOLO(MODEL_PATH)

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    raise RuntimeError(f"Could not open video: {VIDEO_PATH}")

total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
fps = cap.get(cv2.CAP_PROP_FPS)

print(f"Video frames reported: {total_frames}")
print(f"FPS: {fps:.2f}")
print(f"Inference resolution: {IMAGE_SIZE}")
print(f"Device: {DEVICE}")

interval = max(1, total_frames // SAMPLE_COUNT)

sampled = 0
decoded = 0
detections_found = 0
csv_rows = []
contact_images = []

print("\nStarting 1280px broadcast evaluation...\n")

while True:
    success, frame = cap.read()

    if not success:
        break

    frame_number = decoded
    decoded += 1

    if frame_number % interval != 0:
        continue

    if sampled >= SAMPLE_COUNT:
        break

    results = model.predict(
        frame,
        conf=CONFIDENCE,
        imgsz=IMAGE_SIZE,
        device=DEVICE,
        verbose=False
    )

    result = results[0]
    boxes = result.boxes

    count = len(boxes)
    detections_found += count

    highest_conf = 0.0

    if count:
        highest_conf = float(boxes.conf.max().item())

    annotated = result.plot()

    timestamp = frame_number / fps if fps else 0

    output_path = ANNOTATED_DIR / f"frame_{frame_number:05d}.jpg"
    cv2.imwrite(str(output_path), annotated)

    csv_rows.append({
        "frame": frame_number,
        "timestamp_seconds": round(timestamp, 3),
        "detections": count,
        "highest_confidence": round(highest_conf, 4)
    })

    # Create contact sheet thumbnail
    rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
    thumb = Image.fromarray(rgb)
    thumb.thumbnail((320, 180))

    contact_images.append((frame_number, thumb.copy()))

    sampled += 1

    print(
        f"Sample {sampled:03d}/{SAMPLE_COUNT} | "
        f"Frame {frame_number} | "
        f"Detections: {count} | "
        f"Confidence: {highest_conf:.3f}"
    )

cap.release()

# ---------------- SAVE CSV ----------------

csv_path = OUTPUT_DIR / "detection_results.csv"

with open(csv_path, "w", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "frame",
            "timestamp_seconds",
            "detections",
            "highest_confidence"
        ]
    )

    writer.writeheader()
    writer.writerows(csv_rows)

# ---------------- CONTACT SHEET ----------------

columns = 5
rows = math.ceil(len(contact_images) / columns)

sheet = Image.new(
    "RGB",
    (columns * 320, rows * 205),
    "white"
)

draw = ImageDraw.Draw(sheet)

for i, (frame_number, image) in enumerate(contact_images):
    x = (i % columns) * 320
    y = (i // columns) * 205

    sheet.paste(image, (x, y))

    draw.text(
        (x + 5, y + 182),
        f"Frame {frame_number}",
        fill="black"
    )

sheet_path = OUTPUT_DIR / "contact_sheet.jpg"
sheet.save(sheet_path)

# ---------------- FINAL STATISTICS ----------------

frames_with_detections = sum(
    row["detections"] > 0 for row in csv_rows
)

frames_without_detections = sampled - frames_with_detections

print("\n========== BROADCAST TEST RESULTS ==========")

print(f"Frames decoded: {decoded}")
print(f"Frames sampled: {sampled}")
print(f"Frames with detections: {frames_with_detections}")
print(f"Frames without detections: {frames_without_detections}")
print(f"Total detections: {detections_found}")

if sampled:
    coverage = frames_with_detections / sampled * 100
    print(f"Detection coverage: {coverage:.2f}%")

print(f"\nContact sheet: {sheet_path}")
print(f"CSV results: {csv_path}")
print(f"Annotated frames: {ANNOTATED_DIR}")

print("============================================")
