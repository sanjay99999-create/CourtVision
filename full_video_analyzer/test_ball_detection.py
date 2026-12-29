
from ultralytics import YOLO
import cv2
import os
import math

# ============================================================
# CONFIGURATION
# ============================================================

MODEL_PATH = "runs/detect/train-2/weights/best.pt"
VIDEO_PATH = "../basketball_partB.mp4"

OUTPUT_DIR = "ball_test_frames"
CONTACT_SHEET = "ball_test_contact_sheet.jpg"

CONFIDENCE = 0.15
IMAGE_SIZE = 640
NUM_TEST_FRAMES = 15

# ============================================================
# LOAD MODEL AND VIDEO
# ============================================================

print("Loading YOLO model...")
model = YOLO(MODEL_PATH)

print("Loading video...")
cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    raise RuntimeError(f"Could not open video: {VIDEO_PATH}")

total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

print(f"Total video frames: {total_frames}")
print(f"Testing {NUM_TEST_FRAMES} frames")

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Select evenly spaced frames, avoiding the final frame.
frame_indices = [
    round(i * (total_frames - 2) / (NUM_TEST_FRAMES - 1))
    for i in range(NUM_TEST_FRAMES)
]

# ============================================================
# TEST BALL DETECTION
# ============================================================

thumbnails = []
total_detections = 0
frames_with_ball = 0

for frame_number in frame_indices:

    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
    success, frame = cap.read()

    if not success:
        print(f"Could not read frame {frame_number}")
        continue

    results = model.predict(
        frame,
        imgsz=IMAGE_SIZE,
        conf=CONFIDENCE,
        classes=[1],       # Ball only
        verbose=False
    )

    result = results[0]
    annotated = frame.copy()

    boxes = result.boxes
    detection_count = len(boxes)

    total_detections += detection_count

    if detection_count > 0:
        frames_with_ball += 1

    print(
        f"Frame {frame_number}: "
        f"Ball detections = {detection_count}"
    )

    # Draw detections
    for box in boxes:

        x1, y1, x2, y2 = map(
            int, box.xyxy[0].tolist()
        )

        confidence = float(box.conf[0])

        cv2.rectangle(
            annotated,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        label = f"BALL {confidence:.2f}"

        cv2.putText(
            annotated,
            label,
            (x1, max(25, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

    # Add frame number
    cv2.putText(
        annotated,
        f"FRAME {frame_number}",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 255),
        2
    )

    # Save individual frame
    output_path = os.path.join(
        OUTPUT_DIR,
        f"ball_frame_{frame_number}.jpg"
    )

    cv2.imwrite(output_path, annotated)

    # Create thumbnail
    thumbnail = cv2.resize(
        annotated,
        (480, 270)
    )

    thumbnails.append(thumbnail)

cap.release()

# ============================================================
# CREATE CONTACT SHEET
# ============================================================

if thumbnails:

    columns = 3
    rows = math.ceil(len(thumbnails) / columns)

    while len(thumbnails) < rows * columns:
        thumbnails.append(
            255 * (0 * thumbnails[0])
        )

    image_rows = []

    for i in range(rows):

        row_images = thumbnails[
            i * columns:(i + 1) * columns
        ]

        image_rows.append(cv2.hconcat(row_images))

    contact_sheet = cv2.vconcat(image_rows)

    cv2.imwrite(CONTACT_SHEET, contact_sheet)

# ============================================================
# REPORT
# ============================================================

print("\n" + "=" * 50)
print("BALL DETECTION TEST REPORT")
print("=" * 50)

print(f"Frames tested: {NUM_TEST_FRAMES}")
print(f"Frames with detections: {frames_with_ball}")
print(f"Total ball detections: {total_detections}")

print(
    f"Detection coverage: "
    f"{frames_with_ball / NUM_TEST_FRAMES * 100:.1f}%"
)

print(f"\nIndividual frames saved in: {OUTPUT_DIR}/")
print(f"Contact sheet saved as: {CONTACT_SHEET}")

print("=" * 50)
print("TEST COMPLETE")
