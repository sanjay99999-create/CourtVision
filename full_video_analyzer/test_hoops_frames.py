
import cv2
import math
from pathlib import Path
from ultralytics import YOLO

# ============================================================
# CONFIGURATION
# ============================================================

MODEL_PATH = "runs/detect/train-2/weights/best.pt"
VIDEO_PATH = "../basketball_partB.mp4"

CONFIDENCE = 0.25
IMAGE_SIZE = 640

# Same minimum-size filters added to hoop_detection.py
MIN_BOARD_WIDTH = 35
MIN_BOARD_HEIGHT = 25
MIN_HOOP_WIDTH = 12
MIN_HOOP_HEIGHT = 5

OUTPUT_DIR = Path("hoop_test_10_frames")
OUTPUT_DIR.mkdir(exist_ok=True)

# ============================================================
# LOAD MODEL AND VIDEO
# ============================================================

print("Loading YOLO model...")
model = YOLO(MODEL_PATH)

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    raise RuntimeError(f"Cannot open video: {VIDEO_PATH}")

total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

if total_frames <= 0:
    raise RuntimeError("Video contains no readable frames.")

# Select 10 evenly spaced frames
frame_indices = [
    round(i * (total_frames - 1) / 9)
    for i in range(10)
]

print(f"\nVideo frames: {total_frames}")
print(f"Testing frames: {frame_indices}")

# ============================================================
# PROCESS SELECTED FRAMES
# ============================================================

images = []

for frame_number in frame_indices:

    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
    ret, frame = cap.read()

    if not ret:
        print(f"Could not read frame {frame_number}")
        continue

    results = model.predict(
        frame,
        imgsz=IMAGE_SIZE,
        conf=CONFIDENCE,
        classes=[0, 2],
        verbose=False
    )

    board_count = 0
    hoop_count = 0

    for result in results:

        for box in result.boxes:

            cls = int(box.cls[0])
            confidence = float(box.conf[0])

            x1, y1, x2, y2 = map(
                int, box.xyxy[0].tolist()
            )

            width = x2 - x1
            height = y2 - y1

            # Apply minimum-size filters
            if cls == 0:
                if width < MIN_BOARD_WIDTH or height < MIN_BOARD_HEIGHT:
                    continue

                label = f"BACKBOARD {confidence:.2f}"
                color = (255, 0, 0)
                board_count += 1

            elif cls == 2:
                if width < MIN_HOOP_WIDTH or height < MIN_HOOP_HEIGHT:
                    continue

                label = f"HOOP {confidence:.2f}"
                color = (0, 255, 0)
                hoop_count += 1

            else:
                continue

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                color,
                2
            )

            cv2.putText(
                frame,
                label,
                (x1, max(25, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2
            )

    # Frame information
    cv2.putText(
        frame,
        f"FRAME {frame_number}",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0, 255, 255),
        2
    )

    output_path = OUTPUT_DIR / f"frame_{frame_number}.jpg"
    cv2.imwrite(str(output_path), frame)

    images.append(frame)

    print(
        f"Frame {frame_number}: "
        f"Backboards={board_count}, Hoops={hoop_count}"
    )

cap.release()

# ============================================================
# CREATE CONTACT SHEET
# ============================================================

# ============================================================
# CREATE CONTACT SHEET
# ============================================================

if images:

    thumbnails = []

    for img in images:
        thumb = cv2.resize(img, (480, 270))
        thumbnails.append(thumb)

    # Ensure an even number of thumbnails
    if len(thumbnails) % 2 != 0:
        blank = thumbnails[0].copy()
        blank[:] = 0

        cv2.putText(
            blank,
            "NO FRAME",
            (130, 140),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (255, 255, 255),
            2
        )

        thumbnails.append(blank)

    rows = []

    for i in range(0, len(thumbnails), 2):
        row = cv2.hconcat(thumbnails[i:i + 2])
        rows.append(row)

    contact_sheet = cv2.vconcat(rows)

    contact_path = "hoop_test_10_frames.jpg"

    cv2.imwrite(contact_path, contact_sheet)

    print("\n" + "=" * 50)
    print("10-FRAME TEST COMPLETE")
    print("=" * 50)
    print(f"Individual images: {OUTPUT_DIR}/")
    print(f"Contact sheet: {contact_path}")
