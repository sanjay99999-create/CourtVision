
from ultralytics import YOLO
import cv2
import os

# ============================================================
# CONFIGURATION
# ============================================================

VIDEO_PATH = "../basketball_partB.mp4"
MODEL_PATH = "runs/detect/train-2/weights/best.pt"

START_FRAME = 5060
END_FRAME = 5160

CONFIDENCE = 0.01
IMAGE_SIZE = 960
IOU_THRESHOLD = 0.7
MAX_DETECTIONS = 100

BACKBOARD_CLASS = 0
HOOP_CLASS = 2

OUTPUT_DIR = "hoop_diagnostic_frames"

# Original pairing geometry
MAX_HORIZONTAL_OFFSET = 1.20
MIN_VERTICAL_OFFSET = -0.15
MAX_VERTICAL_OFFSET = 1.55


# ============================================================
# INITIALIZATION
# ============================================================

print("\nLoading CourtVision model...")

model = YOLO(MODEL_PATH)

print("Model classes:", model.names)

os.makedirs(OUTPUT_DIR, exist_ok=True)

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    raise RuntimeError(f"Cannot open video: {VIDEO_PATH}")

total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

print(f"Video frames: {total_frames}")
print(f"Inspecting frames {START_FRAME} to {END_FRAME}")
print(f"Confidence threshold: {CONFIDENCE}")
print(f"Image size: {IMAGE_SIZE}\n")

# Seek to requested starting frame
cap.set(cv2.CAP_PROP_POS_FRAMES, START_FRAME)


# ============================================================
# STATISTICS
# ============================================================

frames_inspected = 0

frames_with_hoops = 0
frames_with_boards = 0
frames_with_both = 0

frames_with_pairs = 0
frames_without_pairs = 0

total_hoop_detections = 0
total_board_detections = 0

hoop_confidences = []


# ============================================================
# MAIN DIAGNOSTIC LOOP
# ============================================================

for frame_number in range(START_FRAME, END_FRAME + 1):

    ret, frame = cap.read()

    if not ret:
        print(f"\nCould not read frame {frame_number}. Stopping.")
        break

    frames_inspected += 1

    results = model.predict(
        frame,
        imgsz=IMAGE_SIZE,
        conf=CONFIDENCE,
        iou=IOU_THRESHOLD,
        classes=[BACKBOARD_CLASS, HOOP_CLASS],
        max_det=MAX_DETECTIONS,
        verbose=False
    )

    boards = []
    hoops = []

    annotated = frame.copy()

    # --------------------------------------------------------
    # EXTRACT DETECTIONS
    # --------------------------------------------------------

    for box in results[0].boxes:

        class_id = int(box.cls[0])
        confidence = float(box.conf[0])

        coords = tuple(
            map(int, box.xyxy[0].tolist())
        )

        detection = {
            "box": coords,
            "confidence": confidence
        }

        if class_id == BACKBOARD_CLASS:

            boards.append(detection)
            total_board_detections += 1

            x1, y1, x2, y2 = coords

            cv2.rectangle(
                annotated,
                (x1, y1),
                (x2, y2),
                (255, 0, 0),
                2
            )

            cv2.putText(
                annotated,
                f"BOARD {confidence:.3f}",
                (x1, max(y1 - 8, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 0, 0),
                2
            )

        elif class_id == HOOP_CLASS:

            hoops.append(detection)
            total_hoop_detections += 1
            hoop_confidences.append(confidence)

            print(
                f"Frame {frame_number}: "
                f"HOOP confidence={confidence:.4f}"
            )

            x1, y1, x2, y2 = coords

            cv2.rectangle(
                annotated,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            cv2.putText(
                annotated,
                f"HOOP {confidence:.3f}",
                (x1, max(y1 - 8, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 0),
                2
            )

    # --------------------------------------------------------
    # FRAME-LEVEL COUNTS
    # --------------------------------------------------------

    if hoops:
        frames_with_hoops += 1

    if boards:
        frames_with_boards += 1

    if hoops and boards:
        frames_with_both += 1

    # --------------------------------------------------------
    # GEOMETRIC PAIRING
    # --------------------------------------------------------

    valid_pairs = []

    for board in boards:

        bx1, by1, bx2, by2 = board["box"]

        bw = bx2 - bx1
        bh = by2 - by1

        if bw <= 0 or bh <= 0:
            continue

        board_cx = (bx1 + bx2) / 2

        for hoop in hoops:

            hx1, hy1, hx2, hy2 = hoop["box"]

            hoop_cx = (hx1 + hx2) / 2
            hoop_cy = (hy1 + hy2) / 2

            dx = abs(board_cx - hoop_cx) / bw
            dy = (hoop_cy - by1) / bh

            horizontal_ok = (
                dx <= MAX_HORIZONTAL_OFFSET
            )

            vertical_ok = (
                MIN_VERTICAL_OFFSET
                <= dy
                <= MAX_VERTICAL_OFFSET
            )

            if horizontal_ok and vertical_ok:

                valid_pairs.append({
                    "board": board,
                    "hoop": hoop,
                    "dx": dx,
                    "dy": dy
                })

    # --------------------------------------------------------
    # PAIRING STATISTICS
    # --------------------------------------------------------

    if valid_pairs:

        frames_with_pairs += 1

        best_pair = valid_pairs[0]

        print(
            f"Frame {frame_number}: "
            f"VALID PAIR | "
            f"dx={best_pair['dx']:.3f} | "
            f"dy={best_pair['dy']:.3f}"
        )

    else:

        frames_without_pairs += 1

        if hoops or boards:

            print(
                f"Frame {frame_number}: "
                f"NO VALID PAIR | "
                f"Boards={len(boards)} | "
                f"Hoops={len(hoops)}"
            )

            # Print geometric measurements for rejected pairs
            for board in boards:

                bx1, by1, bx2, by2 = board["box"]

                bw = bx2 - bx1
                bh = by2 - by1

                if bw <= 0 or bh <= 0:
                    continue

                board_cx = (bx1 + bx2) / 2

                for hoop in hoops:

                    hx1, hy1, hx2, hy2 = hoop["box"]

                    hoop_cx = (hx1 + hx2) / 2
                    hoop_cy = (hy1 + hy2) / 2

                    dx = abs(board_cx - hoop_cx) / bw
                    dy = (hoop_cy - by1) / bh

                    print(
                        f"  Rejected pair: "
                        f"dx={dx:.3f}, dy={dy:.3f}"
                    )

    # --------------------------------------------------------
    # ANNOTATION
    # --------------------------------------------------------

    cv2.putText(
        annotated,
        f"Frame: {frame_number}",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )

    cv2.putText(
        annotated,
        f"Hoops: {len(hoops)} Boards: {len(boards)}",
        (20, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    cv2.putText(
        annotated,
        f"Valid pairs: {len(valid_pairs)}",
        (20, 105),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    # Save every 10th frame and all frames with detections
    if frame_number % 10 == 0 or hoops or boards:

        output_path = os.path.join(
            OUTPUT_DIR,
            f"frame_{frame_number}.jpg"
        )

        cv2.imwrite(output_path, annotated)


# ============================================================
# CLEANUP
# ============================================================

cap.release()


# ============================================================
# FINAL REPORT
# ============================================================

print("\n")
print("=" * 55)
print("COURTVISION HOOP DIAGNOSTIC REPORT")
print("=" * 55)

print(f"Frames inspected: {frames_inspected}")

print(f"\nTotal hoop detections: {total_hoop_detections}")
print(f"Total backboard detections: {total_board_detections}")

print(f"\nFrames with hoop detections: {frames_with_hoops}")
print(f"Frames with backboard detections: {frames_with_boards}")
print(f"Frames with both classes: {frames_with_both}")

print(f"\nFrames with valid pairs: {frames_with_pairs}")
print(f"Frames without valid pairs: {frames_without_pairs}")

if hoop_confidences:

    print("\nHOOP CONFIDENCE STATISTICS")

    print(
        f"Minimum: {min(hoop_confidences):.4f}"
    )

    print(
        f"Maximum: {max(hoop_confidences):.4f}"
    )

    print(
        f"Average: "
        f"{sum(hoop_confidences) / len(hoop_confidences):.4f}"
    )

else:

    print("\nNo hoop detections at this threshold.")

print(f"\nAnnotated frames saved in: {OUTPUT_DIR}")

print("=" * 55)
print("DIAGNOSTIC COMPLETE")
print("=" * 55)
