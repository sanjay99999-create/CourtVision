
import cv2
import csv
import math
from pathlib import Path

VIDEO = "../basketball_partB.mp4"
RESULTS = Path("model_comparison_results")
OUTPUT = RESULTS / "zoomed_disagreements"
OUTPUT.mkdir(parents=True, exist_ok=True)

def load_detections(filename):
    data = {}

    with open(RESULTS / filename, newline="") as f:
        for row in csv.DictReader(f):
            conf = float(row["confidence"])

            if conf <= 0 or not row["x1"].strip():
                continue

            frame = int(row["frame"])

            data.setdefault(frame, []).append({
                "box": tuple(
                    int(float(row[k]))
                    for k in ["x1", "y1", "x2", "y2"]
                ),
                "confidence": conf
            })

    return data

v1 = load_detections("v1_detections.csv")
v2 = load_detections("v2_detections.csv")

groups = {
    "V1_ONLY": sorted(set(v1) - set(v2)),
    "V2_ONLY": sorted(set(v2) - set(v1))
}

cap = cv2.VideoCapture(VIDEO)

TILE = 320
PER_SHEET = 12

for group_name, frames in groups.items():
    tiles = []

    for frame_no in frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_no)
        ok, frame = cap.read()

        if not ok:
            continue

        detections = v1[frame_no] if group_name == "V1_ONLY" else v2[frame_no]

        # Use the highest-confidence prediction for this frame
        detection = max(detections, key=lambda d: d["confidence"])
        x1, y1, x2, y2 = detection["box"]

        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2

        # Crop a 240x240 region around the prediction
        half = 120
        left = max(0, cx - half)
        top = max(0, cy - half)
        right = min(frame.shape[1], cx + half)
        bottom = min(frame.shape[0], cy + half)

        crop = frame[top:bottom, left:right].copy()

        # Draw the predicted box inside the crop
        color = (0, 0, 255) if group_name == "V1_ONLY" else (0, 255, 0)

        cv2.rectangle(
            crop,
            (max(0, x1-left), max(0, y1-top)),
            (min(crop.shape[1]-1, x2-left),
             min(crop.shape[0]-1, y2-top)),
            color, 2
        )

        crop = cv2.resize(crop, (TILE, TILE))

        cv2.putText(
            crop,
            f"Frame {frame_no} | Conf {detection['confidence']:.2f}",
            (8, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5, (255, 255, 255), 2
        )

        tiles.append(crop)

    for page, start in enumerate(range(0, len(tiles), PER_SHEET), 1):
        batch = tiles[start:start + PER_SHEET]
        columns = 3
        rows = math.ceil(len(batch) / columns)

        blank = 255 * (batch[0] * 0)

        while len(batch) < rows * columns:
            batch.append(blank.copy())

        sheet = cv2.vconcat([
            cv2.hconcat(batch[i:i + columns])
            for i in range(0, len(batch), columns)
        ])

        path = OUTPUT / f"{group_name}_{page}.jpg"
        cv2.imwrite(str(path), sheet)
        print("Saved:", path)

cap.release()
print("\nZOOMED CONTACT SHEETS COMPLETE")
