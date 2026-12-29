
import cv2
import csv
import math
from pathlib import Path

VIDEO = "../basketball_partB.mp4"
RESULTS = Path("model_comparison_results")
OUTPUT = RESULTS / "disagreement_sheets"
OUTPUT.mkdir(parents=True, exist_ok=True)


def load_detections(filename):
    detections = {}

    with open(RESULTS / filename, newline="") as f:
        for row in csv.DictReader(f):

            confidence = float(row["confidence"])

            # Skip frames without detections
            if confidence <= 0 or not row["x1"].strip():
                continue

            frame = int(row["frame"])

            detections.setdefault(frame, []).append({
                "box": (
                    int(float(row["x1"])),
                    int(float(row["y1"])),
                    int(float(row["x2"])),
                    int(float(row["y2"]))
                ),
                "confidence": confidence
            })

    return detections



v1 = load_detections("v1_detections.csv")
v2 = load_detections("v2_detections.csv")

v1_frames = set(v1)
v2_frames = set(v2)

groups = {
    "V1_ONLY": sorted(v1_frames - v2_frames),
    "V2_ONLY": sorted(v2_frames - v1_frames)
}

cap = cv2.VideoCapture(VIDEO)

def make_sheet(frames, name):
    if not frames:
        print(f"No frames for {name}")
        return

    per_sheet = 16

    for page, start in enumerate(range(0, len(frames), per_sheet), 1):
        selected = frames[start:start + per_sheet]
        tiles = []

        for frame_no in selected:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_no)
            success, frame = cap.read()

            if not success:
                continue

            # Draw V1 boxes in red
            for detection in v1.get(frame_no, []):
                x1, y1, x2, y2 = detection["box"]
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                cv2.putText(
                    frame, f"V1 {detection['confidence']:.2f}",
                    (x1, max(20, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2
                )

            # Draw V2 boxes in green
            for detection in v2.get(frame_no, []):
                x1, y1, x2, y2 = detection["box"]
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(
                    frame, f"V2 {detection['confidence']:.2f}",
                    (x1, min(frame.shape[0] - 5, y2 + 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2
                )

            frame = cv2.resize(frame, (480, 270))
            cv2.putText(
                frame, f"Original frame: {frame_no}",
                (10, 25), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (255, 255, 255), 2
            )
            tiles.append(frame)

        if not tiles:
            continue

        columns = 4
        rows = math.ceil(len(tiles) / columns)

        sheet = cv2.copyMakeBorder(
            tiles[0], 0, 0, 0, 0,
            cv2.BORDER_CONSTANT, value=(0, 0, 0)
        )

        blank = 255 * (sheet * 0)

        while len(tiles) < rows * columns:
            tiles.append(blank.copy())

        sheet = cv2.vconcat([
            cv2.hconcat(tiles[i:i + columns])
            for i in range(0, len(tiles), columns)
        ])

        path = OUTPUT / f"{name}_{page}.jpg"
        cv2.imwrite(str(path), sheet)
        print("Saved:", path)


for name, frames in groups.items():
    print(f"\n{name}: {len(frames)} frames")
    make_sheet(frames, name)

cap.release()

print("\nCONTACT SHEETS COMPLETE")
