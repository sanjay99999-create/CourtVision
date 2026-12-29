
import csv
from pathlib import Path
from ultralytics import YOLO

VIDEO = "../basketball_partB.mp4"

MODELS = {
    "V1": (
        "runs/detect/ball_training/courtvision_combined_v1/"
        "runs/detect/courtvision_broadcast_v1/weights/best.pt"
    ),
    "V2": (
        "runs/detect/ball_training/courtvision_combined_v2/"
        "runs/detect/courtvision_broadcast_v2_finetune/weights/best.pt"
    ),
}

OUTPUT = Path("model_comparison_results")
OUTPUT.mkdir(exist_ok=True)

all_results = {}

for name, checkpoint in MODELS.items():
    print(f"\nEvaluating {name}...")

    model = YOLO(checkpoint)
    rows = []

    results = model.predict(
        source=VIDEO,
        imgsz=640,
        conf=0.25,
        iou=0.7,
        device="mps",
        vid_stride=10,
        stream=True,
        verbose=False
    )

    for sampled_index, result in enumerate(results):
        frame_number = sampled_index * 10

        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            rows.append({
                "frame": frame_number,
                "confidence": 0,
                "x1": "",
                "y1": "",
                "x2": "",
                "y2": ""
            })
            continue

        for box in boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().tolist()
            confidence = float(box.conf[0].cpu())

            rows.append({
                "frame": frame_number,
                "confidence": confidence,
                "x1": round(x1, 2),
                "y1": round(y1, 2),
                "x2": round(x2, 2),
                "y2": round(y2, 2)
            })

    csv_path = OUTPUT / f"{name.lower()}_detections.csv"

    with open(csv_path, "w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "frame", "confidence",
                "x1", "y1", "x2", "y2"
            ]
        )
        writer.writeheader()
        writer.writerows(rows)

    detected_frames = {
        row["frame"] for row in rows
        if row["confidence"] > 0
    }

    confidences = [
        row["confidence"] for row in rows
        if row["confidence"] > 0
    ]

    all_results[name] = {
        "frames": detected_frames,
        "detections": len(confidences),
        "average_confidence": (
            sum(confidences) / len(confidences)
            if confidences else 0
        ),
        "csv": str(csv_path)
    }

    print(f"{name} detections: {len(confidences)}")
    print(f"{name} frames detected: {len(detected_frames)}")
    print(f"{name} average confidence: {all_results[name]['average_confidence']:.4f}")
    print(f"Saved: {csv_path}")

v1 = all_results["V1"]["frames"]
v2 = all_results["V2"]["frames"]

print("\n========== COMPARISON ==========")
print("V1 detected frames:", len(v1))
print("V2 detected frames:", len(v2))
print("Both detected:", len(v1 & v2))
print("Only V1 detected:", len(v1 - v2))
print("Only V2 detected:", len(v2 - v1))
print("Neither detected:", 5160 // 10 + 1 - len(v1 | v2))

print("\nCSV files saved in:", OUTPUT.resolve())
