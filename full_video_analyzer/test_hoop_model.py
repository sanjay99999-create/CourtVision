import os
import cv2
import csv
from inference_sdk import InferenceHTTPClient, InferenceConfiguration

# --------------------------------------------------
# CONFIG
# --------------------------------------------------

VIDEO_PATH = "../basketball_partB.mp4"

OUTPUT_DIR = "hoop_test_50"
os.makedirs(OUTPUT_DIR, exist_ok=True)

OUTPUT_VIDEO = os.path.join(OUTPUT_DIR, "hoop_test_50.mp4")
OUTPUT_CSV = os.path.join(OUTPUT_DIR, "hoop_detections.csv")

BATCH_SIZE = 500
CONFIDENCE_THRESHOLD = 0.25

# --------------------------------------------------
# ROBOFLOW CLIENT
# --------------------------------------------------

API_KEY = os.getenv("ROBOFLOW_API_KEY")

if not API_KEY:
    raise RuntimeError(
        "ROBOFLOW_API_KEY is not set. "
        "Run: export ROBOFLOW_API_KEY='your_api_key'"
    )

CLIENT = InferenceHTTPClient(
    api_url="https://serverless.roboflow.com",
    api_key=API_KEY
).configure(
    InferenceConfiguration(
        api_key_transport="header"
    )
)

MODEL_ID = "basketball_image_v2/4"

# --------------------------------------------------
# VIDEO SETUP
# --------------------------------------------------

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    raise RuntimeError(f"Could not open video: {VIDEO_PATH}")

fps = cap.get(cv2.CAP_PROP_FPS)
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

fourcc = cv2.VideoWriter_fourcc(*"mp4v")

writer = cv2.VideoWriter(
    OUTPUT_VIDEO,
    fourcc,
    fps,
    (width, height)
)

print(f"Video frames: {total_frames}")
print(f"FPS: {fps:.2f}")
print(f"Processing in batches of {BATCH_SIZE}")

# --------------------------------------------------
# PROCESS 50 FRAMES
# --------------------------------------------------

frame_index = 0
batch_count = 0
total_detections = 0

with open(OUTPUT_CSV, "w", newline="") as csv_file:
    csv_writer = csv.writer(csv_file)

    csv_writer.writerow([
        "frame",
        "class",
        "confidence",
        "x",
        "y",
        "width",
        "height"
    ])

    while frame_index < min(BATCH_SIZE, total_frames):
        ret, frame = cap.read()

        if not ret:
            break

        # Save current frame temporarily for inference
        image_path = os.path.join(
            OUTPUT_DIR,
            f"frame_{frame_index:05d}.jpg"
        )

        cv2.imwrite(image_path, frame)

        # Roboflow inference
        result = CLIENT.infer(
            image_path,
            model_id=MODEL_ID
        )

        predictions = result.get("predictions", [])

        for prediction in predictions:
            confidence = float(prediction.get("confidence", 0))

            if confidence < CONFIDENCE_THRESHOLD:
                continue

            x = float(prediction["x"])
            y = float(prediction["y"])
            box_width = float(prediction["width"])
            box_height = float(prediction["height"])

            # Convert center coordinates to corner coordinates
            x1 = int(x - box_width / 2)
            y1 = int(y - box_height / 2)
            x2 = int(x + box_width / 2)
            y2 = int(y + box_height / 2)

            class_name = prediction.get("class", "HOOP")

            # Draw bounding box
            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                3
            )

            label = f"{class_name} {confidence:.2f}"

            cv2.putText(
                frame,
                label,
                (x1, max(25, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            csv_writer.writerow([
                frame_index,
                class_name,
                confidence,
                x,
                y,
                box_width,
                box_height
            ])

            total_detections += 1

        # Add frame number
        cv2.putText(
            frame,
            f"Frame: {frame_index}",
            (30, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 255),
            2
        )

        writer.write(frame)

        frame_index += 1

        if frame_index % 10 == 0:
            print(f"Processed {frame_index}/{BATCH_SIZE} frames")

cap.release()
writer.release()

print("\n------------------------------")
print("HOOP MODEL TEST COMPLETE")
print("------------------------------")
print(f"Frames processed: {frame_index}")
print(f"Total hoop detections: {total_detections}")
print(f"Output video: {OUTPUT_VIDEO}")
print(f"Detection CSV: {OUTPUT_CSV}")