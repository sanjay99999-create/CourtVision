import csv
import os
import cv2
from ultralytics import YOLO


# ============================================================
# COURTVISION — STAGE 1
# FULL-VIDEO BALL DETECTION
# ============================================================

VIDEO_PATH = "../basketball_partB.mp4"
MODEL_PATH = "../yolo11n.pt"

OUTPUT_CSV = "full_detections.csv"

# COCO class ID for sports ball
BALL_CLASS_ID = 32

# YOLO settings
IMAGE_SIZE = 960
CONFIDENCE_THRESHOLD = 0.06


def main():

    print("=" * 60)
    print("COURTVISION — FULL-VIDEO BALL DETECTION")
    print("=" * 60)

    # --------------------------------------------------------
    # Check files
    # --------------------------------------------------------

    if not os.path.exists(VIDEO_PATH):
        raise FileNotFoundError(f"Video not found: {VIDEO_PATH}")

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"YOLO model not found: {MODEL_PATH}")

    # --------------------------------------------------------
    # Load model
    # --------------------------------------------------------

    print("\nLoading YOLO model...")
    model = YOLO(MODEL_PATH)
    print("Model loaded.")

    # --------------------------------------------------------
    # Open video
    # --------------------------------------------------------

    cap = cv2.VideoCapture(VIDEO_PATH)

    if not cap.isOpened():
        raise RuntimeError("Could not open video.")

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    print("\nVideo information")
    print("-" * 60)
    print(f"FPS:            {fps:.3f}")
    print(f"Resolution:     {width} x {height}")
    print(f"Total frames:   {total_frames}")
    print(f"Duration:       {total_frames / fps:.2f} seconds")

    # --------------------------------------------------------
    # Prepare CSV
    # --------------------------------------------------------

    csv_file = open(
        OUTPUT_CSV,
        "w",
        newline="",
        encoding="utf-8"
    )

    writer = csv.writer(csv_file)

    writer.writerow([
        "frame",
        "time_seconds",
        "x",
        "y",
        "width",
        "height",
        "confidence"
    ])

    # --------------------------------------------------------
    # Statistics
    # --------------------------------------------------------

    frames_processed = 0
    frames_with_ball = 0
    total_detections = 0
    best_confidence = 0.0

    # --------------------------------------------------------
    # Process entire video
    # --------------------------------------------------------

    print("\nProcessing video...")
    print("Press Ctrl+C if you need to stop.\n")

    try:

        while True:

            ret, frame = cap.read()

            if not ret:
                break

            frame_number = frames_processed
            time_seconds = frame_number / fps

            # ------------------------------------------------
            # Run YOLO
            # ------------------------------------------------

            results = model.predict(
                frame,
                imgsz=IMAGE_SIZE,
                conf=CONFIDENCE_THRESHOLD,
                verbose=False
            )

            frame_detections = 0

            for result in results:

                if result.boxes is None:
                    continue

                boxes = result.boxes

                for i in range(len(boxes)):

                    class_id = int(boxes.cls[i].item())
                    confidence = float(boxes.conf[i].item())

                    # Only keep sports ball detections
                    if class_id != BALL_CLASS_ID:
                        continue

                    if confidence < CONFIDENCE_THRESHOLD:
                        continue

                    x1, y1, x2, y2 = boxes.xyxy[i].tolist()

                    x = (x1 + x2) / 2.0
                    y = (y1 + y2) / 2.0

                    box_width = x2 - x1
                    box_height = y2 - y1

                    writer.writerow([
                        frame_number,
                        f"{time_seconds:.6f}",
                        f"{x:.3f}",
                        f"{y:.3f}",
                        f"{box_width:.3f}",
                        f"{box_height:.3f}",
                        f"{confidence:.6f}"
                    ])

                    frame_detections += 1
                    total_detections += 1

                    if confidence > best_confidence:
                        best_confidence = confidence

            if frame_detections > 0:
                frames_with_ball += 1

            frames_processed += 1

            # ------------------------------------------------
            # Progress
            # ------------------------------------------------

            if frames_processed % 250 == 0:

                progress = (
                    frames_processed / total_frames * 100
                    if total_frames > 0
                    else 0
                )

                print(
                    f"Processed {frames_processed}/{total_frames} "
                    f"({progress:.1f}%) | "
                    f"Ball frames: {frames_with_ball} | "
                    f"Detections: {total_detections}"
                )

    except KeyboardInterrupt:

        print("\nProcessing interrupted by user.")

    finally:

        cap.release()
        csv_file.close()

    # --------------------------------------------------------
    # Final report
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("DETECTION COMPLETE")
    print("=" * 60)

    print(f"Frames processed:       {frames_processed}")
    print(f"Frames with ball:       {frames_with_ball}")
    print(f"Total ball detections:  {total_detections}")

    if frames_processed > 0:

        detection_frame_rate = (
            frames_with_ball / frames_processed
        )

        average_detections = (
            total_detections / frames_processed
        )

        print(
            f"Ball-frame rate:        "
            f"{detection_frame_rate:.6f}"
        )

        print(
            f"Average detections/frame: "
            f"{average_detections:.6f}"
        )

    print(f"Best confidence:        {best_confidence:.6f}")
    print(f"\nOutput: {OUTPUT_CSV}")

    print("\nEvidence contract:")
    print("  Real YOLO detections only: TRUE")
    print("  Interpolation:             FALSE")
    print("  Prediction:                FALSE")
    print("  Kalman filtering:          FALSE")
    print("  Synthetic points:          FALSE")
    print("  Shot classification:       FALSE")
    print("  Make/Miss classification:  FALSE")
    print("  Tracking:                  FALSE")

    print("\nStage 1 finished.")

if __name__ == "__main__":
    main()