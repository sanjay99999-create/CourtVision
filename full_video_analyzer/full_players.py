import csv
import os
import cv2
from ultralytics import YOLO


# ============================================================
# COURTVISION — STAGE 3A
# FULL-VIDEO PLAYER DETECTION
# ============================================================

VIDEO_PATH = "../basketball_partB.mp4"
MODEL_PATH = "../yolo11n.pt"

OUTPUT_CSV = "full_players.csv"

# COCO class ID for person
PERSON_CLASS_ID = 0

# YOLO settings
IMAGE_SIZE = 960
CONFIDENCE_THRESHOLD = 0.25


def main():

    print("=" * 60)
    print("COURTVISION — FULL-VIDEO PLAYER DETECTION")
    print("=" * 60)

    # --------------------------------------------------------
    # Check files
    # --------------------------------------------------------

    if not os.path.exists(VIDEO_PATH):
        raise FileNotFoundError(
            f"Video not found: {VIDEO_PATH}"
        )

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"YOLO model not found: {MODEL_PATH}"
        )

    # --------------------------------------------------------
    # Load YOLO
    # --------------------------------------------------------

    print("\nLoading YOLO model...")

    model = YOLO(MODEL_PATH)

    print("Model loaded.")

    # --------------------------------------------------------
    # Open video
    # --------------------------------------------------------

    cap = cv2.VideoCapture(VIDEO_PATH)

    if not cap.isOpened():
        raise RuntimeError(
            "Could not open video."
        )

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )
    width = int(
        cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    )
    height = int(
        cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    )

    print("\nVideo information")
    print("-" * 60)
    print(f"FPS:            {fps:.3f}")
    print(f"Resolution:     {width} x {height}")
    print(f"Total frames:   {total_frames}")
    print(
        f"Duration:       "
        f"{total_frames / fps:.2f} seconds"
    )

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
        "player_index",
        "x1",
        "y1",
        "x2",
        "y2",
        "center_x",
        "center_y",
        "width",
        "height",
        "confidence"
    ])

    # --------------------------------------------------------
    # Statistics
    # --------------------------------------------------------

    frames_processed = 0
    frames_with_players = 0
    total_players_detected = 0
    max_players_in_frame = 0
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
            # YOLO
            # ------------------------------------------------

            results = model.predict(
                frame,
                imgsz=IMAGE_SIZE,
                conf=CONFIDENCE_THRESHOLD,
                verbose=False
            )

            frame_player_count = 0

            for result in results:

                if result.boxes is None:
                    continue

                boxes = result.boxes

                for i in range(len(boxes)):

                    class_id = int(
                        boxes.cls[i].item()
                    )

                    confidence = float(
                        boxes.conf[i].item()
                    )

                    # Only person detections
                    if class_id != PERSON_CLASS_ID:
                        continue

                    if confidence < CONFIDENCE_THRESHOLD:
                        continue

                    x1, y1, x2, y2 = (
                        boxes.xyxy[i].tolist()
                    )

                    center_x = (
                        x1 + x2
                    ) / 2.0

                    center_y = (
                        y1 + y2
                    ) / 2.0

                    box_width = x2 - x1
                    box_height = y2 - y1

                    writer.writerow([
                        frame_number,
                        f"{time_seconds:.6f}",
                        frame_player_count,
                        f"{x1:.3f}",
                        f"{y1:.3f}",
                        f"{x2:.3f}",
                        f"{y2:.3f}",
                        f"{center_x:.3f}",
                        f"{center_y:.3f}",
                        f"{box_width:.3f}",
                        f"{box_height:.3f}",
                        f"{confidence:.6f}"
                    ])

                    frame_player_count += 1
                    total_players_detected += 1

                    if confidence > best_confidence:
                        best_confidence = confidence

            if frame_player_count > 0:
                frames_with_players += 1

            max_players_in_frame = max(
                max_players_in_frame,
                frame_player_count
            )

            frames_processed += 1

            # ------------------------------------------------
            # Progress
            # ------------------------------------------------

            if frames_processed % 250 == 0:

                progress = (
                    frames_processed /
                    total_frames *
                    100
                )

                print(
                    f"Processed "
                    f"{frames_processed}/"
                    f"{total_frames} "
                    f"({progress:.1f}%) | "
                    f"Player detections: "
                    f"{total_players_detected}"
                )

    except KeyboardInterrupt:

        print("\nProcessing interrupted.")

    finally:

        cap.release()
        csv_file.close()

    # --------------------------------------------------------
    # Final statistics
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("PLAYER DETECTION COMPLETE")
    print("=" * 60)

    print(
        f"Frames processed:       "
        f"{frames_processed}"
    )

    print(
        f"Frames with players:    "
        f"{frames_with_players}"
    )

    print(
        f"Total player detections: "
        f"{total_players_detected}"
    )

    print(
        f"Maximum players/frame:  "
        f"{max_players_in_frame}"
    )

    if frames_processed > 0:

        print(
            f"Player-frame rate:      "
            f"{frames_with_players / frames_processed:.6f}"
        )

        print(
            f"Average players/frame:  "
            f"{total_players_detected / frames_processed:.3f}"
        )

    print(
        f"Best confidence:        "
        f"{best_confidence:.6f}"
    )

    print(
        f"\nOutput: {OUTPUT_CSV}"
    )

    print("\nEvidence contract:")
    print("  Real YOLO detections only: TRUE")
    print("  Interpolation:             FALSE")
    print("  Prediction:                FALSE")
    print("  Kalman filtering:          FALSE")
    print("  Synthetic points:          FALSE")
    print("  Player tracking:           FALSE")
    print("  Pose estimation:           FALSE")
    print("  Shot classification:       FALSE")
    print("  Make/Miss classification:  FALSE")

    print("\nStage 3A finished.")


if __name__ == "__main__":
    main()