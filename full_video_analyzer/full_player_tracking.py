import csv
import os
import cv2
from ultralytics import YOLO


# ============================================================
# COURTVISION — STAGE 3B V2
# FULL-VIDEO PLAYER TRACKING
# YOLO + BYTETRACK
# ============================================================

VIDEO_PATH = "../basketball_partB.mp4"
MODEL_PATH = "../yolo11n.pt"

OUTPUT_CSV = "full_player_tracking.csv"
REPORT_FILE = "full_player_tracking_report.txt"

# COCO class ID for person
PERSON_CLASS_ID = 0

# YOLO settings
IMAGE_SIZE = 960
CONFIDENCE_THRESHOLD = 0.25

# ByteTrack settings
TRACKER_CONFIG = "bytetrack.yaml"


def main():

    print("=" * 60)
    print("COURTVISION — FULL-VIDEO PLAYER TRACKING V2")
    print("YOLO + BYTETRACK")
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

    cap.release()

    print("\nVideo information")
    print("-" * 60)

    print(
        f"FPS:            {fps:.3f}"
    )

    print(
        f"Resolution:     {width} x {height}"
    )

    print(
        f"Total frames:   {total_frames}"
    )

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
        "track_id",
        "frame",
        "time_seconds",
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
    total_observations = 0

    track_points = {}

    max_players_in_frame = 0
    best_confidence = 0.0

    # --------------------------------------------------------
    # Run ByteTrack
    # --------------------------------------------------------

    print("\nStarting YOLO + ByteTrack...")
    print("Processing entire video...\n")

    try:

        results_generator = model.track(
            source=VIDEO_PATH,
            stream=True,
            persist=True,
            tracker=TRACKER_CONFIG,
            imgsz=IMAGE_SIZE,
            conf=CONFIDENCE_THRESHOLD,
            classes=[PERSON_CLASS_ID],
            verbose=False
        )

        for result in results_generator:

            frame_number = frames_processed

            time_seconds = (
                frame_number / fps
            )

            frame_player_count = 0

            # ------------------------------------------------
            # No tracked boxes
            # ------------------------------------------------

            if (
                result.boxes is None
                or result.boxes.id is None
            ):

                frames_processed += 1

                continue

            boxes = result.boxes

            track_ids = (
                boxes.id.int().cpu().tolist()
            )

            coordinates = (
                boxes.xyxy.cpu().tolist()
            )

            confidences = (
                boxes.conf.cpu().tolist()
            )

            # ------------------------------------------------
            # Save tracked players
            # ------------------------------------------------

            for track_id, box, confidence in zip(
                track_ids,
                coordinates,
                confidences
            ):

                x1, y1, x2, y2 = box

                center_x = (
                    x1 + x2
                ) / 2.0

                center_y = (
                    y1 + y2
                ) / 2.0

                box_width = (
                    x2 - x1
                )

                box_height = (
                    y2 - y1
                )

                writer.writerow([
                    int(track_id),
                    frame_number,
                    f"{time_seconds:.6f}",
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

                # Statistics
                frame_player_count += 1
                total_observations += 1

                track_id = int(track_id)

                if track_id not in track_points:
                    track_points[track_id] = 0

                track_points[track_id] += 1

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
                    f"Player observations: "
                    f"{total_observations} | "
                    f"Active tracks: "
                    f"{len(track_points)}"
                )

    except KeyboardInterrupt:

        print(
            "\nProcessing interrupted by user."
        )

    finally:

        csv_file.close()

    # --------------------------------------------------------
    # Track statistics
    # --------------------------------------------------------

    useful_tracks = {
        track_id: count
        for track_id, count in track_points.items()
        if count >= 20
    }

    if useful_tracks:

        longest_track_id = max(
            useful_tracks,
            key=useful_tracks.get
        )

        longest_track_points = (
            useful_tracks[longest_track_id]
        )

        average_track_length = (
            sum(useful_tracks.values()) /
            len(useful_tracks)
        )

    else:

        longest_track_id = None
        longest_track_points = 0
        average_track_length = 0.0

    # --------------------------------------------------------
    # Report
    # --------------------------------------------------------

    with open(
        REPORT_FILE,
        "w",
        encoding="utf-8"
    ) as f:

        f.write(
            "COURTVISION — FULL-VIDEO PLAYER TRACKING V2\n"
        )

        f.write(
            "YOLO + BYTETRACK\n"
        )

        f.write("=" * 60 + "\n\n")

        f.write(
            f"Frames processed: "
            f"{frames_processed}\n"
        )

        f.write(
            f"Frames with players: "
            f"{frames_with_players}\n"
        )

        f.write(
            f"Total player observations: "
            f"{total_observations}\n"
        )

        f.write(
            f"Unique track IDs: "
            f"{len(track_points)}\n"
        )

        f.write(
            f"Useful tracks >= 20 points: "
            f"{len(useful_tracks)}\n"
        )

        f.write(
            f"Longest track ID: "
            f"{longest_track_id}\n"
        )

        f.write(
            f"Longest track points: "
            f"{longest_track_points}\n"
        )

        f.write(
            f"Average useful track length: "
            f"{average_track_length:.2f}\n"
        )

        f.write(
            f"Maximum players/frame: "
            f"{max_players_in_frame}\n"
        )

        f.write(
            f"Best confidence: "
            f"{best_confidence:.6f}\n"
        )

        f.write("\nTracking configuration\n")
        f.write("-" * 60 + "\n")

        f.write(
            "Tracker: ByteTrack\n"
        )

        f.write(
            f"Confidence threshold: "
            f"{CONFIDENCE_THRESHOLD}\n"
        )

        f.write(
            f"Image size: "
            f"{IMAGE_SIZE}\n"
        )

        f.write(
            f"Classes: person ({PERSON_CLASS_ID})\n"
        )

        f.write("\nEvidence contract\n")
        f.write("-" * 60 + "\n")

        f.write(
            "Real YOLO detections: TRUE\n"
        )

        f.write(
            "ByteTrack identity assignment: TRUE\n"
        )

        f.write(
            "Interpolation: FALSE\n"
        )

        f.write(
            "Prediction: FALSE\n"
        )

        f.write(
            "Kalman filtering: FALSE\n"
        )

        f.write(
            "Synthetic observations: FALSE\n"
        )

        f.write(
            "Pose estimation: FALSE\n"
        )

        f.write(
            "Shot classification: FALSE\n"
        )

        f.write(
            "Make/Miss classification: FALSE\n"
        )

    # --------------------------------------------------------
    # Terminal summary
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("PLAYER TRACKING V2 COMPLETE")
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
        f"Player observations:    "
        f"{total_observations}"
    )

    print(
        f"Unique track IDs:       "
        f"{len(track_points)}"
    )

    print(
        f"Useful tracks >=20:     "
        f"{len(useful_tracks)}"
    )

    print(
        f"Longest track ID:       "
        f"{longest_track_id}"
    )

    print(
        f"Longest track points:   "
        f"{longest_track_points}"
    )

    print(
        f"Average useful length:  "
        f"{average_track_length:.2f}"
    )

    print(
        f"Maximum players/frame:  "
        f"{max_players_in_frame}"
    )

    print(
        f"Best confidence:        "
        f"{best_confidence:.6f}"
    )

    print("\nOutputs:")
    print(
        f"  {OUTPUT_CSV}"
    )

    print(
        f"  {REPORT_FILE}"
    )

    print("\nEvidence contract:")
    print("  Real YOLO detections:       TRUE")
    print("  ByteTrack identity:         TRUE")
    print("  Interpolation:              FALSE")
    print("  Prediction:                 FALSE")
    print("  Synthetic observations:     FALSE")
    print("  Pose estimation:            FALSE")
    print("  Shot classification:        FALSE")
    print("  Make/Miss classification:   FALSE")

    print("\nStage 3B V2 finished.")


if __name__ == "__main__":
    main()