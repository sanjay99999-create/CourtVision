import csv
import os
import cv2
from collections import defaultdict


# ============================================================
# COURTVISION — STAGE 3A VALIDATION
# PLAYER DETECTION INSPECTION
# ============================================================

VIDEO_PATH = "../basketball_partB.mp4"
PLAYER_CSV = "full_players.csv"

OUTPUT_VIDEO = "player_detection_inspection.mp4"

# Draw every detected player
BOX_THICKNESS = 2

# Only display confidence above this value
DISPLAY_CONFIDENCE = 0.25


def load_player_detections():

    detections = defaultdict(list)

    with open(
        PLAYER_CSV,
        "r",
        newline="",
        encoding="utf-8"
    ) as f:

        reader = csv.DictReader(f)

        for row in reader:

            frame = int(row["frame"])

            detection = {
                "x1": float(row["x1"]),
                "y1": float(row["y1"]),
                "x2": float(row["x2"]),
                "y2": float(row["y2"]),
                "confidence": float(row["confidence"]),
            }

            detections[frame].append(detection)

    return detections


def main():

    print("=" * 60)
    print("COURTVISION — PLAYER DETECTION INSPECTION")
    print("=" * 60)

    # --------------------------------------------------------
    # Check files
    # --------------------------------------------------------

    if not os.path.exists(VIDEO_PATH):
        raise FileNotFoundError(
            f"Video not found: {VIDEO_PATH}"
        )

    if not os.path.exists(PLAYER_CSV):
        raise FileNotFoundError(
            f"Player CSV not found: {PLAYER_CSV}"
        )

    # --------------------------------------------------------
    # Load detections
    # --------------------------------------------------------

    print("\nLoading player detections...")

    detections = load_player_detections()

    total_detections = sum(
        len(v) for v in detections.values()
    )

    print(
        f"Frames containing detections: "
        f"{len(detections)}"
    )

    print(
        f"Total player detections: "
        f"{total_detections}"
    )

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

    print(
        f"FPS:            {fps:.3f}"
    )

    print(
        f"Resolution:     {width} x {height}"
    )

    print(
        f"Total frames:   {total_frames}"
    )

    # --------------------------------------------------------
    # Create output video
    # --------------------------------------------------------

    writer = cv2.VideoWriter(
        OUTPUT_VIDEO,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height)
    )

    if not writer.isOpened():
        cap.release()
        raise RuntimeError(
            "Could not create output video."
        )

    # --------------------------------------------------------
    # Process video
    # --------------------------------------------------------

    print("\nRendering inspection video...\n")

    frame_number = 0
    frames_rendered = 0

    try:

        while True:

            ret, frame = cap.read()

            if not ret:
                break

            frame_detections = detections.get(
                frame_number,
                []
            )

            displayed_players = 0

            # ------------------------------------------------
            # Draw player detections
            # ------------------------------------------------

            for detection in frame_detections:

                confidence = detection["confidence"]

                if confidence < DISPLAY_CONFIDENCE:
                    continue

                x1 = int(detection["x1"])
                y1 = int(detection["y1"])
                x2 = int(detection["x2"])
                y2 = int(detection["y2"])

                # Keep coordinates inside frame
                x1 = max(0, min(x1, width - 1))
                y1 = max(0, min(y1, height - 1))
                x2 = max(0, min(x2, width - 1))
                y2 = max(0, min(y2, height - 1))

                # Draw player box
                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    BOX_THICKNESS
                )

                # Confidence label
                label = f"PLAYER {confidence:.2f}"

                cv2.putText(
                    frame,
                    label,
                    (x1, max(20, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (0, 255, 0),
                    1,
                    cv2.LINE_AA
                )

                displayed_players += 1

            # ------------------------------------------------
            # Information panel
            # ------------------------------------------------

            cv2.rectangle(
                frame,
                (10, 10),
                (360, 100),
                (0, 0, 0),
                -1
            )

            cv2.putText(
                frame,
                "COURTVISION",
                (20, 38),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

            cv2.putText(
                frame,
                f"Frame: {frame_number}",
                (20, 64),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                1
            )

            cv2.putText(
                frame,
                f"Players: {displayed_players}",
                (180, 64),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                1
            )

            # ------------------------------------------------
            # Write frame
            # ------------------------------------------------

            writer.write(frame)

            frame_number += 1
            frames_rendered += 1

            # ------------------------------------------------
            # Progress
            # ------------------------------------------------

            if frames_rendered % 250 == 0:

                progress = (
                    frames_rendered /
                    total_frames *
                    100
                )

                print(
                    f"Rendered "
                    f"{frames_rendered}/"
                    f"{total_frames} "
                    f"({progress:.1f}%)"
                )

    except KeyboardInterrupt:

        print(
            "\nRendering interrupted by user."
        )

    finally:

        cap.release()
        writer.release()

    # --------------------------------------------------------
    # Final report
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("PLAYER INSPECTION COMPLETE")
    print("=" * 60)

    print(
        f"Frames rendered: "
        f"{frames_rendered}"
    )

    print(
        f"Output video: "
        f"{OUTPUT_VIDEO}"
    )

    print("\nEvidence contract:")
    print("  Original broadcast preserved: TRUE")
    print("  Existing YOLO detections only: TRUE")
    print("  Interpolation:                 FALSE")
    print("  Prediction:                    FALSE")
    print("  Player tracking:               FALSE")
    print("  Pose estimation:               FALSE")
    print("  Shot classification:           FALSE")
    print("  Make/Miss classification:      FALSE")

    print("\nStage 3A validation finished.")


if __name__ == "__main__":
    main()