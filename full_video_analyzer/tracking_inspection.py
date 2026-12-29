
import cv2
import csv
import os
from collections import defaultdict
from ultralytics import YOLO


# ============================================================
# COURTVISION — BYTETRACK PLAYER ID INSPECTION
# ============================================================

VIDEO_PATH = "../basketball_partB.mp4"
TRACKING_CSV = "full_player_tracking.csv"

OUTPUT_DIR = "tracking_inspection_v2"

TOP_TRACKS = 10

# Include some context before and after each track.
CONTEXT_SECONDS = 1.0

# Keep clips manageable.
MAX_CLIP_SECONDS = 12

# Video rendering settings.
OUTPUT_FPS = None


def load_tracks():

    tracks = defaultdict(list)

    with open(
        TRACKING_CSV,
        "r",
        newline="",
        encoding="utf-8"
    ) as file:

        reader = csv.DictReader(file)

        for row in reader:

            track_id = int(row["track_id"])
            frame = int(row["frame"])

            tracks[track_id].append({
                "frame": frame,
                "x1": float(row["x1"]),
                "y1": float(row["y1"]),
                "x2": float(row["x2"]),
                "y2": float(row["y2"]),
                "confidence": float(row["confidence"])
            })

    for track_id in tracks:

        tracks[track_id].sort(
            key=lambda item: item["frame"]
        )

    return tracks


def main():

    print("=" * 60)
    print("COURTVISION — PLAYER TRACK INSPECTION")
    print("=" * 60)

    if not os.path.exists(VIDEO_PATH):
        raise FileNotFoundError(
            f"Video not found: {VIDEO_PATH}"
        )

    if not os.path.exists(TRACKING_CSV):
        raise FileNotFoundError(
            f"Tracking CSV not found: {TRACKING_CSV}"
        )

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )

    tracks = load_tracks()

    # --------------------------------------------------------
    # Rank tracks by observation count
    # --------------------------------------------------------

    ranked_tracks = sorted(
        tracks.items(),
        key=lambda item: len(item[1]),
        reverse=True
    )

    selected_tracks = ranked_tracks[:TOP_TRACKS]

    print(
        f"\nTotal unique tracks: {len(tracks)}"
    )

    print(
        f"Inspecting top {len(selected_tracks)} tracks"
    )

    # --------------------------------------------------------
    # Open source video
    # --------------------------------------------------------

    cap = cv2.VideoCapture(VIDEO_PATH)

    if not cap.isOpened():
        raise RuntimeError(
            "Could not open source video."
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

    if OUTPUT_FPS is not None:
        output_fps = OUTPUT_FPS
    else:
        output_fps = fps

    report_path = os.path.join(
        OUTPUT_DIR,
        "tracking_inspection_report.txt"
    )

    report_lines = []

    report_lines.append(
        "COURTVISION — BYTETRACK PLAYER INSPECTION"
    )

    report_lines.append("=" * 60)

    report_lines.append(
        f"Video FPS: {fps:.3f}"
    )

    report_lines.append(
        f"Video resolution: {width} x {height}"
    )

    report_lines.append(
        f"Total source frames: {total_frames}"
    )

    report_lines.append(
        f"Unique tracks: {len(tracks)}"
    )

    report_lines.append("")

    # --------------------------------------------------------
    # Render each selected track
    # --------------------------------------------------------

    for rank, (track_id, observations) in enumerate(
        selected_tracks,
        start=1
    ):

        first_frame = observations[0]["frame"]
        last_frame = observations[-1]["frame"]

        context_frames = int(
            CONTEXT_SECONDS * fps
        )

        clip_start = max(
            0,
            first_frame - context_frames
        )

        clip_end = min(
            total_frames - 1,
            last_frame + context_frames
        )

        max_frames = int(
            MAX_CLIP_SECONDS * fps
        )

        if clip_end - clip_start + 1 > max_frames:

            clip_start = max(
                0,
                first_frame - max_frames // 2
            )

            clip_end = min(
                total_frames - 1,
                clip_start + max_frames - 1
            )

        output_path = os.path.join(
            OUTPUT_DIR,
            f"track_{rank:02d}_id_{track_id}.mp4"
        )

        writer = cv2.VideoWriter(
            output_path,
            cv2.VideoWriter_fourcc(*"mp4v"),
            output_fps,
            (width, height)
        )

        if not writer.isOpened():
            raise RuntimeError(
                f"Could not create video: {output_path}"
            )

        # Map observations by frame number.
        observation_map = {
            item["frame"]: item
            for item in observations
        }

        cap.set(
            cv2.CAP_PROP_POS_FRAMES,
            clip_start
        )

        current_frame = clip_start

        while current_frame <= clip_end:

            success, frame = cap.read()

            if not success:
                break

            observation = observation_map.get(
                current_frame
            )

            if observation is not None:

                x1 = int(observation["x1"])
                y1 = int(observation["y1"])
                x2 = int(observation["x2"])
                y2 = int(observation["y2"])

                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    3
                )

                label = (
                    f"ID {track_id} "
                    f"Conf {observation['confidence']:.2f}"
                )

                cv2.putText(
                    frame,
                    label,
                    (x1, max(25, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )

            # Frame number overlay.
            cv2.putText(
                frame,
                f"Frame {current_frame}",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2
            )

            writer.write(frame)

            current_frame += 1

        writer.release()

        report_lines.append(
            f"Rank {rank}: Track ID {track_id}"
        )

        report_lines.append(
            f"  Observations: {len(observations)}"
        )

        report_lines.append(
            f"  Start frame: {first_frame}"
        )

        report_lines.append(
            f"  End frame: {last_frame}"
        )

        report_lines.append(
            f"  Frame span: {last_frame - first_frame + 1}"
        )

        report_lines.append(
            f"  Average confidence: "
            f"{sum(item['confidence'] for item in observations) / len(observations):.4f}"
        )

        report_lines.append(
            f"  Clip: {output_path}"
        )

        report_lines.append("")

        print(
            f"Rendered {rank}/{len(selected_tracks)} | "
            f"Track ID {track_id} | "
            f"{len(observations)} observations"
        )

    cap.release()

    # --------------------------------------------------------
    # Save report
    # --------------------------------------------------------

    report_lines.append(
        "Evidence contract"
    )

    report_lines.append("-" * 60)

    report_lines.append(
        "Original YOLO detections: TRUE"
    )

    report_lines.append(
        "ByteTrack IDs: TRUE"
    )

    report_lines.append(
        "New detections created: FALSE"
    )

    report_lines.append(
        "Interpolation: FALSE"
    )

    report_lines.append(
        "Synthetic observations: FALSE"
    )

    report_lines.append(
        "Tracking CSV modified: FALSE"
    )

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(
            "\n".join(report_lines)
        )

    print("\n" + "=" * 60)
    print("INSPECTION COMPLETE")
    print("=" * 60)

    print(
        f"Output directory: {OUTPUT_DIR}"
    )

    print(
        f"Report: {report_path}"
    )


if __name__ == "__main__":
    main()
