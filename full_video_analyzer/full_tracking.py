import csv
import os
import math
from collections import defaultdict

# ============================================================
# COURTVISION — STAGE 2
# FULL-VIDEO BALL TRACKING
# ============================================================

INPUT_CSV = "full_detections.csv"
OUTPUT_CSV = "full_tracking.csv"
REPORT_FILE = "full_tracking_report.txt"

# ------------------------------------------------------------
# Tracking parameters
# ------------------------------------------------------------

# Maximum allowed frame gap between observations
MAX_FRAME_GAP = 5

# Maximum allowed movement between consecutive observations
# (pixels per frame, approximately)
MAX_SPEED = 100.0

# Maximum number of frames a track can remain alive without
# receiving a new detection
MAX_MISSED_FRAMES = 5

# Minimum observations for a track to be considered useful
MIN_TRACK_POINTS = 5


def distance(x1, y1, x2, y2):
    return math.sqrt(
        (x2 - x1) ** 2 +
        (y2 - y1) ** 2
    )


def load_detections():

    detections = []

    with open(INPUT_CSV, "r", newline="", encoding="utf-8") as f:

        reader = csv.DictReader(f)

        for row in reader:

            detections.append({
                "frame": int(row["frame"]),
                "time_seconds": float(row["time_seconds"]),
                "x": float(row["x"]),
                "y": float(row["y"]),
                "width": float(row["width"]),
                "height": float(row["height"]),
                "confidence": float(row["confidence"])
            })

    return detections


def main():

    print("=" * 60)
    print("COURTVISION — FULL-VIDEO BALL TRACKING")
    print("=" * 60)

    # --------------------------------------------------------
    # Check input
    # --------------------------------------------------------

    if not os.path.exists(INPUT_CSV):
        raise FileNotFoundError(
            f"Input file not found: {INPUT_CSV}"
        )

    # --------------------------------------------------------
    # Load detections
    # --------------------------------------------------------

    print("\nLoading detections...")

    detections = load_detections()

    print(f"Loaded detections: {len(detections)}")

    if not detections:
        raise RuntimeError("No detections found.")

    # --------------------------------------------------------
    # Group detections by frame
    # --------------------------------------------------------

    frame_detections = defaultdict(list)

    for detection in detections:
        frame_detections[detection["frame"]].append(detection)

    frames = sorted(frame_detections.keys())

    # --------------------------------------------------------
    # Track representation
    # --------------------------------------------------------

    tracks = {}

    next_track_id = 1

    # Each track stores:
    #
    # points
    # last_frame
    # last_x
    # last_y
    # missed
    #
    # No interpolation or prediction is performed.
    # A track only contains actual YOLO detections.

    # --------------------------------------------------------
    # Process frame by frame
    # --------------------------------------------------------

    print("\nBuilding temporal tracks...\n")

    for frame_index, frame_number in enumerate(frames):

        current_detections = frame_detections[frame_number]

        # ----------------------------------------------------
        # Remove tracks that are too old
        # ----------------------------------------------------

        active_tracks = []

        for track_id, track in tracks.items():

            frame_gap = frame_number - track["last_frame"]

            if frame_gap <= MAX_MISSED_FRAMES:

                active_tracks.append(track_id)

        # ----------------------------------------------------
        # Candidate assignments
        # ----------------------------------------------------

        possible_matches = []

        for detection_index, detection in enumerate(
            current_detections
        ):

            for track_id in active_tracks:

                track = tracks[track_id]

                frame_gap = (
                    frame_number -
                    track["last_frame"]
                )

                if frame_gap <= 0:
                    continue

                if frame_gap > MAX_FRAME_GAP:
                    continue

                movement = distance(
                    track["last_x"],
                    track["last_y"],
                    detection["x"],
                    detection["y"]
                )

                # Convert movement into pixels/frame.
                speed = movement / frame_gap

                if speed > MAX_SPEED:
                    continue

                # Lower cost = better match
                cost = speed + (
                    frame_gap * 5.0
                )

                # Slight preference for high-confidence
                # detections.
                cost -= detection["confidence"] * 10.0

                possible_matches.append(
                    (
                        cost,
                        track_id,
                        detection_index
                    )
                )

        # ----------------------------------------------------
        # Greedy assignment
        # ----------------------------------------------------

        possible_matches.sort(
            key=lambda x: x[0]
        )

        assigned_tracks = set()
        assigned_detections = set()

        assignments = []

        for cost, track_id, detection_index in possible_matches:

            if track_id in assigned_tracks:
                continue

            if detection_index in assigned_detections:
                continue

            assigned_tracks.add(track_id)
            assigned_detections.add(detection_index)

            assignments.append(
                (
                    track_id,
                    detection_index
                )
            )

        # ----------------------------------------------------
        # Update matched tracks
        # ----------------------------------------------------

        for track_id, detection_index in assignments:

            detection = current_detections[
                detection_index
            ]

            track = tracks[track_id]

            track["points"].append(detection)

            track["last_frame"] = detection["frame"]
            track["last_x"] = detection["x"]
            track["last_y"] = detection["y"]
            track["missed"] = 0

        # ----------------------------------------------------
        # Increase missed count for unmatched tracks
        # ----------------------------------------------------

        for track_id in active_tracks:

            if track_id not in assigned_tracks:

                tracks[track_id]["missed"] += 1

        # ----------------------------------------------------
        # Create new tracks for unmatched detections
        # ----------------------------------------------------

        for detection_index, detection in enumerate(
            current_detections
        ):

            if detection_index in assigned_detections:
                continue

            track_id = next_track_id
            next_track_id += 1

            tracks[track_id] = {
                "points": [detection],
                "last_frame": detection["frame"],
                "last_x": detection["x"],
                "last_y": detection["y"],
                "missed": 0
            }

        # ----------------------------------------------------
        # Progress
        # ----------------------------------------------------

        if (frame_index + 1) % 250 == 0:

            print(
                f"Processed frame group "
                f"{frame_index + 1}/{len(frames)} | "
                f"Tracks created: {next_track_id - 1}"
            )

    # --------------------------------------------------------
    # Keep only useful tracks
    # --------------------------------------------------------

    useful_tracks = {}

    for track_id, track in tracks.items():

        if len(track["points"]) >= MIN_TRACK_POINTS:

            useful_tracks[track_id] = track

    # --------------------------------------------------------
    # Write tracking CSV
    # --------------------------------------------------------

    print("\nWriting tracking CSV...")

    with open(
        OUTPUT_CSV,
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "track_id",
            "frame",
            "time_seconds",
            "x",
            "y",
            "width",
            "height",
            "confidence"
        ])

        for track_id in sorted(useful_tracks.keys()):

            track = useful_tracks[track_id]

            for point in track["points"]:

                writer.writerow([
                    track_id,
                    point["frame"],
                    f"{point['time_seconds']:.6f}",
                    f"{point['x']:.3f}",
                    f"{point['y']:.3f}",
                    f"{point['width']:.3f}",
                    f"{point['height']:.3f}",
                    f"{point['confidence']:.6f}"
                ])

    # --------------------------------------------------------
    # Track statistics
    # --------------------------------------------------------

    track_lengths = []

    for track in useful_tracks.values():
        track_lengths.append(
            len(track["points"])
        )

    longest_track_id = None

    if useful_tracks:

        longest_track_id = max(
            useful_tracks,
            key=lambda tid: len(
                useful_tracks[tid]["points"]
            )
        )

    # --------------------------------------------------------
    # Report
    # --------------------------------------------------------

    with open(
        REPORT_FILE,
        "w",
        encoding="utf-8"
    ) as f:

        f.write(
            "COURTVISION — FULL-VIDEO BALL TRACKING REPORT\n"
        )
        f.write("=" * 60 + "\n\n")

        f.write(
            f"Input detections: {len(detections)}\n"
        )

        f.write(
            f"Detection frames: {len(frames)}\n"
        )

        f.write(
            f"Total tracks created: {next_track_id - 1}\n"
        )

        f.write(
            f"Useful tracks: {len(useful_tracks)}\n"
        )

        if track_lengths:

            f.write(
                f"Longest track: "
                f"{longest_track_id}\n"
            )

            f.write(
                f"Longest track points: "
                f"{max(track_lengths)}\n"
            )

            f.write(
                f"Average useful track length: "
                f"{sum(track_lengths) / len(track_lengths):.2f}\n"
            )

        f.write("\nTracking parameters\n")
        f.write("-" * 60 + "\n")

        f.write(
            f"MAX_FRAME_GAP: {MAX_FRAME_GAP}\n"
        )

        f.write(
            f"MAX_SPEED: {MAX_SPEED}\n"
        )

        f.write(
            f"MAX_MISSED_FRAMES: "
            f"{MAX_MISSED_FRAMES}\n"
        )

        f.write(
            f"MIN_TRACK_POINTS: "
            f"{MIN_TRACK_POINTS}\n"
        )

        f.write("\nEvidence contract\n")
        f.write("-" * 60 + "\n")

        f.write(
            "Real YOLO detections only: TRUE\n"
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
            "Synthetic points: FALSE\n"
        )

        f.write(
            "Trajectory mutation: FALSE\n"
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
    print("TRACKING COMPLETE")
    print("=" * 60)

    print(
        f"Input detections:       {len(detections)}"
    )

    print(
        f"Detection frames:       {len(frames)}"
    )

    print(
        f"Tracks created:         {next_track_id - 1}"
    )

    print(
        f"Useful tracks:          {len(useful_tracks)}"
    )

    if track_lengths:

        print(
            f"Longest track ID:       {longest_track_id}"
        )

        print(
            f"Longest track points:   "
            f"{max(track_lengths)}"
        )

        print(
            f"Average track length:   "
            f"{sum(track_lengths) / len(track_lengths):.2f}"
        )

    print("\nOutputs:")
    print(f"  {OUTPUT_CSV}")
    print(f"  {REPORT_FILE}")

    print("\nEvidence contract:")
    print("  Real YOLO detections only: TRUE")
    print("  Interpolation:             FALSE")
    print("  Prediction:                FALSE")
    print("  Kalman filtering:          FALSE")
    print("  Synthetic points:          FALSE")
    print("  Trajectory mutation:       FALSE")
    print("  Shot classification:       FALSE")
    print("  Make/Miss classification:  FALSE")

    print("\nStage 2 finished.")


if __name__ == "__main__":
    main()