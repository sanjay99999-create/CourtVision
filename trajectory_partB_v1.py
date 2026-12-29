import csv
import math
import os
import json
from pathlib import Path

import cv2
import numpy as np


# =============================================================================
# COURTVISION PART B — TRAJECTORY V1
# AUTHENTICATED BALL TRACK -> REAL TRAJECTORY
#
# IMPORTANT:
#   - Uses tracking_partB_v1.csv
#   - Uses REAL observations only
#   - NO interpolation
#   - NO prediction
#   - NO Kalman
#   - NO synthetic trajectory points
#   - This stage does NOT decide make/miss
# =============================================================================


BASE = Path("/Users/sanjaypabbisetty/Desktop/Self_projects/CourtVision")

INPUT_CSV = BASE / "tracking_partB_v1.csv"
INPUT_VIDEO = BASE / "basketball_partB.mp4"

OUTPUT_CSV = BASE / "trajectory_partB_v1.csv"
OUTPUT_JSON = BASE / "trajectory_partB_v1.json"
OUTPUT_REPORT = BASE / "trajectory_partB_v1_report.txt"
OUTPUT_VIDEO = BASE / "trajectory_partB_v1.mp4"


# =============================================================================
# HELPERS
# =============================================================================

def safe_float(value, default=None):
    try:
        if value is None or str(value).strip() == "":
            return default
        return float(value)
    except Exception:
        return default


def safe_int(value, default=None):
    try:
        if value is None or str(value).strip() == "":
            return default
        return int(float(value))
    except Exception:
        return default


def first_existing(row, names):
    for name in names:
        if name in row:
            return row[name]
    return None


def distance(a, b):
    return math.hypot(
        b["x"] - a["x"],
        b["y"] - a["y"]
    )


def median(values, default=0.0):
    if not values:
        return default
    return float(np.median(values))


# =============================================================================
# LOAD TRACK
# =============================================================================

def load_tracking_csv(path):
    if not path.exists():
        raise FileNotFoundError(
            f"Tracking CSV not found:\n{path}\n\n"
            f"Run tracking_partB_v1.py first."
        )

    rows = []

    with open(path, "r", newline="") as f:
        reader = csv.DictReader(f)

        if reader.fieldnames is None:
            raise RuntimeError("Tracking CSV has no header.")

        print("CSV columns:")
        print(", ".join(reader.fieldnames))
        print()

        for row in reader:

            frame = first_existing(
                row,
                ["frame", "frame_id", "Frame"]
            )

            x = first_existing(
                row,
                ["x", "cx", "center_x", "X"]
            )

            y = first_existing(
                row,
                ["y", "cy", "center_y", "Y"]
            )

            r = first_existing(
                row,
                ["r", "radius", "ball_radius"]
            )

            score = first_existing(
                row,
                ["score", "confidence", "conf"]
            )

            track_id = first_existing(
                row,
                ["track_id", "track", "Track ID", "id"]
            )

            frame = safe_int(frame)
            x = safe_float(x)
            y = safe_float(y)
            r = safe_float(r, 0.0)
            score = safe_float(score, 0.0)
            track_id = safe_int(track_id)

            if frame is None or x is None or y is None:
                continue

            rows.append({
                "frame": frame,
                "x": x,
                "y": y,
                "r": r,
                "score": score,
                "track_id": track_id,
            })

    if not rows:
        raise RuntimeError("No usable real observations found in tracking CSV.")

    return rows


# =============================================================================
# SELECT AUTHENTICATED TRACK
# =============================================================================

def select_track(rows):
    """
    Prefer Track 244 because Tracking V1 authenticated it.

    If the CSV does not contain track IDs, use all rows.
    """

    track_ids = [
        r["track_id"]
        for r in rows
        if r["track_id"] is not None
    ]

    if 244 in track_ids:
        selected = [
            r for r in rows
            if r["track_id"] == 244
        ]

        return selected, 244

    # If there is exactly one track, use it.
    unique_ids = sorted(set(track_ids))

    if len(unique_ids) == 1:
        tid = unique_ids[0]
        selected = [r for r in rows if r["track_id"] == tid]
        return selected, tid

    # Otherwise select the longest track.
    groups = {}

    for r in rows:
        tid = r["track_id"]
        groups.setdefault(tid, []).append(r)

    best_tid = max(
        groups,
        key=lambda k: len(groups[k])
    )

    return groups[best_tid], best_tid


# =============================================================================
# TRAJECTORY METRICS
# =============================================================================

def calculate_metrics(points, fps):
    points = sorted(points, key=lambda p: p["frame"])

    if len(points) < 2:
        return {
            "total_distance": 0.0,
            "average_speed": 0.0,
            "maximum_speed": 0.0,
            "frame_gaps": [],
            "max_gap": 0,
            "direction_reversals": 0,
            "apex_frame": None,
            "apex_y": None,
            "x_rmse": None,
            "y_rmse": None,
            "r2_y": None,
        }

    speeds = []
    distances = []
    gaps = []

    for a, b in zip(points[:-1], points[1:]):

        df = b["frame"] - a["frame"]

        if df <= 0:
            continue

        d = distance(a, b)
        speed = d / df

        distances.append(d)
        speeds.append(speed)

        if df > 1:
            gaps.append(df)

    total_distance = float(sum(distances))

    average_speed = (
        total_distance / max(1, points[-1]["frame"] - points[0]["frame"])
    )

    maximum_speed = max(speeds) if speeds else 0.0

    # -------------------------------------------------------------------------
    # Direction reversals
    # -------------------------------------------------------------------------

    directions = []

    for a, b in zip(points[:-1], points[1:]):

        dx = b["x"] - a["x"]
        dy = b["y"] - a["y"]

        if abs(dx) + abs(dy) < 1e-6:
            continue

        angle = math.atan2(dy, dx)
        directions.append(angle)

    reversals = 0

    for a, b in zip(directions[:-1], directions[1:]):

        delta = abs(math.atan2(
            math.sin(b - a),
            math.cos(b - a)
        ))

        if delta > math.radians(120):
            reversals += 1

    # -------------------------------------------------------------------------
    # Apex
    #
    # Image coordinates:
    #     smaller y = higher position
    #
    # Therefore the minimum y is the visual apex.
    # -------------------------------------------------------------------------

    apex_point = min(points, key=lambda p: p["y"])

    apex_frame = apex_point["frame"]
    apex_y = apex_point["y"]

    # -------------------------------------------------------------------------
    # Quadratic fit
    #
    # This is ANALYSIS ONLY.
    # It does NOT create trajectory observations.
    # -------------------------------------------------------------------------

    x_rmse = None
    y_rmse = None
    r2_y = None

    if len(points) >= 5:

        frames = np.array(
            [p["frame"] for p in points],
            dtype=float
        )

        xs = np.array(
            [p["x"] for p in points],
            dtype=float
        )

        ys = np.array(
            [p["y"] for p in points],
            dtype=float
        )

        t = frames - frames[0]

        try:
            x_coeff = np.polyfit(t, xs, 1)
            x_pred = np.polyval(x_coeff, t)

            x_rmse = float(
                np.sqrt(np.mean((xs - x_pred) ** 2))
            )
        except Exception:
            pass

        try:
            y_coeff = np.polyfit(t, ys, 2)
            y_pred = np.polyval(y_coeff, t)

            y_rmse = float(
                np.sqrt(np.mean((ys - y_pred) ** 2))
            )

            ss_res = float(
                np.sum((ys - y_pred) ** 2)
            )

            ss_tot = float(
                np.sum((ys - np.mean(ys)) ** 2)
            )

            if ss_tot > 1e-9:
                r2_y = float(
                    1.0 - (ss_res / ss_tot)
                )

        except Exception:
            pass

    return {
        "total_distance": total_distance,
        "average_speed": average_speed,
        "maximum_speed": maximum_speed,
        "frame_gaps": gaps,
        "max_gap": max(gaps) if gaps else 0,
        "direction_reversals": reversals,
        "apex_frame": apex_frame,
        "apex_y": apex_y,
        "x_rmse": x_rmse,
        "y_rmse": y_rmse,
        "r2_y": r2_y,
    }


# =============================================================================
# SHOT-LIKE MOTION ANALYSIS
# =============================================================================

def analyze_motion(points, metrics):

    if len(points) < 5:
        return {
            "trajectory_candidate": False,
            "reason": "INSUFFICIENT_REAL_OBSERVATIONS",
            "confidence": 0.0,
        }

    points = sorted(points, key=lambda p: p["frame"])

    first = points[0]
    last = points[-1]
    apex = min(points, key=lambda p: p["y"])

    vertical_rise = first["y"] - apex["y"]
    vertical_fall = last["y"] - apex["y"]

    # Image-space basketball flight:
    # ball normally rises -> apex -> falls.
    rise_exists = vertical_rise > 15.0
    fall_exists = vertical_fall > 10.0

    # Need enough temporal coverage around apex.
    apex_index = points.index(apex)

    has_pre_apex = apex_index >= 2
    has_post_apex = apex_index <= len(points) - 3

    candidate = (
        rise_exists
        and fall_exists
        and has_pre_apex
        and has_post_apex
    )

    confidence = 0.0

    if rise_exists:
        confidence += 0.30

    if fall_exists:
        confidence += 0.30

    if has_pre_apex and has_post_apex:
        confidence += 0.20

    if metrics["direction_reversals"] <= 2:
        confidence += 0.10

    if metrics["max_gap"] <= 3:
        confidence += 0.10

    if not candidate:
        reason = "NO_CLEAR_RISE_APEX_FALL_PATTERN"
    else:
        reason = "REAL_TRACK_HAS_RISE_APEX_FALL_PATTERN"

    return {
        "trajectory_candidate": candidate,
        "reason": reason,
        "confidence": min(1.0, confidence),
        "vertical_rise_px": vertical_rise,
        "vertical_fall_px": vertical_fall,
    }


# =============================================================================
# WRITE TRAJECTORY CSV
# =============================================================================

def write_trajectory_csv(points):

    with open(OUTPUT_CSV, "w", newline="") as f:

        writer = csv.writer(f)

        writer.writerow([
            "frame",
            "x",
            "y",
            "radius",
            "score",
            "track_id",
            "real_observation",
        ])

        for p in points:

            writer.writerow([
                p["frame"],
                f'{p["x"]:.3f}',
                f'{p["y"]:.3f}',
                f'{p["r"]:.3f}',
                f'{p["score"]:.6f}',
                p["track_id"],
                "TRUE",
            ])


# =============================================================================
# VIDEO VISUALIZATION
# =============================================================================

def render_video(points, fps):

    if not INPUT_VIDEO.exists():
        print("Video not found. Skipping trajectory rendering.")
        return False

    cap = cv2.VideoCapture(str(INPUT_VIDEO))

    if not cap.isOpened():
        print("Could not open input video. Skipping rendering.")
        return False

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    input_fps = cap.get(cv2.CAP_PROP_FPS)

    if input_fps <= 0:
        input_fps = fps

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    writer = cv2.VideoWriter(
        str(OUTPUT_VIDEO),
        fourcc,
        input_fps,
        (width, height)
    )

    point_by_frame = {
        p["frame"]: p
        for p in points
    }

    ordered_frames = sorted(point_by_frame.keys())

    trajectory_so_far = []

    frame_index = 0

    while True:

        ok, frame = cap.read()

        if not ok:
            break

        if frame_index in point_by_frame:

            p = point_by_frame[frame_index]

            trajectory_so_far.append(
                (int(round(p["x"])), int(round(p["y"])))
            )

        # ---------------------------------------------------------------------
        # Draw real trajectory only.
        # ---------------------------------------------------------------------

        for i in range(1, len(trajectory_so_far)):

            cv2.line(
                frame,
                trajectory_so_far[i - 1],
                trajectory_so_far[i],
                (0, 255, 0),
                2
            )

        # Current real observation
        if frame_index in point_by_frame:

            p = point_by_frame[frame_index]

            x = int(round(p["x"]))
            y = int(round(p["y"]))
            r = max(3, int(round(p["r"])))

            cv2.circle(
                frame,
                (x, y),
                r + 3,
                (0, 255, 255),
                2
            )

            cv2.putText(
                frame,
                f"REAL BALL  frame={frame_index}",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 255),
                2
            )

        cv2.putText(
            frame,
            "COURTVISION PART B - TRAJECTORY V1",
            (20, height - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2
        )

        writer.write(frame)

        frame_index += 1

    cap.release()
    writer.release()

    return True


# =============================================================================
# MAIN
# =============================================================================

def main():

    print("=" * 90)
    print("COURTVISION PART B — TRAJECTORY V1")
    print("AUTHENTICATED BALL TRACK -> REAL TRAJECTORY")
    print("=" * 90)
    print()

    print("Input tracking CSV:")
    print(INPUT_CSV)
    print()

    if not INPUT_CSV.exists():

        print("ERROR: tracking_partB_v1.csv not found.")
        print()
        print("Expected:")
        print(INPUT_CSV)
        print()
        print("Run tracking_partB_v1.py first.")
        return

    # -------------------------------------------------------------------------
    # Load
    # -------------------------------------------------------------------------

    all_rows = load_tracking_csv(INPUT_CSV)

    print(f"Real rows loaded: {len(all_rows)}")
    print()

    # -------------------------------------------------------------------------
    # Select authenticated track
    # -------------------------------------------------------------------------

    points, track_id = select_track(all_rows)

    points = sorted(
        points,
        key=lambda p: p["frame"]
    )

    if not points:
        raise RuntimeError("No authenticated track observations found.")

    print("=" * 90)
    print("AUTHENTICATED TRACK")
    print("=" * 90)

    print(f"Track ID              : {track_id}")
    print(f"Real observations     : {len(points)}")
    print(f"Start frame           : {points[0]['frame']}")
    print(f"End frame             : {points[-1]['frame']}")
    print(
        f"Frame span            : "
        f"{points[-1]['frame'] - points[0]['frame'] + 1}"
    )

    # -------------------------------------------------------------------------
    # Metrics
    # -------------------------------------------------------------------------

    fps = 59.94

    if INPUT_VIDEO.exists():

        cap = cv2.VideoCapture(str(INPUT_VIDEO))

        detected_fps = cap.get(cv2.CAP_PROP_FPS)

        if detected_fps > 0:
            fps = detected_fps

        cap.release()

    metrics = calculate_metrics(points, fps)

    motion = analyze_motion(points, metrics)

    # -------------------------------------------------------------------------
    # Write CSV
    # -------------------------------------------------------------------------

    write_trajectory_csv(points)

    # -------------------------------------------------------------------------
    # Render
    # -------------------------------------------------------------------------

    video_created = render_video(points, fps)

    # -------------------------------------------------------------------------
    # Time
    # -------------------------------------------------------------------------

    frame_span = points[-1]["frame"] - points[0]["frame"]

    flight_time = (
        frame_span / fps
        if fps > 0
        else 0.0
    )

    # -------------------------------------------------------------------------
    # JSON
    # -------------------------------------------------------------------------

    result = {
        "version": "PART_B_TRAJECTORY_V1",

        "input_csv": str(INPUT_CSV),
        "input_video": str(INPUT_VIDEO),

        "track_id": track_id,

        "real_observations": len(points),

        "start_frame": points[0]["frame"],
        "end_frame": points[-1]["frame"],
        "frame_span": frame_span,
        "flight_time_seconds": flight_time,

        "fps": fps,

        "apex_frame": metrics["apex_frame"],
        "apex_y": metrics["apex_y"],

        "total_distance_px": metrics["total_distance"],
        "average_speed_px_per_frame": metrics["average_speed"],
        "maximum_speed_px_per_frame": metrics["maximum_speed"],

        "max_frame_gap": metrics["max_gap"],
        "direction_reversals": metrics["direction_reversals"],

        "x_rmse": metrics["x_rmse"],
        "y_rmse": metrics["y_rmse"],
        "r2_y": metrics["r2_y"],

        "trajectory_candidate": motion["trajectory_candidate"],
        "trajectory_confidence": motion["confidence"],
        "trajectory_reason": motion["reason"],

        "vertical_rise_px": motion.get(
            "vertical_rise_px",
            0.0
        ),

        "vertical_fall_px": motion.get(
            "vertical_fall_px",
            0.0
        ),

        "evidence_contract": {
            "real_observations_only": True,
            "synthetic_points": False,
            "interpolation": False,
            "prediction": False,
            "kalman": False,
            "trajectory_mutation": False,
        },

        "video_created": video_created,
    }

    with open(OUTPUT_JSON, "w") as f:
        json.dump(
            result,
            f,
            indent=2
        )

    # -------------------------------------------------------------------------
    # Report
    # -------------------------------------------------------------------------

    report = []

    report.append("=" * 90)
    report.append("COURTVISION PART B — TRAJECTORY V1")
    report.append("AUTHENTICATED BALL TRACK -> REAL TRAJECTORY")
    report.append("=" * 90)
    report.append("")

    report.append("INPUT")
    report.append("-" * 90)
    report.append(f"Tracking CSV             : {INPUT_CSV}")
    report.append(f"Video                    : {INPUT_VIDEO}")
    report.append(f"FPS                      : {fps:.3f}")
    report.append("")

    report.append("AUTHENTICATED TRACK")
    report.append("-" * 90)
    report.append(f"Track ID                 : {track_id}")
    report.append(f"Real observations        : {len(points)}")
    report.append(f"Start frame              : {points[0]['frame']}")
    report.append(f"End frame                : {points[-1]['frame']}")
    report.append(f"Frame span               : {frame_span}")
    report.append(f"Flight time              : {flight_time:.4f}s")
    report.append("")

    report.append("TRAJECTORY")
    report.append("-" * 90)
    report.append(f"Apex frame               : {metrics['apex_frame']}")
    report.append(f"Apex Y                   : {metrics['apex_y']:.3f}")
    report.append(
        f"Total observed distance  : "
        f"{metrics['total_distance']:.3f}px"
    )
    report.append(
        f"Average speed            : "
        f"{metrics['average_speed']:.3f}px/frame"
    )
    report.append(
        f"Maximum speed            : "
        f"{metrics['maximum_speed']:.3f}px/frame"
    )
    report.append(
        f"Maximum frame gap        : "
        f"{metrics['max_gap']}"
    )
    report.append(
        f"Direction reversals      : "
        f"{metrics['direction_reversals']}"
    )

    if metrics["x_rmse"] is not None:
        report.append(
            f"X RMSE                   : "
            f"{metrics['x_rmse']:.3f}"
        )

    if metrics["y_rmse"] is not None:
        report.append(
            f"Y RMSE                   : "
            f"{metrics['y_rmse']:.3f}"
        )

    if metrics["r2_y"] is not None:
        report.append(
            f"Y R²                     : "
            f"{metrics['r2_y']:.5f}"
        )

    report.append("")

    report.append("MOTION ANALYSIS")
    report.append("-" * 90)
    report.append(
        f"Vertical rise             : "
        f"{motion.get('vertical_rise_px', 0.0):.3f}px"
    )
    report.append(
        f"Vertical fall             : "
        f"{motion.get('vertical_fall_px', 0.0):.3f}px"
    )
    report.append(
        f"Trajectory candidate      : "
        f"{str(motion['trajectory_candidate']).upper()}"
    )
    report.append(
        f"Trajectory confidence     : "
        f"{motion['confidence']:.3f}"
    )
    report.append(
        f"Reason                    : "
        f"{motion['reason']}"
    )
    report.append("")

    report.append("EVIDENCE CONTRACT")
    report.append("-" * 90)
    report.append("Real observations only    : TRUE")
    report.append("Synthetic points          : FALSE")
    report.append("Interpolation             : FALSE")
    report.append("Prediction                : FALSE")
    report.append("Kalman                    : FALSE")
    report.append("Trajectory mutation       : FALSE")
    report.append("")

    report.append("IMPORTANT")
    report.append("-" * 90)
    report.append(
        "This stage creates a trajectory analysis from the "
        "authenticated temporal ball identity."
    )
    report.append(
        "It does NOT decide whether the shot was made or missed."
    )
    report.append(
        "It does NOT create synthetic observations."
    )
    report.append("")

    report.append("OUTPUT FILES")
    report.append("-" * 90)
    report.append(f"CSV                      : {OUTPUT_CSV}")
    report.append(f"JSON                     : {OUTPUT_JSON}")
    report.append(f"REPORT                   : {OUTPUT_REPORT}")
    report.append(f"VIDEO                    : {OUTPUT_VIDEO}")
    report.append("=" * 90)

    with open(OUTPUT_REPORT, "w") as f:
        f.write("\n".join(report))

    # -------------------------------------------------------------------------
    # Console
    # -------------------------------------------------------------------------

    print()
    print("=" * 90)
    print("COURTVISION PART B — TRAJECTORY V1 RESULT")
    print("=" * 90)

    print(f"Track ID                 : {track_id}")
    print(f"Real observations        : {len(points)}")
    print(f"Trajectory               : {points[0]['frame']} -> {points[-1]['frame']}")
    print(f"Flight time              : {flight_time:.4f}s")
    print(f"Apex                     : {metrics['apex_frame']}")
    print(f"Average speed            : {metrics['average_speed']:.3f}px/frame")
    print(f"Maximum speed            : {metrics['maximum_speed']:.3f}px/frame")
    print(f"Maximum frame gap        : {metrics['max_gap']}")
    print(f"Direction reversals      : {metrics['direction_reversals']}")

    if metrics["x_rmse"] is not None:
        print(f"X RMSE                   : {metrics['x_rmse']:.3f}")

    if metrics["y_rmse"] is not None:
        print(f"Y RMSE                   : {metrics['y_rmse']:.3f}")

    if metrics["r2_y"] is not None:
        print(f"Y R²                     : {metrics['r2_y']:.5f}")

    print()
    print(f"Trajectory candidate     : {str(motion['trajectory_candidate']).upper()}")
    print(f"Confidence               : {motion['confidence']:.3f}")
    print(f"Reason                   : {motion['reason']}")

    print()
    print("EVIDENCE CONTRACT")
    print("-" * 90)
    print("Real observations only   : TRUE")
    print("Synthetic points         : FALSE")
    print("Interpolation            : FALSE")
    print("Prediction               : FALSE")
    print("Kalman                   : FALSE")
    print("Trajectory mutation      : FALSE")

    print()
    print("OUTPUT FILES")
    print("-" * 90)
    print(f"CSV                      : {OUTPUT_CSV}")
    print(f"JSON                     : {OUTPUT_JSON}")
    print(f"REPORT                   : {OUTPUT_REPORT}")

    if video_created:
        print(f"VIDEO                    : {OUTPUT_VIDEO}")

    print("=" * 90)
    print()
    print("COURTVISION PART B — TRAJECTORY V1 COMPLETE")


if __name__ == "__main__":
    main()