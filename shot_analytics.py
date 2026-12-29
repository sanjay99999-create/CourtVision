#!/usr/bin/env python3

import json
import math
from pathlib import Path


# ============================================================
# COURTVISION SHOT ANALYTICS V1
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

POINTS_FILE = BASE_DIR / "trajectory_v69_fixed_points.csv"
TRAJECTORY_REPORT = BASE_DIR / "trajectory_v69_fixed_report.txt"
MAKE_MISS_FILE = BASE_DIR / "make_miss_v3.json"
SHOT_DETECTION_FILE = BASE_DIR / "shot_detection_v1.json"

OUTPUT_JSON = BASE_DIR / "shot_analytics_v1.json"
OUTPUT_REPORT = BASE_DIR / "shot_analytics_v1_report.txt"


# ============================================================
# HELPERS
# ============================================================

def load_json(path):
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")

    with open(path, "r") as f:
        return json.load(f)


def read_text(path):
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")

    return path.read_text(errors="replace")


def extract_float(text, label, default=None):
    import re

    pattern = rf"{label}\s*:\s*(-?\d+(?:\.\d+)?)"

    match = re.search(pattern, text)

    if not match:
        return default

    return float(match.group(1))


def extract_int(text, label, default=None):
    value = extract_float(text, label, default)

    if value is None:
        return None

    return int(value)


# ============================================================
# CSV
# ============================================================

def load_points():

    if not POINTS_FILE.exists():
        raise FileNotFoundError(
            f"Trajectory CSV not found:\n{POINTS_FILE}"
        )

    points = []

    with open(POINTS_FILE, "r") as f:

        header = f.readline().strip().split(",")

        for line in f:

            if not line.strip():
                continue

            values = line.strip().split(",")

            if len(values) < len(header):
                continue

            row = dict(zip(header, values))

            try:

                frame = int(
                    float(
                        row.get("frame", 0)
                    )
                )

                x = float(
                    row.get("x", 0)
                )

                y = float(
                    row.get("y", 0)
                )

                points.append({
                    "frame": frame,
                    "x": x,
                    "y": y,
                })

            except (ValueError, TypeError):
                continue

    return points


# ============================================================
# DISTANCE
# ============================================================

def distance(a, b):

    return math.hypot(
        b["x"] - a["x"],
        b["y"] - a["y"]
    )


# ============================================================
# VELOCITY
# ============================================================

def calculate_velocity(points, fps):

    if len(points) < 2:
        return []

    velocities = []

    for a, b in zip(points, points[1:]):

        frame_delta = b["frame"] - a["frame"]

        if frame_delta <= 0:
            continue

        pixel_distance = distance(a, b)

        time_delta = frame_delta / fps

        velocity = pixel_distance / time_delta

        velocities.append({
            "from_frame": a["frame"],
            "to_frame": b["frame"],
            "pixels_per_second": velocity,
            "pixels_per_frame":
                pixel_distance / frame_delta,
        })

    return velocities


# ============================================================
# TRAJECTORY METRICS
# ============================================================

def calculate_metrics(points, fps):

    if not points:
        raise ValueError("No trajectory points found.")

    first = points[0]
    last = points[-1]

    start_frame = first["frame"]
    end_frame = last["frame"]

    flight_frames = end_frame - start_frame

    flight_time = flight_frames / fps

    horizontal_displacement = last["x"] - first["x"]

    vertical_displacement = last["y"] - first["y"]

    path_length = 0.0

    for a, b in zip(points, points[1:]):
        path_length += distance(a, b)

    velocities = calculate_velocity(
        points,
        fps
    )

    if velocities:

        speeds = [
            v["pixels_per_frame"]
            for v in velocities
        ]

        average_speed = sum(speeds) / len(speeds)

        max_speed = max(speeds)

    else:

        average_speed = 0.0
        max_speed = 0.0

    return {
        "trajectory_start_frame": start_frame,
        "trajectory_end_frame": end_frame,

        "flight_frames": flight_frames,

        "flight_time_seconds":
            round(flight_time, 4),

        "horizontal_displacement_px":
            round(horizontal_displacement, 3),

        "vertical_displacement_px":
            round(vertical_displacement, 3),

        "trajectory_path_length_px":
            round(path_length, 3),

        "average_speed_px_per_frame":
            round(average_speed, 3),

        "maximum_speed_px_per_frame":
            round(max_speed, 3),

        "point_count": len(points),
    }


# ============================================================
# MAIN
# ============================================================

def main():

    print()
    print("=" * 90)
    print("COURTVISION SHOT ANALYTICS V1")
    print("=" * 90)
    print()

    print("Loading CourtVision outputs...")
    print()

    # --------------------------------------------------------
    # Load files
    # --------------------------------------------------------

    points = load_points()

    trajectory_text = read_text(
        TRAJECTORY_REPORT
    )

    shot_detection = load_json(
        SHOT_DETECTION_FILE
    )

    make_miss = load_json(
        MAKE_MISS_FILE
    )

    # --------------------------------------------------------
    # Core constants from current CourtVision run
    # --------------------------------------------------------

    fps = 25.0

    trajectory_start = extract_int(
        trajectory_text,
        "Flight",
        points[0]["frame"]
    )

    trajectory_end = points[-1]["frame"]

    apex = extract_int(
        trajectory_text,
        "Apex",
        None
    )

    contact_frame = extract_float(
        trajectory_text,
        "Contact frame estimate",
        None
    )

    rmse_y = extract_float(
        trajectory_text,
        "Y RMSE",
        None
    )

    rmse_x = extract_float(
        trajectory_text,
        "X RMSE",
        None
    )

    r2 = extract_float(
        trajectory_text,
        "R2",
        None
    )

    # --------------------------------------------------------
    # Metrics
    # --------------------------------------------------------

    metrics = calculate_metrics(
        points,
        fps
    )

    # --------------------------------------------------------
    # Timing
    # --------------------------------------------------------

    if apex is not None:

        apex_time = (
            apex - trajectory_start
        ) / fps

    else:

        apex_time = None

    if contact_frame is not None:

        contact_time = (
            contact_frame - trajectory_start
        ) / fps

    else:

        contact_time = None

    # --------------------------------------------------------
    # Analytics object
    # --------------------------------------------------------

    analytics = {

        "version": "SHOT_ANALYTICS_V1",

        "source": {

            "trajectory_points":
                str(POINTS_FILE),

            "trajectory_report":
                str(TRAJECTORY_REPORT),

            "shot_detection":
                str(SHOT_DETECTION_FILE),

            "make_miss":
                str(MAKE_MISS_FILE),
        },

        "shot": {

            "detected":
                shot_detection.get(
                    "shot_detected",
                    True
                ),

            "result":
                make_miss.get(
                    "make_miss",
                    {}
                ).get(
                    "result",
                    "UNKNOWN"
                ),

            "result_confidence":
                make_miss.get(
                    "make_miss",
                    {}
                ).get(
                    "confidence",
                    0.0
                ),
        },

        "trajectory": {

            **metrics,

            "apex_frame":
                apex,

            "apex_time_seconds":
                (
                    round(apex_time, 4)
                    if apex_time is not None
                    else None
                ),

            "contact_frame":
                contact_frame,

            "contact_time_seconds":
                (
                    round(contact_time, 4)
                    if contact_time is not None
                    else None
                ),

            "x_rmse_px":
                rmse_x,

            "y_rmse_px":
                rmse_y,

            "r2":
                r2,
        },

        "contact": {

            "established":
                "RIM_CONTACT_ESTABLISHED"
                in trajectory_text
                or
                "Final status: ESTABLISHED"
                in trajectory_text,

            "frame":
                contact_frame,

            "confidence":
                extract_float(
                    trajectory_text,
                    "Decision score",
                    0.0
                ),
        },

        "post_contact": {

            "identity_authenticated":
                make_miss.get(
                    "post_contact",
                    {}
                ).get(
                    "identity_authenticated",
                    False
                ),

            "observations":
                make_miss.get(
                    "post_contact",
                    {}
                ).get(
                    "post_observations",
                    0
                ),

            "authentication_score":
                make_miss.get(
                    "post_contact",
                    {}
                ).get(
                    "authentication_score",
                    0.0
                ),
        },

    }

    # --------------------------------------------------------
    # Overall confidence
    # --------------------------------------------------------

    result_confidence = analytics["shot"]["result_confidence"]

    contact_confidence = analytics["contact"]["confidence"]

    identity_confidence = analytics[
        "post_contact"
    ]["authentication_score"]

    overall_confidence = (
        0.40 * float(result_confidence)
        + 0.35 * float(contact_confidence)
        + 0.25 * float(identity_confidence)
    )

    analytics["overall_confidence"] = round(
        overall_confidence,
        3
    )

    # --------------------------------------------------------
    # Save JSON
    # --------------------------------------------------------

    with open(OUTPUT_JSON, "w") as f:

        json.dump(
            analytics,
            f,
            indent=2
        )

    # --------------------------------------------------------
    # Save report
    # --------------------------------------------------------

    report = []

    report.append("=" * 90)
    report.append("COURTVISION SHOT ANALYTICS V1")
    report.append("=" * 90)
    report.append("")

    report.append("SHOT")
    report.append("-" * 90)

    report.append(
        f"Shot detected          : "
        f"{analytics['shot']['detected']}"
    )

    report.append(
        f"Result                 : "
        f"{analytics['shot']['result']}"
    )

    report.append(
        f"Result confidence      : "
        f"{analytics['shot']['result_confidence']:.3f}"
    )

    report.append("")

    report.append("TRAJECTORY")
    report.append("-" * 90)

    report.append(
        f"Start frame            : "
        f"{metrics['trajectory_start_frame']}"
    )

    report.append(
        f"End frame              : "
        f"{metrics['trajectory_end_frame']}"
    )

    report.append(
        f"Flight frames          : "
        f"{metrics['flight_frames']}"
    )

    report.append(
        f"Flight time            : "
        f"{metrics['flight_time_seconds']:.4f} s"
    )

    report.append(
        f"Apex frame             : "
        f"{apex}"
    )

    report.append(
        f"Apex time              : "
        f"{apex_time:.4f} s"
        if apex_time is not None
        else "Apex time              : UNKNOWN"
    )

    report.append(
        f"Contact frame          : "
        f"{contact_frame}"
    )

    report.append(
        f"Contact time           : "
        f"{contact_time:.4f} s"
        if contact_time is not None
        else "Contact time           : UNKNOWN"
    )

    report.append("")

    report.append("MOVEMENT")
    report.append("-" * 90)

    report.append(
        f"Horizontal displacement: "
        f"{metrics['horizontal_displacement_px']:.3f}px"
    )

    report.append(
        f"Vertical displacement  : "
        f"{metrics['vertical_displacement_px']:.3f}px"
    )

    report.append(
        f"Path length            : "
        f"{metrics['trajectory_path_length_px']:.3f}px"
    )

    report.append(
        f"Average speed          : "
        f"{metrics['average_speed_px_per_frame']:.3f}px/frame"
    )

    report.append(
        f"Maximum speed          : "
        f"{metrics['maximum_speed_px_per_frame']:.3f}px/frame"
    )

    report.append("")

    report.append("TRAJECTORY QUALITY")
    report.append("-" * 90)

    report.append(
        f"X RMSE                 : "
        f"{rmse_x}"
    )

    report.append(
        f"Y RMSE                 : "
        f"{rmse_y}"
    )

    report.append(
        f"R²                     : "
        f"{r2}"
    )

    report.append("")

    report.append("CONTACT")
    report.append("-" * 90)

    report.append(
        f"Rim contact            : "
        f"{analytics['contact']['established']}"
    )

    report.append(
        f"Contact confidence     : "
        f"{contact_confidence:.3f}"
    )

    report.append("")

    report.append("POST-CONTACT")
    report.append("-" * 90)

    report.append(
        f"Identity authenticated : "
        f"{analytics['post_contact']['identity_authenticated']}"
    )

    report.append(
        f"Observations           : "
        f"{analytics['post_contact']['observations']}"
    )

    report.append(
        f"Authentication score   : "
        f"{identity_confidence:.3f}"
    )

    report.append("")

    report.append("OVERALL")
    report.append("-" * 90)

    report.append(
        f"Overall confidence     : "
        f"{analytics['overall_confidence']:.3f}"
    )

    report.append("")

    report.append("=" * 90)
    report.append("COURTVISION SHOT ANALYTICS V1 COMPLETE")
    report.append("=" * 90)

    OUTPUT_REPORT.write_text(
        "\n".join(report)
    )

    # --------------------------------------------------------
    # Terminal
    # --------------------------------------------------------

    print("=" * 90)
    print("COURTVISION SHOT ANALYTICS V1 RESULT")
    print("=" * 90)

    print(
        f"Shot detected          : "
        f"{analytics['shot']['detected']}"
    )

    print(
        f"Result                 : "
        f"{analytics['shot']['result']}"
    )

    print(
        f"Flight                 : "
        f"{metrics['trajectory_start_frame']} "
        f"-> "
        f"{metrics['trajectory_end_frame']}"
    )

    print(
        f"Flight time            : "
        f"{metrics['flight_time_seconds']:.4f}s"
    )

    print(
        f"Apex                   : "
        f"{apex}"
    )

    print(
        f"Contact frame          : "
        f"{contact_frame}"
    )

    print(
        f"Average speed          : "
        f"{metrics['average_speed_px_per_frame']:.3f}px/frame"
    )

    print(
        f"Maximum speed          : "
        f"{metrics['maximum_speed_px_per_frame']:.3f}px/frame"
    )

    print(
        f"X RMSE                 : "
        f"{rmse_x}"
    )

    print(
        f"Y RMSE                 : "
        f"{rmse_y}"
    )

    print(
        f"R²                     : "
        f"{r2}"
    )

    print(
        f"Post identity          : "
        f"{analytics['post_contact']['identity_authenticated']}"
    )

    print(
        f"Overall confidence     : "
        f"{analytics['overall_confidence']:.3f}"
    )

    print()
    print("OUTPUT FILES")
    print("-" * 90)
    print(f"JSON   : {OUTPUT_JSON}")
    print(f"REPORT : {OUTPUT_REPORT}")
    print("=" * 90)

    print()
    print("SHOT ANALYTICS V1 COMPLETE")
    print()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())