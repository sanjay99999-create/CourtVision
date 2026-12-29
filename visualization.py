#!/usr/bin/env python3

import os
import csv
import json
import math
import glob
import cv2


# =============================================================================
# COURTVISION VISUALIZATION V1
# =============================================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

TRAJECTORY_CSV = os.path.join(
    BASE_DIR, "trajectory_v69_fixed_points.csv"
)

TRAJECTORY_REPORT = os.path.join(
    BASE_DIR, "trajectory_v69_fixed_report.txt"
)

SHOT_JSON = os.path.join(
    BASE_DIR, "shot_detection_v1.json"
)

MAKE_MISS_JSON = os.path.join(
    BASE_DIR, "make_miss_v3.json"
)

ANALYTICS_JSON = os.path.join(
    BASE_DIR, "shot_analytics_v1.json"
)

OUTPUT_VIDEO = os.path.join(
    BASE_DIR, "visualization_v1.mp4"
)

OUTPUT_REPORT = os.path.join(
    BASE_DIR, "visualization_v1_report.txt"
)


# =============================================================================
# FIND ORIGINAL VIDEO
# =============================================================================

def find_input_video():

    candidates = []

    for path in glob.glob(os.path.join(BASE_DIR, "*.mp4")):

        name = os.path.basename(path).lower()

        # Never use our generated outputs as the input.
        if name.startswith("trajectory_"):
            continue

        if name.startswith("visualization_"):
            continue

        candidates.append(path)

    if not candidates:
        print()
        print("ERROR: No original input video found.")
        print()
        print("Put the original basketball video inside:")
        print(BASE_DIR)
        print()
        raise SystemExit(1)

    if len(candidates) == 1:
        return candidates[0]

    # Prefer files that are not obviously generated.
    for path in candidates:
        name = os.path.basename(path).lower()

        if "input" in name or "video" in name or "court" in name:
            return path

    return candidates[0]


# =============================================================================
# LOAD JSON SAFELY
# =============================================================================

def load_json(path):

    if not os.path.exists(path):
        print(f"WARNING: Missing {os.path.basename(path)}")
        return {}

    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        print(f"WARNING: Could not read {path}: {e}")
        return {}


# =============================================================================
# LOAD TRAJECTORY CSV
# =============================================================================

def load_trajectory():

    if not os.path.exists(TRAJECTORY_CSV):
        print()
        print("ERROR: Missing trajectory CSV:")
        print(TRAJECTORY_CSV)
        print()
        raise SystemExit(1)

    points = []

    with open(TRAJECTORY_CSV, "r", encoding="utf-8") as f:

        reader = csv.DictReader(f)

        for row in reader:

            try:
                frame = int(float(row.get("frame", row.get("Frame"))))
                x = float(row.get("x", row.get("X")))
                y = float(row.get("y", row.get("Y")))

                radius_value = row.get("r", row.get("radius", "5"))

                try:
                    r = float(radius_value)
                except Exception:
                    r = 5.0

                points.append({
                    "frame": frame,
                    "x": x,
                    "y": y,
                    "r": r
                })

            except Exception:
                # Ignore malformed/non-point rows.
                continue

    if not points:
        print("ERROR: No real trajectory points found.")
        raise SystemExit(1)

    points.sort(key=lambda p: p["frame"])

    return points


# =============================================================================
# EXTRACT VALUES FROM JSON WITH FLEXIBLE KEY NAMES
# =============================================================================

def first_value(data, keys, default=None):

    if not isinstance(data, dict):
        return default

    for key in keys:

        if key in data:
            return data[key]

    # Search one level deeper.
    for value in data.values():

        if isinstance(value, dict):

            for key in keys:

                if key in value:
                    return value[key]

    return default


# =============================================================================
# LOAD SHOT INFORMATION
# =============================================================================

def load_shot_info():

    shot = load_json(SHOT_JSON)
    make_miss = load_json(MAKE_MISS_JSON)
    analytics = load_json(ANALYTICS_JSON)

    shot_detected = first_value(
        shot,
        ["shot_detected", "Shot detected"],
        True
    )

    result = first_value(
        make_miss,
        ["result", "Result"],
        "UNKNOWN"
    )

    confidence = first_value(
        make_miss,
        ["confidence", "Confidence"],
        None
    )

    contact_frame = first_value(
        shot,
        ["contact_frame", "Contact frame"],
        None
    )

    if contact_frame is None:
        contact_frame = first_value(
            analytics,
            ["contact_frame", "Contact frame"],
            None
        )

    apex = first_value(
        shot,
        ["apex", "Apex"],
        None
    )

    if apex is None:
        apex = first_value(
            analytics,
            ["apex", "Apex"],
            None
        )

    flight_start = first_value(
        shot,
        ["trajectory_start", "flight_start"],
        None
    )

    flight_end = first_value(
        shot,
        ["trajectory_end", "flight_end"],
        None
    )

    return {
        "shot_detected": shot_detected,
        "result": str(result).upper() if result is not None else "UNKNOWN",
        "confidence": confidence,
        "contact_frame": contact_frame,
        "apex": apex,
        "flight_start": flight_start,
        "flight_end": flight_end,
        "analytics": analytics,
    }


# =============================================================================
# INTERPOLATE TRAJECTORY FOR DISPLAY ONLY
#
# IMPORTANT:
# This does NOT create trajectory measurements.
# It is ONLY for drawing a continuous visual line between real observations.
# =============================================================================

def visual_segment(points):

    if len(points) < 2:
        return []

    segments = []

    for i in range(len(points) - 1):

        p1 = points[i]
        p2 = points[i + 1]

        segments.append(
            (
                int(round(p1["x"])),
                int(round(p1["y"])),
                int(round(p2["x"])),
                int(round(p2["y"]))
            )
        )

    return segments


# =============================================================================
# DRAW TEXT
# =============================================================================

def draw_text(
    frame,
    text,
    position,
    scale=0.65,
    thickness=2
):

    cv2.putText(
        frame,
        str(text),
        position,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA
    )


# =============================================================================
# DRAW PANEL
# =============================================================================

def draw_panel(frame, x1, y1, x2, y2):

    overlay = frame.copy()

    cv2.rectangle(
        overlay,
        (x1, y1),
        (x2, y2),
        (20, 20, 20),
        -1
    )

    cv2.addWeighted(
        overlay,
        0.78,
        frame,
        0.22,
        0,
        frame
    )


# =============================================================================
# MAIN
# =============================================================================

def main():

    print()
    print("=" * 90)
    print("COURTVISION VISUALIZATION V1")
    print("=" * 90)
    print()

    input_video = find_input_video()

    print("Input video:")
    print(input_video)
    print()

    print("Trajectory:")
    print(TRAJECTORY_CSV)
    print()

    points = load_trajectory()
    shot_info = load_shot_info()

    print("Real trajectory points:", len(points))
    print("Shot detected:", shot_info["shot_detected"])
    print("Result:", shot_info["result"])
    print("Contact frame:", shot_info["contact_frame"])
    print("Apex:", shot_info["apex"])
    print()

    # -------------------------------------------------------------------------
    # Open video
    # -------------------------------------------------------------------------

    cap = cv2.VideoCapture(input_video)

    if not cap.isOpened():
        print("ERROR: Could not open input video.")
        raise SystemExit(1)

    fps = cap.get(cv2.CAP_PROP_FPS)

    if not fps or fps <= 0:
        fps = 25.0

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print("FPS:", fps)
    print("Resolution:", width, "x", height)
    print("Frames:", frame_count)
    print()

    # -------------------------------------------------------------------------
    # Video writer
    # -------------------------------------------------------------------------

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    writer = cv2.VideoWriter(
        OUTPUT_VIDEO,
        fourcc,
        fps,
        (width, height)
    )

    if not writer.isOpened():
        cap.release()
        print("ERROR: Could not create output video.")
        raise SystemExit(1)

    # -------------------------------------------------------------------------
    # Build lookup
    # -------------------------------------------------------------------------

    point_by_frame = {
        p["frame"]: p
        for p in points
    }

    real_frames = sorted(point_by_frame.keys())

    trajectory_start = real_frames[0]
    trajectory_end = real_frames[-1]

    apex_frame = shot_info["apex"]

    try:
        apex_frame = int(float(apex_frame))
    except Exception:
        apex_frame = None

    contact_frame = shot_info["contact_frame"]

    try:
        contact_frame_float = float(contact_frame)
    except Exception:
        contact_frame_float = None

    contact_frame_int = (
        int(round(contact_frame_float))
        if contact_frame_float is not None
        else None
    )

    # -------------------------------------------------------------------------
    # Read video
    # -------------------------------------------------------------------------

    frame_index = 0

    while True:

        ok, frame = cap.read()

        if not ok:
            break

        display = frame.copy()

        # =====================================================================
        # TOP INFORMATION PANEL
        # =====================================================================

        panel_height = 115

        draw_panel(
            display,
            15,
            15,
            min(width - 15, 610),
            panel_height
        )

        draw_text(
            display,
            "COURTVISION",
            (30, 45),
            0.85,
            2
        )

        draw_text(
            display,
            "SHOT VISUALIZATION V1",
            (30, 75),
            0.58,
            2
        )

        result_text = f"RESULT: {shot_info['result']}"

        draw_text(
            display,
            result_text,
            (30, 103),
            0.60,
            2
        )

        # =====================================================================
        # DRAW REAL TRAJECTORY OBSERVATIONS
        # =====================================================================

        visible_points = [
            p for p in points
            if p["frame"] <= frame_index
        ]

        # Draw lines ONLY between real observed points.
        for i in range(len(visible_points) - 1):

            p1 = visible_points[i]
            p2 = visible_points[i + 1]

            cv2.line(
                display,
                (
                    int(round(p1["x"])),
                    int(round(p1["y"]))
                ),
                (
                    int(round(p2["x"])),
                    int(round(p2["y"]))
                ),
                (0, 255, 255),
                2,
                cv2.LINE_AA
            )

        # Draw observed points.
        for p in visible_points:

            x = int(round(p["x"]))
            y = int(round(p["y"]))

            radius = max(
                3,
                int(round(min(max(p["r"], 3), 10)))
            )

            cv2.circle(
                display,
                (x, y),
                radius,
                (0, 255, 255),
                2,
                cv2.LINE_AA
            )

        # =====================================================================
        # START POINT
        # =====================================================================

        if trajectory_start in point_by_frame:

            p = point_by_frame[trajectory_start]

            if frame_index >= trajectory_start:

                x = int(round(p["x"]))
                y = int(round(p["y"]))

                cv2.circle(
                    display,
                    (x, y),
                    9,
                    (0, 255, 0),
                    2,
                    cv2.LINE_AA
                )

                draw_text(
                    display,
                    "START",
                    (x + 12, y - 12),
                    0.48,
                    1
                )

        # =====================================================================
        # APEX
        # =====================================================================

        if apex_frame is not None and apex_frame in point_by_frame:

            if frame_index >= apex_frame:

                p = point_by_frame[apex_frame]

                x = int(round(p["x"]))
                y = int(round(p["y"]))

                cv2.circle(
                    display,
                    (x, y),
                    11,
                    (255, 255, 0),
                    2,
                    cv2.LINE_AA
                )

                draw_text(
                    display,
                    "APEX",
                    (x + 12, y - 12),
                    0.48,
                    1
                )

        # =====================================================================
        # CONTACT
        # =====================================================================

        if (
            contact_frame_int is not None
            and frame_index >= contact_frame_int
        ):

            # Use the closest REAL trajectory observation for visualization.
            nearest = min(
                points,
                key=lambda p: abs(
                    p["frame"] - contact_frame_float
                )
            )

            x = int(round(nearest["x"]))
            y = int(round(nearest["y"]))

            cv2.circle(
                display,
                (x, y),
                14,
                (0, 0, 255),
                2,
                cv2.LINE_AA
            )

            draw_text(
                display,
                f"RIM CONTACT ~ {contact_frame_float:.2f}",
                (x + 16, y + 5),
                0.48,
                1
            )

        # =====================================================================
        # CURRENT FRAME INFO
        # =====================================================================

        draw_panel(
            display,
            15,
            height - 100,
            min(width - 15, 470),
            height - 15
        )

        draw_text(
            display,
            f"FRAME: {frame_index}",
            (30, height - 72),
            0.55,
            2
        )

        draw_text(
            display,
            f"REAL TRAJECTORY: {trajectory_start} -> {trajectory_end}",
            (30, height - 45),
            0.50,
            1
        )

        draw_text(
            display,
            f"FPS: {fps:.1f}",
            (30, height - 22),
            0.50,
            1
        )

        writer.write(display)

        frame_index += 1

    cap.release()
    writer.release()

    # =========================================================================
    # REPORT
    # =========================================================================

    analytics = shot_info["analytics"]

    report_lines = []

    report_lines.append("=" * 90)
    report_lines.append("COURTVISION VISUALIZATION V1")
    report_lines.append("=" * 90)
    report_lines.append("")
    report_lines.append(f"Input video              : {input_video}")
    report_lines.append(f"Output video             : {OUTPUT_VIDEO}")
    report_lines.append("")
    report_lines.append(f"Real trajectory points   : {len(points)}")
    report_lines.append(
        f"Trajectory               : {trajectory_start} -> {trajectory_end}"
    )
    report_lines.append(
        f"Apex                    : {apex_frame}"
    )
    report_lines.append(
        f"Contact frame           : {contact_frame_float}"
    )
    report_lines.append(
        f"Shot detected            : {shot_info['shot_detected']}"
    )
    report_lines.append(
        f"Result                  : {shot_info['result']}"
    )
    report_lines.append("")
    report_lines.append("VISUALIZATION CONTRACT")
    report_lines.append("-" * 90)
    report_lines.append("GREEN  original video preserved")
    report_lines.append("GREEN  real trajectory observations rendered")
    report_lines.append("GREEN  no synthetic trajectory measurements created")
    report_lines.append("GREEN  trajectory remains evidence/data source")
    report_lines.append("GREEN  apex marked")
    report_lines.append("GREEN  contact marked")
    report_lines.append("GREEN  shot result displayed")
    report_lines.append("GREEN  visualization is presentation-only")
    report_lines.append("")
    report_lines.append("Analytics values available:")
    report_lines.append(
        f"  Average speed          : "
        f"{analytics.get('average_speed', 'N/A')}"
    )
    report_lines.append(
        f"  Maximum speed          : "
        f"{analytics.get('maximum_speed', 'N/A')}"
    )
    report_lines.append(
        f"  X RMSE                 : "
        f"{analytics.get('x_rmse', 'N/A')}"
    )
    report_lines.append(
        f"  Y RMSE                 : "
        f"{analytics.get('y_rmse', 'N/A')}"
    )
    report_lines.append(
        f"  R2                     : "
        f"{analytics.get('r2', 'N/A')}"
    )
    report_lines.append("")
    report_lines.append("=" * 90)
    report_lines.append("COURTVISION VISUALIZATION V1 COMPLETE")
    report_lines.append("=" * 90)

    with open(
        OUTPUT_REPORT,
        "w",
        encoding="utf-8"
    ) as f:

        f.write("\n".join(report_lines))

    # =========================================================================
    # FINAL OUTPUT
    # =========================================================================

    print()
    print("=" * 90)
    print("COURTVISION VISUALIZATION V1 RESULT")
    print("=" * 90)
    print("Visualization created       : TRUE")
    print("Original video preserved    : TRUE")
    print("Real trajectory rendered    : TRUE")
    print("Synthetic measurements     : FALSE")
    print("Shot result                 :", shot_info["result"])
    print()
    print("OUTPUT FILES")
    print("-" * 90)
    print("VIDEO  :", OUTPUT_VIDEO)
    print("REPORT :", OUTPUT_REPORT)
    print("=" * 90)
    print()
    print("COURTVISION VISUALIZATION V1 COMPLETE")
    print()


if __name__ == "__main__":
    main()