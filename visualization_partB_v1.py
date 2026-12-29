import os
import csv
import json
import cv2


# ==============================================================================
# COURTVISION PART B — VISUALIZATION V1
#
# Purpose:
#   Visualize the already-authenticated shot trajectory and analytics on the
#   ORIGINAL NBA broadcast video.
#
# Inputs:
#   basketball_partB.mp4
#   trajectory_partB_v1.csv
#   shot_detection_partB_v2.json
#   make_miss_partB_v2.json
#   shot_analytics_partB_v1.json
#
# Outputs:
#   visualization_partB_v1.mp4
#   visualization_partB_v1_report.txt
#
# IMPORTANT:
#   - Does NOT perform detection
#   - Does NOT perform tracking
#   - Does NOT modify trajectory
#   - Does NOT create synthetic points
#   - Does NOT interpolate
#   - Does NOT predict
#   - Does NOT change Make/Miss
#   - Visualization only
# ==============================================================================


BASE_DIR = os.path.dirname(os.path.abspath(__file__))

VIDEO_PATH = os.path.join(
    BASE_DIR,
    "basketball_partB.mp4"
)

TRAJECTORY_CSV = os.path.join(
    BASE_DIR,
    "trajectory_partB_v1.csv"
)

SHOT_JSON = os.path.join(
    BASE_DIR,
    "shot_detection_partB_v2.json"
)

MAKE_MISS_JSON = os.path.join(
    BASE_DIR,
    "make_miss_partB_v2.json"
)

ANALYTICS_JSON = os.path.join(
    BASE_DIR,
    "shot_analytics_partB_v1.json"
)

OUTPUT_VIDEO = os.path.join(
    BASE_DIR,
    "visualization_partB_v1.mp4"
)

OUTPUT_REPORT = os.path.join(
    BASE_DIR,
    "visualization_partB_v1_report.txt"
)


# ==============================================================================
# HELPERS
# ==============================================================================

def safe_float(value, default=0.0):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def safe_int(value, default=0):
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def truthy(value):
    return str(value).strip().upper() in {
        "TRUE",
        "1",
        "YES",
        "Y"
    }


def load_json(path):

    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Required JSON not found:\n{path}"
        )

    with open(path, "r") as f:
        return json.load(f)


# ==============================================================================
# LOAD REAL TRAJECTORY
# ==============================================================================

def load_trajectory(path):

    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Trajectory CSV not found:\n{path}"
        )

    points = []

    with open(path, "r", newline="") as f:

        reader = csv.DictReader(f)

        for row in reader:

            if "real_observation" in row:

                if not truthy(
                    row.get("real_observation")
                ):
                    continue

            try:

                frame = safe_int(
                    row.get("frame")
                )

                x = safe_float(
                    row.get("x")
                )

                y = safe_float(
                    row.get("y")
                )

                radius = safe_float(
                    row.get("radius"),
                    5.0
                )

                points.append({
                    "frame": frame,
                    "x": x,
                    "y": y,
                    "radius": radius
                })

            except Exception:
                continue

    points.sort(
        key=lambda p: p["frame"]
    )

    # Prevent duplicate frame visualization.
    unique = []
    seen = set()

    for p in points:

        if p["frame"] in seen:
            continue

        seen.add(
            p["frame"]
        )

        unique.append(p)

    return unique


# ==============================================================================
# DRAW TEXT
# ==============================================================================

def draw_text(
    frame,
    text,
    position,
    scale=0.6,
    thickness=2
):

    x, y = position

    # Dark outline for readability.
    cv2.putText(
        frame,
        text,
        (x, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        (0, 0, 0),
        thickness + 2,
        cv2.LINE_AA
    )

    cv2.putText(
        frame,
        text,
        (x, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA
    )


# ==============================================================================
# MAIN
# ==============================================================================

def main():

    print("=" * 90)
    print("COURTVISION PART B — VISUALIZATION V1")
    print("FINAL VISUALIZATION STAGE")
    print("=" * 90)

    print()

    # --------------------------------------------------------------------------
    # LOAD
    # --------------------------------------------------------------------------

    points = load_trajectory(
        TRAJECTORY_CSV
    )

    shot = load_json(
        SHOT_JSON
    )

    make_miss = load_json(
        MAKE_MISS_JSON
    )

    analytics = load_json(
        ANALYTICS_JSON
    )

    if not points:
        raise RuntimeError(
            "No real trajectory observations found."
        )

    # --------------------------------------------------------------------------
    # OPEN VIDEO
    # --------------------------------------------------------------------------

    cap = cv2.VideoCapture(
        VIDEO_PATH
    )

    if not cap.isOpened():
        raise RuntimeError(
            f"Could not open video:\n{VIDEO_PATH}"
        )

    fps = cap.get(
        cv2.CAP_PROP_FPS
    )

    width = int(
        cap.get(
            cv2.CAP_PROP_FRAME_WIDTH
        )
    )

    height = int(
        cap.get(
            cv2.CAP_PROP_FRAME_HEIGHT
        )
    )

    total_frames = int(
        cap.get(
            cv2.CAP_PROP_FRAME_COUNT
        )
    )

    # --------------------------------------------------------------------------
    # SHOT RANGE
    # --------------------------------------------------------------------------

    start_frame = points[0]["frame"]
    end_frame = points[-1]["frame"]

    apex_frame = safe_int(
        analytics.get(
            "analytics",
            {}
        ).get(
            "apex_frame",
            shot.get("apex_frame", 0)
        )
    )

    # Give a little context before the shot.
    context_before = 60

    # Show a short amount after authenticated trajectory.
    context_after = 60

    render_start = max(
        0,
        start_frame - context_before
    )

    render_end = min(
        total_frames - 1,
        end_frame + context_after
    )

    # --------------------------------------------------------------------------
    # VIDEO WRITER
    # --------------------------------------------------------------------------

    fourcc = cv2.VideoWriter_fourcc(
        *"mp4v"
    )

    out = cv2.VideoWriter(
        OUTPUT_VIDEO,
        fourcc,
        fps,
        (width, height)
    )

    if not out.isOpened():
        cap.release()

        raise RuntimeError(
            f"Could not create output video:\n{OUTPUT_VIDEO}"
        )

    # --------------------------------------------------------------------------
    # FRAME LOOKUP
    # --------------------------------------------------------------------------

    point_map = {
        p["frame"]: p
        for p in points
    }

    trajectory_frames = sorted(
        point_map.keys()
    )

    # --------------------------------------------------------------------------
    # RENDER
    # --------------------------------------------------------------------------

    cap.set(
        cv2.CAP_PROP_POS_FRAMES,
        render_start
    )

    frames_written = 0

    for frame_number in range(
        render_start,
        render_end + 1
    ):

        ok, frame = cap.read()

        if not ok:
            break

        # ----------------------------------------------------------------------
        # DRAW TRAJECTORY HISTORY
        #
        # Only REAL observations are drawn.
        # ----------------------------------------------------------------------

        visible_points = [
            p for p in points
            if p["frame"] <= frame_number
        ]

        # Draw connecting lines between consecutive REAL observations.
        for a, b in zip(
            visible_points[:-1],
            visible_points[1:]
        ):

            # Don't visually bridge huge gaps.
            frame_gap = (
                b["frame"] - a["frame"]
            )

            if frame_gap > 5:
                continue

            cv2.line(
                frame,
                (
                    int(round(a["x"])),
                    int(round(a["y"]))
                ),
                (
                    int(round(b["x"])),
                    int(round(b["y"]))
                ),
                (0, 255, 0),
                2,
                cv2.LINE_AA
            )

        # ----------------------------------------------------------------------
        # DRAW CURRENT REAL BALL OBSERVATION
        # ----------------------------------------------------------------------

        if frame_number in point_map:

            p = point_map[
                frame_number
            ]

            x = int(
                round(p["x"])
            )

            y = int(
                round(p["y"])
            )

            radius = max(
                4,
                int(round(p["radius"]))
            )

            cv2.circle(
                frame,
                (x, y),
                radius + 4,
                (0, 255, 255),
                2,
                cv2.LINE_AA
            )

            cv2.circle(
                frame,
                (x, y),
                3,
                (0, 255, 255),
                -1,
                cv2.LINE_AA
            )

            draw_text(
                frame,
                "REAL BALL",
                (x + 12, y - 12),
                scale=0.5,
                thickness=1
            )

        # ----------------------------------------------------------------------
        # APEX MARKER
        # ----------------------------------------------------------------------

        if frame_number == apex_frame:

            apex_point = None

            for p in points:

                if p["frame"] == apex_frame:

                    apex_point = p
                    break

            if apex_point is not None:

                ax = int(
                    round(apex_point["x"])
                )

                ay = int(
                    round(apex_point["y"])
                )

                cv2.drawMarker(
                    frame,
                    (ax, ay),
                    (255, 255, 0),
                    cv2.MARKER_CROSS,
                    30,
                    3
                )

                draw_text(
                    frame,
                    "APEX",
                    (ax + 15, ay + 25),
                    scale=0.6,
                    thickness=2
                )

        # ----------------------------------------------------------------------
        # SHOT START / END MARKERS
        # ----------------------------------------------------------------------

        if frame_number == start_frame:

            p = point_map.get(
                start_frame
            )

            if p is not None:

                sx = int(
                    round(p["x"])
                )

                sy = int(
                    round(p["y"])
                )

                cv2.drawMarker(
                    frame,
                    (sx, sy),
                    (255, 255, 255),
                    cv2.MARKER_TILTED_CROSS,
                    30,
                    2
                )

                draw_text(
                    frame,
                    "SHOT START",
                    (sx + 15, sy + 25),
                    scale=0.55,
                    thickness=1
                )

        if frame_number == end_frame:

            p = point_map.get(
                end_frame
            )

            if p is not None:

                ex = int(
                    round(p["x"])
                )

                ey = int(
                    round(p["y"])
                )

                cv2.drawMarker(
                    frame,
                    (ex, ey),
                    (255, 255, 255),
                    cv2.MARKER_TILTED_CROSS,
                    30,
                    2
                )

                draw_text(
                    frame,
                    "TRAJECTORY END",
                    (ex + 15, ey + 25),
                    scale=0.55,
                    thickness=1
                )

        # ----------------------------------------------------------------------
        # TOP INFORMATION PANEL
        # ----------------------------------------------------------------------

        overlay = frame.copy()

        cv2.rectangle(
            overlay,
            (15, 15),
            (480, 205),
            (0, 0, 0),
            -1
        )

        # Make panel partially transparent.
        frame = cv2.addWeighted(
            overlay,
            0.55,
            frame,
            0.45,
            0
        )

        draw_text(
            frame,
            "COURTVISION — PART B",
            (30, 45),
            scale=0.8,
            thickness=2
        )

        draw_text(
            frame,
            f"Frame: {frame_number}",
            (30, 75),
            scale=0.55,
            thickness=1
        )

        draw_text(
            frame,
            f"Shot: {'DETECTED' if shot.get('shot_detected', False) else 'NOT DETECTED'}",
            (30, 102),
            scale=0.55,
            thickness=1
        )

        draw_text(
            frame,
            f"Shot confidence: {shot.get('confidence_score', 0.0):.3f}",
            (30, 129),
            scale=0.55,
            thickness=1
        )

        draw_text(
            frame,
            f"Make / Miss: {make_miss.get('result', 'UNKNOWN')}",
            (30, 156),
            scale=0.55,
            thickness=1
        )

        draw_text(
            frame,
            f"Real observations: {len(points)}",
            (30, 183),
            scale=0.55,
            thickness=1
        )

        # ----------------------------------------------------------------------
        # ANALYTICS PANEL
        # ----------------------------------------------------------------------

        analytics_data = analytics.get(
            "analytics",
            {}
        )

        panel_x = width - 355
        panel_y = 15
        panel_w = 340
        panel_h = 245

        overlay = frame.copy()

        cv2.rectangle(
            overlay,
            (
                panel_x,
                panel_y
            ),
            (
                panel_x + panel_w,
                panel_y + panel_h
            ),
            (0, 0, 0),
            -1
        )

        frame = cv2.addWeighted(
            overlay,
            0.55,
            frame,
            0.45,
            0
        )

        draw_text(
            frame,
            "SHOT ANALYTICS",
            (
                panel_x + 15,
                panel_y + 30
            ),
            scale=0.7,
            thickness=2
        )

        draw_text(
            frame,
            f"Flight: {analytics_data.get('flight_time_seconds', 0.0):.3f} s",
            (
                panel_x + 15,
                panel_y + 62
            ),
            scale=0.5,
            thickness=1
        )

        draw_text(
            frame,
            f"Apex frame: {analytics_data.get('apex_frame', 0)}",
            (
                panel_x + 15,
                panel_y + 88
            ),
            scale=0.5,
            thickness=1
        )

        draw_text(
            frame,
            f"Rise: {analytics_data.get('vertical_rise_px', 0.0):.1f} px",
            (
                panel_x + 15,
                panel_y + 114
            ),
            scale=0.5,
            thickness=1
        )

        draw_text(
            frame,
            f"Fall: {analytics_data.get('vertical_fall_px', 0.0):.1f} px",
            (
                panel_x + 15,
                panel_y + 140
            ),
            scale=0.5,
            thickness=1
        )

        draw_text(
            frame,
            f"Path: {analytics_data.get('total_observed_path_distance_px', 0.0):.1f} px",
            (
                panel_x + 15,
                panel_y + 166
            ),
            scale=0.5,
            thickness=1
        )

        draw_text(
            frame,
            f"Y R²: {shot.get('trajectory_fit', {}).get('y_r2', 0.0):.3f}",
            (
                panel_x + 15,
                panel_y + 192
            ),
            scale=0.5,
            thickness=1
        )

        draw_text(
            frame,
            "SCREEN-SPACE ONLY",
            (
                panel_x + 15,
                panel_y + 220
            ),
            scale=0.5,
            thickness=1
        )

        # ----------------------------------------------------------------------
        # CUT / OUTCOME STATUS
        # ----------------------------------------------------------------------

        if frame_number > end_frame:

            draw_text(
                frame,
                "POST-TRAJECTORY OUTCOME NOT OBSERVABLE",
                (
                    30,
                    height - 30
                ),
                scale=0.65,
                thickness=2
            )

        # ----------------------------------------------------------------------
        # WRITE
        # ----------------------------------------------------------------------

        out.write(
            frame
        )

        frames_written += 1

    # --------------------------------------------------------------------------
    # CLEANUP
    # --------------------------------------------------------------------------

    cap.release()
    out.release()

    video_created = (
        os.path.exists(OUTPUT_VIDEO)
        and os.path.getsize(OUTPUT_VIDEO) > 1000
    )

    # --------------------------------------------------------------------------
    # REPORT
    # --------------------------------------------------------------------------

    report = []

    report.append(
        "=" * 90
    )

    report.append(
        "COURTVISION PART B — VISUALIZATION V1"
    )

    report.append(
        "FINAL VISUALIZATION STAGE"
    )

    report.append(
        "=" * 90
    )

    report.append("")

    report.append(
        "INPUTS"
    )

    report.append(
        "-" * 90
    )

    report.append(
        f"Video: {VIDEO_PATH}"
    )

    report.append(
        f"Trajectory: {TRAJECTORY_CSV}"
    )

    report.append(
        f"Shot Detection: {SHOT_JSON}"
    )

    report.append(
        f"Make/Miss: {MAKE_MISS_JSON}"
    )

    report.append(
        f"Shot Analytics: {ANALYTICS_JSON}"
    )

    report.append("")

    report.append(
        "VIDEO"
    )

    report.append(
        "-" * 90
    )

    report.append(
        f"FPS: {fps:.3f}"
    )

    report.append(
        f"Resolution: {width} x {height}"
    )

    report.append(
        f"Total source frames: {total_frames}"
    )

    report.append(
        f"Rendered frames: {frames_written}"
    )

    report.append("")

    report.append(
        "SHOT"
    )

    report.append(
        "-" * 90
    )

    report.append(
        f"Shot detected: "
        f"{shot.get('shot_detected', False)}"
    )

    report.append(
        f"Shot confidence: "
        f"{shot.get('confidence_score', 0.0)}"
    )

    report.append(
        f"Start frame: {start_frame}"
    )

    report.append(
        f"End frame: {end_frame}"
    )

    report.append(
        f"Apex frame: {apex_frame}"
    )

    report.append("")

    report.append(
        "MAKE / MISS"
    )

    report.append(
        "-" * 90
    )

    report.append(
        f"Result: "
        f"{make_miss.get('result', 'UNKNOWN')}"
    )

    report.append(
        f"Reason: "
        f"{make_miss.get('reason', 'UNKNOWN')}"
    )

    report.append("")

    report.append(
        "VISUALIZED ANALYTICS"
    )

    report.append(
        "-" * 90
    )

    report.append(
        f"Real observations: {len(points)}"
    )

    report.append(
        f"Flight time: "
        f"{analytics_data.get('flight_time_seconds', 0.0):.4f} s"
    )

    report.append(
        f"Apex frame: "
        f"{analytics_data.get('apex_frame', 0)}"
    )

    report.append(
        f"Vertical rise: "
        f"{analytics_data.get('vertical_rise_px', 0.0):.3f} px"
    )

    report.append(
        f"Vertical fall: "
        f"{analytics_data.get('vertical_fall_px', 0.0):.3f} px"
    )

    report.append(
        f"Observed path distance: "
        f"{analytics_data.get('total_observed_path_distance_px', 0.0):.3f} px"
    )

    report.append(
        f"Average speed: "
        f"{analytics_data.get('average_speed_px_per_frame', 0.0):.3f} px/frame"
    )

    report.append(
        f"Maximum speed: "
        f"{analytics_data.get('max_speed_px_per_frame', 0.0):.3f} px/frame"
    )

    report.append("")

    report.append(
        "VISUALIZATION CONTRACT"
    )

    report.append(
        "-" * 90
    )

    report.append(
        "Original broadcast preserved: TRUE"
    )

    report.append(
        "Real trajectory rendered: TRUE"
    )

    report.append(
        "Synthetic measurements rendered: FALSE"
    )

    report.append(
        "Interpolation rendered: FALSE"
    )

    report.append(
        "Prediction rendered: FALSE"
    )

    report.append(
        "Kalman-generated points rendered: FALSE"
    )

    report.append(
        "Trajectory modified: FALSE"
    )

    report.append(
        "Make/Miss modified: FALSE"
    )

    report.append("")

    report.append(
        "OUTPUT"
    )

    report.append(
        "-" * 90
    )

    report.append(
        f"Video: {OUTPUT_VIDEO}"
    )

    report.append(
        f"Report: {OUTPUT_REPORT}"
    )

    with open(
        OUTPUT_REPORT,
        "w"
    ) as f:

        f.write(
            "\n".join(report)
        )

        f.write("\n")

    # --------------------------------------------------------------------------
    # FINAL TERMINAL OUTPUT
    # --------------------------------------------------------------------------

    print()
    print("VIDEO")
    print("-" * 90)

    print(
        f"FPS                       : {fps:.3f}"
    )

    print(
        f"Resolution                : {width} x {height}"
    )

    print(
        f"Source frames             : {total_frames}"
    )

    print(
        f"Rendered frames           : {frames_written}"
    )

    print()

    print("SHOT")
    print("-" * 90)

    print(
        f"Shot detected             : "
        f"{str(shot.get('shot_detected', False)).upper()}"
    )

    print(
        f"Shot confidence           : "
        f"{shot.get('confidence_score', 0.0)}"
    )

    print(
        f"Start frame               : {start_frame}"
    )

    print(
        f"End frame                 : {end_frame}"
    )

    print(
        f"Apex frame                : {apex_frame}"
    )

    print()

    print("MAKE / MISS")
    print("-" * 90)

    print(
        f"Result                    : "
        f"{make_miss.get('result', 'UNKNOWN')}"
    )

    print(
        f"Reason                    : "
        f"{make_miss.get('reason', 'UNKNOWN')}"
    )

    print()

    print("ANALYTICS")
    print("-" * 90)

    print(
        f"Real observations         : {len(points)}"
    )

    print(
        f"Flight time               : "
        f"{analytics_data.get('flight_time_seconds', 0.0):.4f} s"
    )

    print(
        f"Vertical rise             : "
        f"{analytics_data.get('vertical_rise_px', 0.0):.3f} px"
    )

    print(
        f"Vertical fall             : "
        f"{analytics_data.get('vertical_fall_px', 0.0):.3f} px"
    )

    print(
        f"Observed path distance    : "
        f"{analytics_data.get('total_observed_path_distance_px', 0.0):.3f} px"
    )

    print()

    print("VISUALIZATION CONTRACT")
    print("-" * 90)

    print(
        "Original broadcast preserved: TRUE"
    )

    print(
        "Real trajectory rendered   : TRUE"
    )

    print(
        "Synthetic measurements     : FALSE"
    )

    print(
        "Interpolation              : FALSE"
    )

    print(
        "Prediction                 : FALSE"
    )

    print(
        "Kalman points              : FALSE"
    )

    print(
        "Trajectory mutation        : FALSE"
    )

    print(
        "Make/Miss mutation         : FALSE"
    )

    print()

    print("OUTPUT FILES")
    print("-" * 90)

    print(
        f"VIDEO  : {OUTPUT_VIDEO}"
    )

    print(
        f"REPORT : {OUTPUT_REPORT}"
    )

    print(
        f"Video created             : "
        f"{str(video_created).upper()}"
    )

    print()

    print("=" * 90)
    print("VISUALIZATION PART B V1 COMPLETE")
    print("=" * 90)


if __name__ == "__main__":
    main()