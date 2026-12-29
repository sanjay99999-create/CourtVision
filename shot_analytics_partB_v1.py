import os
import csv
import json
import math
import statistics


# ==============================================================================
# COURTVISION PART B — SHOT ANALYTICS V1
#
# Purpose:
#   Compute descriptive analytics from the already-authenticated REAL trajectory.
#
# Inputs:
#   trajectory_partB_v1.csv
#   shot_detection_partB_v2.json
#   make_miss_partB_v2.json
#
# Outputs:
#   shot_analytics_partB_v1.json
#   shot_analytics_partB_v1_report.txt
#
# IMPORTANT:
#   - No new detections
#   - No synthetic points
#   - No interpolation
#   - No prediction
#   - No Kalman-generated observations
#   - No trajectory mutation
#   - Does NOT infer real-world feet/metres from pixels
#   - Carries Make/Miss UNKNOWN forward when outcome is unobservable
# ==============================================================================


BASE_DIR = os.path.dirname(os.path.abspath(__file__))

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

OUTPUT_JSON = os.path.join(
    BASE_DIR,
    "shot_analytics_partB_v1.json"
)

OUTPUT_REPORT = os.path.join(
    BASE_DIR,
    "shot_analytics_partB_v1_report.txt"
)


# ==============================================================================
# HELPERS
# ==============================================================================

def safe_float(value, default=None):
    try:
        if value is None:
            return default

        text = str(value).strip()

        if text == "":
            return default

        return float(text)

    except (TypeError, ValueError):
        return default


def safe_int(value, default=None):
    try:
        if value is None:
            return default

        text = str(value).strip()

        if text == "":
            return default

        return int(float(text))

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

        if reader.fieldnames is None:
            raise RuntimeError(
                "Trajectory CSV has no header."
            )

        required = {"frame", "x", "y"}

        missing = required - set(reader.fieldnames)

        if missing:
            raise RuntimeError(
                "Trajectory CSV is missing required columns: "
                + ", ".join(sorted(missing))
            )

        for row in reader:

            # ----------------------------------------------------------
            # If real_observation exists, enforce it.
            # ----------------------------------------------------------

            if "real_observation" in row:

                if not truthy(
                    row.get("real_observation")
                ):
                    continue

            frame = safe_int(
                row.get("frame")
            )

            x = safe_float(
                row.get("x")
            )

            y = safe_float(
                row.get("y")
            )

            if frame is None:
                continue

            if x is None or y is None:
                continue

            point = {
                "frame": frame,
                "x": x,
                "y": y
            }

            # Optional values.
            for key in [
                "radius",
                "score",
                "confidence",
                "yolo_confidence"
            ]:

                if key in row:

                    value = safe_float(
                        row.get(key)
                    )

                    if value is not None:
                        point[key] = value

            points.append(point)

    points.sort(
        key=lambda p: p["frame"]
    )

    # --------------------------------------------------------------
    # Remove exact duplicate frames conservatively.
    #
    # Analytics should not accidentally count the same frame twice.
    # We do NOT average or synthesize positions.
    # --------------------------------------------------------------

    unique = []
    seen_frames = set()

    for p in points:

        if p["frame"] in seen_frames:
            continue

        seen_frames.add(
            p["frame"]
        )

        unique.append(p)

    return unique


# ==============================================================================
# TRAJECTORY ANALYTICS
# ==============================================================================

def compute_trajectory_analytics(points, fps):

    if len(points) < 2:
        raise RuntimeError(
            "Need at least 2 real trajectory observations."
        )

    first = points[0]
    last = points[-1]

    start_frame = first["frame"]
    end_frame = last["frame"]

    frame_span = (
        end_frame - start_frame
    )

    flight_time_seconds = (
        frame_span / fps
        if fps > 0
        else None
    )

    # ------------------------------------------------------------------
    # Apex
    #
    # Image coordinates:
    # smaller Y = higher on screen.
    # ------------------------------------------------------------------

    apex = min(
        points,
        key=lambda p: p["y"]
    )

    apex_index = points.index(apex)

    # ------------------------------------------------------------------
    # Displacement
    # ------------------------------------------------------------------

    dx = (
        last["x"] - first["x"]
    )

    dy = (
        last["y"] - first["y"]
    )

    straight_displacement = math.hypot(
        dx,
        dy
    )

    horizontal_displacement = abs(dx)

    # ------------------------------------------------------------------
    # Rise / fall in image coordinates.
    # ------------------------------------------------------------------

    vertical_rise = (
        first["y"] - apex["y"]
    )

    vertical_fall = (
        last["y"] - apex["y"]
    )

    # ------------------------------------------------------------------
    # Observed step distances / speeds
    #
    # These use ONLY pairs of real observations.
    # If there is a frame gap, speed is normalized by that real frame gap.
    # ------------------------------------------------------------------

    step_distances = []
    speeds_px_per_frame = []
    frame_gaps = []

    total_observed_path_distance = 0.0

    for a, b in zip(
        points[:-1],
        points[1:]
    ):

        df = (
            b["frame"] - a["frame"]
        )

        if df <= 0:
            continue

        d = math.hypot(
            b["x"] - a["x"],
            b["y"] - a["y"]
        )

        step_distances.append(d)

        frame_gaps.append(df)

        total_observed_path_distance += d

        speeds_px_per_frame.append(
            d / df
        )

    if speeds_px_per_frame:

        average_speed = statistics.mean(
            speeds_px_per_frame
        )

        median_speed = statistics.median(
            speeds_px_per_frame
        )

        max_speed = max(
            speeds_px_per_frame
        )

        min_speed = min(
            speeds_px_per_frame
        )

    else:

        average_speed = 0.0
        median_speed = 0.0
        max_speed = 0.0
        min_speed = 0.0

    max_frame_gap = (
        max(frame_gaps)
        if frame_gaps
        else 0
    )

    mean_frame_gap = (
        statistics.mean(frame_gaps)
        if frame_gaps
        else 0.0
    )

    # ------------------------------------------------------------------
    # Coverage
    #
    # Number of possible frame positions inclusive:
    # start ... end = frame_span + 1
    # ------------------------------------------------------------------

    possible_frames = (
        frame_span + 1
    )

    observation_coverage = (
        len(points) / possible_frames
        if possible_frames > 0
        else 0.0
    )

    # ------------------------------------------------------------------
    # Pre/post-apex observations
    # ------------------------------------------------------------------

    pre_apex = [
        p for p in points
        if p["frame"] <= apex["frame"]
    ]

    post_apex = [
        p for p in points
        if p["frame"] >= apex["frame"]
    ]

    # ------------------------------------------------------------------
    # Direction changes
    #
    # Count changes in sign of observed vertical motion.
    # Ignore tiny near-zero changes to reduce noise.
    # ------------------------------------------------------------------

    vertical_directions = []

    epsilon = 0.5

    for a, b in zip(
        points[:-1],
        points[1:]
    ):

        dy_step = (
            b["y"] - a["y"]
        )

        if abs(dy_step) <= epsilon:
            continue

        vertical_directions.append(
            1 if dy_step > 0 else -1
        )

    vertical_direction_reversals = 0

    for a, b in zip(
        vertical_directions[:-1],
        vertical_directions[1:]
    ):

        if a != b:
            vertical_direction_reversals += 1

    # ------------------------------------------------------------------
    # Screen-space average velocities
    # ------------------------------------------------------------------

    average_vx = (
        dx / frame_span
        if frame_span > 0
        else 0.0
    )

    average_vy = (
        dy / frame_span
        if frame_span > 0
        else 0.0
    )

    # ------------------------------------------------------------------
    # Convert px/frame speed to px/sec.
    #
    # IMPORTANT:
    # This is still SCREEN-SPACE speed, not physical ball velocity.
    # ------------------------------------------------------------------

    average_speed_px_sec = (
        average_speed * fps
    )

    max_speed_px_sec = (
        max_speed * fps
    )

    return {

        "real_observations":
            len(points),

        "start_frame":
            start_frame,

        "end_frame":
            end_frame,

        "frame_span":
            frame_span,

        "possible_frames_in_span":
            possible_frames,

        "observation_coverage":
            observation_coverage,

        "flight_time_seconds":
            flight_time_seconds,

        "start_x":
            first["x"],

        "start_y":
            first["y"],

        "end_x":
            last["x"],

        "end_y":
            last["y"],

        "apex_frame":
            apex["frame"],

        "apex_x":
            apex["x"],

        "apex_y":
            apex["y"],

        "pre_apex_real_observations":
            len(pre_apex),

        "post_apex_real_observations":
            len(post_apex),

        "horizontal_displacement_px":
            horizontal_displacement,

        "signed_horizontal_displacement_px":
            dx,

        "signed_vertical_displacement_px":
            dy,

        "straight_line_displacement_px":
            straight_displacement,

        "vertical_rise_px":
            vertical_rise,

        "vertical_fall_px":
            vertical_fall,

        "total_observed_path_distance_px":
            total_observed_path_distance,

        "average_speed_px_per_frame":
            average_speed,

        "median_speed_px_per_frame":
            median_speed,

        "min_speed_px_per_frame":
            min_speed,

        "max_speed_px_per_frame":
            max_speed,

        "average_speed_px_per_second":
            average_speed_px_sec,

        "max_speed_px_per_second":
            max_speed_px_sec,

        "average_vx_px_per_frame":
            average_vx,

        "average_vy_px_per_frame":
            average_vy,

        "max_frame_gap":
            max_frame_gap,

        "mean_frame_gap":
            mean_frame_gap,

        "vertical_direction_reversals":
            vertical_direction_reversals
    }


# ==============================================================================
# CROSS-CHECK AGAINST SHOT DETECTION
# ==============================================================================

def cross_check_shot_detection(
    analytics,
    shot
):

    checks = {}

    shot_start = safe_int(
        shot.get("start_frame")
    )

    shot_end = safe_int(
        shot.get("end_frame")
    )

    shot_apex = safe_int(
        shot.get("apex_frame")
    )

    shot_observations = safe_int(
        shot.get("real_observations")
    )

    checks["start_frame_matches"] = (
        shot_start
        == analytics["start_frame"]
    )

    checks["end_frame_matches"] = (
        shot_end
        == analytics["end_frame"]
    )

    checks["apex_frame_matches"] = (
        shot_apex
        == analytics["apex_frame"]
    )

    checks["observation_count_matches"] = (
        shot_observations
        == analytics["real_observations"]
    )

    checks["all_core_fields_match"] = all(
        checks.values()
    )

    return checks


# ==============================================================================
# REPORT FORMATTING
# ==============================================================================

def fmt(value, decimals=3):

    if value is None:
        return "N/A"

    if isinstance(value, bool):
        return str(value).upper()

    if isinstance(value, float):
        return f"{value:.{decimals}f}"

    return str(value)


# ==============================================================================
# MAIN
# ==============================================================================

def main():

    print("=" * 90)
    print("COURTVISION PART B — SHOT ANALYTICS V1")
    print("AUTHENTICATED REAL TRAJECTORY ANALYTICS")
    print("=" * 90)

    print()

    # --------------------------------------------------------------------------
    # LOAD INPUTS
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

    # --------------------------------------------------------------------------
    # FPS
    #
    # Part B source video is known to be ~59.94 FPS.
    #
    # Prefer FPS from JSON if future versions contain it.
    # Otherwise use 59.94 for this Part B clip.
    # --------------------------------------------------------------------------

    fps = safe_float(
        shot.get("fps")
    )

    if fps is None:

        fps = safe_float(
            make_miss.get("fps")
        )

    if fps is None:
        fps = 59.940

    # --------------------------------------------------------------------------
    # ANALYTICS
    # --------------------------------------------------------------------------

    analytics = compute_trajectory_analytics(
        points,
        fps
    )

    checks = cross_check_shot_detection(
        analytics,
        shot
    )

    # --------------------------------------------------------------------------
    # SHOT DETECTION DATA
    # --------------------------------------------------------------------------

    shot_detected = bool(
        shot.get(
            "shot_detected",
            False
        )
    )

    shot_confidence_label = shot.get(
        "confidence",
        "UNKNOWN"
    )

    shot_confidence_score = safe_float(
        shot.get("confidence_score"),
        0.0
    )

    trajectory_fit = shot.get(
        "trajectory_fit",
        {}
    )

    y_r2 = safe_float(
        trajectory_fit.get("y_r2")
    )

    y_rmse = safe_float(
        trajectory_fit.get("y_rmse")
    )

    x_rmse = safe_float(
        trajectory_fit.get("x_rmse")
    )

    fit_quality_score = safe_float(
        trajectory_fit.get(
            "fit_quality_score"
        )
    )

    fit_quality_reason = trajectory_fit.get(
        "fit_quality_reason",
        "UNKNOWN"
    )

    # --------------------------------------------------------------------------
    # MAKE / MISS DATA
    # --------------------------------------------------------------------------

    outcome = make_miss.get(
        "result",
        make_miss.get(
            "make_miss",
            "UNKNOWN"
        )
    )

    outcome_reason = make_miss.get(
        "reason",
        "UNKNOWN"
    )

    outcome_confidence = safe_float(
        make_miss.get("confidence"),
        0.0
    )

    # --------------------------------------------------------------------------
    # IMPORTANT INTERPRETATION
    # --------------------------------------------------------------------------

    physical_units_available = False

    interpretation = (
        "SCREEN_SPACE_ANALYTICS_ONLY_NO_COURT_CALIBRATION"
    )

    # --------------------------------------------------------------------------
    # FINAL OUTPUT OBJECT
    # --------------------------------------------------------------------------

    output = {

        "stage":
            "COURTVISION_PART_B_SHOT_ANALYTICS_V1",

        "inputs": {

            "trajectory_csv":
                TRAJECTORY_CSV,

            "shot_detection_json":
                SHOT_JSON,

            "make_miss_json":
                MAKE_MISS_JSON
        },

        "fps":
            fps,

        "shot_detection": {

            "shot_detected":
                shot_detected,

            "confidence":
                shot_confidence_label,

            "confidence_score":
                shot_confidence_score,

            "reason":
                shot.get(
                    "reason",
                    "UNKNOWN"
                )
        },

        "make_miss": {

            "result":
                outcome,

            "confidence":
                outcome_confidence,

            "reason":
                outcome_reason
        },

        "trajectory_fit": {

            "y_r2":
                y_r2,

            "y_rmse":
                y_rmse,

            "x_rmse":
                x_rmse,

            "fit_quality_score":
                fit_quality_score,

            "fit_quality_reason":
                fit_quality_reason
        },

        "analytics":
            analytics,

        "cross_stage_consistency":
            checks,

        "physical_units_available":
            physical_units_available,

        "interpretation":
            interpretation,

        "evidence_contract": {

            "real_trajectory_observations_only":
                True,

            "synthetic_points_created":
                False,

            "interpolation_created":
                False,

            "prediction_created":
                False,

            "kalman_points_created":
                False,

            "trajectory_mutated":
                False,

            "make_miss_reinferred":
                False,

            "court_calibration_used":
                False,

            "real_world_distance_claimed":
                False,

            "real_world_velocity_claimed":
                False
        }
    }

    # --------------------------------------------------------------------------
    # SAVE JSON
    # --------------------------------------------------------------------------

    with open(
        OUTPUT_JSON,
        "w"
    ) as f:

        json.dump(
            output,
            f,
            indent=4
        )

    # --------------------------------------------------------------------------
    # TERMINAL OUTPUT
    # --------------------------------------------------------------------------

    print("INPUTS")
    print("-" * 90)

    print(
        f"Trajectory CSV            : {TRAJECTORY_CSV}"
    )

    print(
        f"Shot Detection JSON       : {SHOT_JSON}"
    )

    print(
        f"Make/Miss JSON            : {MAKE_MISS_JSON}"
    )

    print()

    print("SHOT")
    print("-" * 90)

    print(
        f"Shot detected             : {str(shot_detected).upper()}"
    )

    print(
        f"Shot confidence           : {shot_confidence_label}"
    )

    print(
        f"Shot confidence score     : {fmt(shot_confidence_score)}"
    )

    print(
        f"Make/Miss                 : {outcome}"
    )

    print(
        f"Make/Miss reason          : {outcome_reason}"
    )

    print()

    print("TIMING")
    print("-" * 90)

    print(
        f"FPS                       : {fmt(fps)}"
    )

    print(
        f"Real observations         : {analytics['real_observations']}"
    )

    print(
        f"Start frame               : {analytics['start_frame']}"
    )

    print(
        f"End frame                 : {analytics['end_frame']}"
    )

    print(
        f"Frame span                : {analytics['frame_span']}"
    )

    print(
        f"Flight time               : "
        f"{fmt(analytics['flight_time_seconds'], 4)} s"
    )

    print(
        f"Observation coverage      : "
        f"{fmt(analytics['observation_coverage'] * 100, 2)}%"
    )

    print(
        f"Maximum frame gap         : {analytics['max_frame_gap']}"
    )

    print()

    print("TRAJECTORY GEOMETRY — SCREEN SPACE")
    print("-" * 90)

    print(
        f"Start                     : "
        f"({fmt(analytics['start_x'])}, "
        f"{fmt(analytics['start_y'])})"
    )

    print(
        f"End                       : "
        f"({fmt(analytics['end_x'])}, "
        f"{fmt(analytics['end_y'])})"
    )

    print(
        f"Apex frame                : {analytics['apex_frame']}"
    )

    print(
        f"Apex                      : "
        f"({fmt(analytics['apex_x'])}, "
        f"{fmt(analytics['apex_y'])})"
    )

    print(
        f"Horizontal displacement   : "
        f"{fmt(analytics['horizontal_displacement_px'])} px"
    )

    print(
        f"Vertical rise             : "
        f"{fmt(analytics['vertical_rise_px'])} px"
    )

    print(
        f"Vertical fall             : "
        f"{fmt(analytics['vertical_fall_px'])} px"
    )

    print(
        f"Straight displacement     : "
        f"{fmt(analytics['straight_line_displacement_px'])} px"
    )

    print(
        f"Observed path distance    : "
        f"{fmt(analytics['total_observed_path_distance_px'])} px"
    )

    print()

    print("OBSERVED MOTION — SCREEN SPACE")
    print("-" * 90)

    print(
        f"Average speed             : "
        f"{fmt(analytics['average_speed_px_per_frame'])} px/frame"
    )

    print(
        f"Median speed              : "
        f"{fmt(analytics['median_speed_px_per_frame'])} px/frame"
    )

    print(
        f"Maximum speed             : "
        f"{fmt(analytics['max_speed_px_per_frame'])} px/frame"
    )

    print(
        f"Average speed             : "
        f"{fmt(analytics['average_speed_px_per_second'])} px/s"
    )

    print(
        f"Maximum speed             : "
        f"{fmt(analytics['max_speed_px_per_second'])} px/s"
    )

    print()

    print("TRAJECTORY FIT")
    print("-" * 90)

    print(
        f"Y R²                      : {fmt(y_r2, 4)}"
    )

    print(
        f"Y RMSE                    : {fmt(y_rmse)}"
    )

    print(
        f"X RMSE                    : {fmt(x_rmse)}"
    )

    print(
        f"Fit quality score         : {fmt(fit_quality_score)}"
    )

    print(
        f"Fit interpretation        : {fit_quality_reason}"
    )

    print()

    print("CROSS-STAGE CONSISTENCY")
    print("-" * 90)

    print(
        f"Start frame matches       : "
        f"{str(checks['start_frame_matches']).upper()}"
    )

    print(
        f"End frame matches         : "
        f"{str(checks['end_frame_matches']).upper()}"
    )

    print(
        f"Apex frame matches        : "
        f"{str(checks['apex_frame_matches']).upper()}"
    )

    print(
        f"Observation count matches : "
        f"{str(checks['observation_count_matches']).upper()}"
    )

    print(
        f"All core fields match     : "
        f"{str(checks['all_core_fields_match']).upper()}"
    )

    print()

    print("EVIDENCE CONTRACT")
    print("-" * 90)

    print("Real observations only    : TRUE")
    print("Synthetic points created  : FALSE")
    print("Interpolation created     : FALSE")
    print("Prediction created        : FALSE")
    print("Kalman points created     : FALSE")
    print("Trajectory mutated        : FALSE")
    print("Make/Miss reinferred      : FALSE")
    print("Court calibration used    : FALSE")
    print("Physical velocity claimed : FALSE")

    # --------------------------------------------------------------------------
    # REPORT
    # --------------------------------------------------------------------------

    report_lines = [

        "=" * 90,
        "COURTVISION PART B — SHOT ANALYTICS V1",
        "AUTHENTICATED REAL TRAJECTORY ANALYTICS",
        "=" * 90,
        "",

        "INPUTS",
        "-" * 90,

        f"Trajectory CSV: {TRAJECTORY_CSV}",
        f"Shot Detection JSON: {SHOT_JSON}",
        f"Make/Miss JSON: {MAKE_MISS_JSON}",
        "",

        "SHOT",
        "-" * 90,

        f"Shot detected: {shot_detected}",
        f"Shot confidence: {shot_confidence_label}",
        f"Shot confidence score: {shot_confidence_score}",
        f"Make/Miss: {outcome}",
        f"Make/Miss confidence: {outcome_confidence}",
        f"Make/Miss reason: {outcome_reason}",
        "",

        "TIMING",
        "-" * 90,

        f"FPS: {fps}",
        f"Real observations: {analytics['real_observations']}",
        f"Start frame: {analytics['start_frame']}",
        f"End frame: {analytics['end_frame']}",
        f"Frame span: {analytics['frame_span']}",
        f"Flight time seconds: {analytics['flight_time_seconds']}",
        f"Observation coverage: {analytics['observation_coverage']}",
        f"Maximum frame gap: {analytics['max_frame_gap']}",
        "",

        "TRAJECTORY GEOMETRY — SCREEN SPACE",
        "-" * 90,

        f"Start X: {analytics['start_x']}",
        f"Start Y: {analytics['start_y']}",
        f"End X: {analytics['end_x']}",
        f"End Y: {analytics['end_y']}",
        f"Apex frame: {analytics['apex_frame']}",
        f"Apex X: {analytics['apex_x']}",
        f"Apex Y: {analytics['apex_y']}",
        f"Horizontal displacement px: {analytics['horizontal_displacement_px']}",
        f"Signed horizontal displacement px: {analytics['signed_horizontal_displacement_px']}",
        f"Signed vertical displacement px: {analytics['signed_vertical_displacement_px']}",
        f"Vertical rise px: {analytics['vertical_rise_px']}",
        f"Vertical fall px: {analytics['vertical_fall_px']}",
        f"Straight displacement px: {analytics['straight_line_displacement_px']}",
        f"Observed path distance px: {analytics['total_observed_path_distance_px']}",
        "",

        "OBSERVED MOTION — SCREEN SPACE",
        "-" * 90,

        f"Average speed px/frame: {analytics['average_speed_px_per_frame']}",
        f"Median speed px/frame: {analytics['median_speed_px_per_frame']}",
        f"Minimum speed px/frame: {analytics['min_speed_px_per_frame']}",
        f"Maximum speed px/frame: {analytics['max_speed_px_per_frame']}",
        f"Average speed px/second: {analytics['average_speed_px_per_second']}",
        f"Maximum speed px/second: {analytics['max_speed_px_per_second']}",
        f"Average VX px/frame: {analytics['average_vx_px_per_frame']}",
        f"Average VY px/frame: {analytics['average_vy_px_per_frame']}",
        f"Vertical direction reversals: {analytics['vertical_direction_reversals']}",
        "",

        "TRAJECTORY FIT",
        "-" * 90,

        f"Y R²: {y_r2}",
        f"Y RMSE: {y_rmse}",
        f"X RMSE: {x_rmse}",
        f"Fit quality score: {fit_quality_score}",
        f"Fit interpretation: {fit_quality_reason}",
        "",

        "CROSS-STAGE CONSISTENCY",
        "-" * 90,

        f"Start frame matches: {checks['start_frame_matches']}",
        f"End frame matches: {checks['end_frame_matches']}",
        f"Apex frame matches: {checks['apex_frame_matches']}",
        f"Observation count matches: {checks['observation_count_matches']}",
        f"All core fields match: {checks['all_core_fields_match']}",
        "",

        "INTERPRETATION",
        "-" * 90,

        "These are screen-space analytics.",
        "No court calibration has been performed.",
        "Pixel distances are NOT physical basketball distances.",
        "Pixel speeds are NOT real-world ball velocities.",
        "Make/Miss is carried forward from Make/Miss V2 and is not reinferred here.",
        "",

        "EVIDENCE CONTRACT",
        "-" * 90,

        "Real trajectory observations only: TRUE",
        "Synthetic points created: FALSE",
        "Interpolation created: FALSE",
        "Prediction created: FALSE",
        "Kalman points created: FALSE",
        "Trajectory mutated: FALSE",
        "Make/Miss reinferred: FALSE",
        "Court calibration used: FALSE",
        "Real-world distance claimed: FALSE",
        "Real-world velocity claimed: FALSE",
        "",

        "OUTPUTS",
        "-" * 90,

        f"JSON: {OUTPUT_JSON}",
        f"Report: {OUTPUT_REPORT}"
    ]

    with open(
        OUTPUT_REPORT,
        "w"
    ) as f:

        f.write(
            "\n".join(report_lines)
        )

        f.write("\n")

    # --------------------------------------------------------------------------
    # FINAL
    # --------------------------------------------------------------------------

    print()

    print("OUTPUT FILES")
    print("-" * 90)

    print(
        f"JSON                      : {OUTPUT_JSON}"
    )

    print(
        f"REPORT                    : {OUTPUT_REPORT}"
    )

    print()

    if checks["all_core_fields_match"]:

        print(
            "Cross-stage consistency   : PASS"
        )

    else:

        print(
            "Cross-stage consistency   : WARNING"
        )

    print()

    print("=" * 90)
    print("SHOT ANALYTICS PART B V1 COMPLETE")
    print("=" * 90)


if __name__ == "__main__":
    main()