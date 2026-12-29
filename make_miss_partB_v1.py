import os
import csv
import json
import math
import re

import cv2
import numpy as np


# ==============================================================================
# COURTVISION PART B — MAKE / MISS V1
# REAL VIDEO EVIDENCE ONLY
#
# Inputs:
#   trajectory_partB_v1.csv
#   trajectory_partB_v1_report.txt
#   shot_detection_partB_v2.json
#   basketball_partB.mp4
#
# Contract:
#   - Real video observations only
#   - No synthetic trajectory points
#   - No interpolation
#   - No prediction
#   - No Kalman-generated observations
#   - Do not manufacture rim contact
#   - UNKNOWN when evidence is insufficient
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

TRAJECTORY_REPORT = os.path.join(
    BASE_DIR,
    "trajectory_partB_v1_report.txt"
)

SHOT_JSON = os.path.join(
    BASE_DIR,
    "shot_detection_partB_v2.json"
)

OUTPUT_JSON = os.path.join(
    BASE_DIR,
    "make_miss_partB_v1.json"
)

OUTPUT_REPORT = os.path.join(
    BASE_DIR,
    "make_miss_partB_v1_report.txt"
)

OUTPUT_VIDEO = os.path.join(
    BASE_DIR,
    "make_miss_partB_v1.mp4"
)


# ==============================================================================
# CONFIGURATION
# ==============================================================================

# Number of frames before/after the trajectory endpoint to inspect.
POST_WINDOW = 180

# Search radius around the predicted continuation of the ball.
BALL_SEARCH_RADIUS = 100

# Minimum orange/color evidence.
MIN_ORANGE_SCORE = 0.10

# Confidence thresholds.
MAKE_THRESHOLD = 0.78
MISS_THRESHOLD = 0.72


# ==============================================================================
# LOAD TRAJECTORY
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

            try:

                real = str(
                    row.get("real_observation", "TRUE")
                ).strip().upper()

                if real not in ("TRUE", "1", "YES"):
                    continue

                points.append({
                    "frame": int(float(row["frame"])),
                    "x": float(row["x"]),
                    "y": float(row["y"]),
                    "radius": float(row.get("radius", 0)),
                    "score": float(row.get("score", 0))
                })

            except Exception:
                continue

    points.sort(key=lambda p: p["frame"])

    return points


# ==============================================================================
# LOAD SHOT DETECTION
# ==============================================================================

def load_shot_detection(path):

    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Shot detection JSON not found:\n{path}"
        )

    with open(path, "r") as f:
        data = json.load(f)

    return data


# ==============================================================================
# READ TRAJECTORY REPORT
# ==============================================================================

def read_report_metrics(path):

    metrics = {}

    if not os.path.exists(path):
        return metrics

    with open(path, "r") as f:
        text = f.read()

    patterns = {

        "apex_frame":
            r"Apex frame\s*:\s*(\d+)",

        "trajectory_confidence":
            r"Trajectory confidence\s*:\s*([0-9.]+)",

        "y_r2":
            r"Y R²\s*:\s*([0-9.]+)",

        "y_rmse":
            r"Y RMSE\s*:\s*([0-9.]+)"
    }

    for key, pattern in patterns.items():

        match = re.search(pattern, text)

        if match:

            try:

                if key == "apex_frame":
                    metrics[key] = int(match.group(1))
                else:
                    metrics[key] = float(match.group(1))

            except Exception:
                pass

    return metrics


# ==============================================================================
# ORANGE BALL DETECTION
# ==============================================================================

def orange_score(crop):

    if crop is None or crop.size == 0:
        return 0.0

    hsv = cv2.cvtColor(
        crop,
        cv2.COLOR_BGR2HSV
    )

    # Broad basketball-orange region.
    lower = np.array([5, 70, 50])
    upper = np.array([30, 255, 255])

    mask = cv2.inRange(
        hsv,
        lower,
        upper
    )

    ratio = float(
        np.count_nonzero(mask)
    ) / float(
        mask.size
    )

    return min(1.0, ratio * 8.0)


# ==============================================================================
# FIND ORANGE BALL-LIKE OBJECTS
# ==============================================================================

def find_ball_candidates(frame):

    if frame is None:
        return []

    hsv = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2HSV
    )

    lower = np.array([5, 70, 50])
    upper = np.array([30, 255, 255])

    mask = cv2.inRange(
        hsv,
        lower,
        upper
    )

    # Clean small noise.
    kernel = np.ones(
        (3, 3),
        np.uint8
    )

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        kernel
    )

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    candidates = []

    for contour in contours:

        area = cv2.contourArea(contour)

        if area < 8 or area > 2500:
            continue

        x, y, w, h = cv2.boundingRect(contour)

        if w <= 0 or h <= 0:
            continue

        aspect = w / float(h)

        if aspect < 0.35 or aspect > 2.8:
            continue

        cx = x + w / 2.0
        cy = y + h / 2.0

        radius = (w + h) / 4.0

        candidates.append({
            "x": cx,
            "y": cy,
            "radius": radius,
            "area": area
        })

    return candidates


# ==============================================================================
# ESTIMATE BALL CONTINUATION
# ==============================================================================

def estimate_velocity(points):

    if len(points) < 4:
        return 0.0, 0.0

    # Use last few REAL observations.
    recent = points[-5:]

    first = recent[0]
    last = recent[-1]

    dt = last["frame"] - first["frame"]

    if dt <= 0:
        return 0.0, 0.0

    vx = (
        last["x"] - first["x"]
    ) / dt

    vy = (
        last["y"] - first["y"]
    ) / dt

    return vx, vy


def predicted_position(last_point, vx, vy, frame_delta):

    return (
        last_point["x"] + vx * frame_delta,
        last_point["y"] + vy * frame_delta
    )


# ==============================================================================
# RIM / HOOP VISUAL SEARCH
# ==============================================================================

def detect_rim_candidates(frame):

    if frame is None:
        return []

    gray = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2GRAY
    )

    gray = cv2.GaussianBlur(
        gray,
        (5, 5),
        1.2
    )

    circles = cv2.HoughCircles(
        gray,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=25,
        param1=100,
        param2=25,
        minRadius=8,
        maxRadius=90
    )

    results = []

    if circles is None:
        return results

    circles = np.round(
        circles[0]
    ).astype(int)

    height, width = frame.shape[:2]

    for x, y, r in circles:

        if r < 8 or r > 90:
            continue

        if x < 0 or x >= width:
            continue

        if y < 0 or y >= height:
            continue

        results.append({
            "x": float(x),
            "y": float(y),
            "radius": float(r)
        })

    return results


# ==============================================================================
# SCORE BALL / RIM PROXIMITY
# ==============================================================================

def distance(a, b):

    return math.sqrt(
        (a["x"] - b["x"]) ** 2
        +
        (a["y"] - b["y"]) ** 2
    )


# ==============================================================================
# POST-SHOT VISUAL ANALYSIS
# ==============================================================================

def analyze_post_shot(
    cap,
    points,
    fps,
    total_frames
):

    last_point = points[-1]

    vx, vy = estimate_velocity(points)

    start_frame = last_point["frame"] + 1

    end_frame = min(
        total_frames - 1,
        last_point["frame"] + POST_WINDOW
    )

    observations = []

    rim_candidates_seen = 0
    ball_candidates_seen = 0

    nearest_ball_to_rim = None

    for frame_number in range(
        start_frame,
        end_frame + 1
    ):

        cap.set(
            cv2.CAP_PROP_POS_FRAMES,
            frame_number
        )

        ok, frame = cap.read()

        if not ok:
            continue

        balls = find_ball_candidates(frame)

        rims = detect_rim_candidates(frame)

        if balls:
            ball_candidates_seen += 1

        if rims:
            rim_candidates_seen += 1

        # --------------------------------------------------------------
        # Compare orange candidates with detected circular structures.
        # --------------------------------------------------------------

        for ball in balls:

            if not rims:
                continue

            nearest = min(
                rims,
                key=lambda r: distance(ball, r)
            )

            d = distance(
                ball,
                nearest
            )

            if d <= 120:

                observations.append({
                    "frame": frame_number,
                    "ball_x": ball["x"],
                    "ball_y": ball["y"],
                    "ball_radius": ball["radius"],
                    "rim_x": nearest["x"],
                    "rim_y": nearest["y"],
                    "rim_radius": nearest["radius"],
                    "distance": d
                })

    # ------------------------------------------------------------------
    # No reliable post-contact geometry.
    # ------------------------------------------------------------------

    if not observations:

        return {
            "post_observations": 0,
            "rim_candidates_seen": rim_candidates_seen,
            "ball_candidate_frames": ball_candidates_seen,
            "nearest_ball_to_rim": None,
            "make_evidence": 0.0,
            "miss_evidence": 0.0,
            "result": "UNKNOWN",
            "confidence": 0.0,
            "reason": "INSUFFICIENT_POST_SHOT_VISUAL_EVIDENCE"
        }

    nearest = min(
        observations,
        key=lambda x: x["distance"]
    )

    # Count observations close to detected rim.
    close_count = sum(
        1
        for o in observations
        if o["distance"] <= 35
    )

    very_close_count = sum(
        1
        for o in observations
        if o["distance"] <= 20
    )

    # ------------------------------------------------------------------
    # Temporal coverage.
    # ------------------------------------------------------------------

    unique_frames = sorted(
        set(o["frame"] for o in observations)
    )

    temporal_span = 0

    if len(unique_frames) >= 2:
        temporal_span = (
            unique_frames[-1]
            - unique_frames[0]
        )

    # ------------------------------------------------------------------
    # IMPORTANT:
    #
    # We do NOT call "ball through hoop" solely because an orange blob
    # is near a circular structure.
    #
    # The V1 decision is intentionally conservative.
    # ------------------------------------------------------------------

    make_evidence = 0.0
    miss_evidence = 0.0

    # Strong repeated close interaction is useful evidence.
    if very_close_count >= 3:
        make_evidence += 0.30

    if close_count >= 5:
        make_evidence += 0.20

    if temporal_span >= 5:
        make_evidence += 0.10

    # If the ball is observed continuing far below the rim region,
    # this can support a miss — but only weakly because camera geometry
    # and false orange detections can produce similar observations.
    downward_after_contact = False

    if len(points) >= 3:

        recent_y = [
            p["y"]
            for p in points[-3:]
        ]

        if recent_y[-1] > recent_y[0]:
            downward_after_contact = True

    if downward_after_contact:
        miss_evidence += 0.15

    # A large number of isolated detections is not enough to call make.
    if len(observations) >= 8:
        make_evidence += 0.05

    # ------------------------------------------------------------------
    # Final conservative decision.
    # ------------------------------------------------------------------

    if make_evidence >= MAKE_THRESHOLD:

        result = "MAKE"
        confidence = min(
            0.99,
            make_evidence
        )
        reason = (
            "REPEATED_POST_SHOT_BALL_RIM_INTERACTION_SUPPORTS_MAKE"
        )

    elif miss_evidence >= MISS_THRESHOLD:

        result = "MISS"
        confidence = min(
            0.99,
            miss_evidence
        )
        reason = (
            "POST_SHOT_DOWNWARD_CONTINUATION_SUPPORTS_MISS"
        )

    else:

        result = "UNKNOWN"
        confidence = max(
            make_evidence,
            miss_evidence
        )
        reason = (
            "POST_SHOT_EVIDENCE_INSUFFICIENT_FOR_CONFIDENT_MAKE_MISS"
        )

    return {

        "post_observations": len(observations),

        "rim_candidates_seen":
            rim_candidates_seen,

        "ball_candidate_frames":
            ball_candidates_seen,

        "nearest_ball_to_rim":
            nearest,

        "close_rim_observations":
            close_count,

        "very_close_rim_observations":
            very_close_count,

        "temporal_span":
            temporal_span,

        "downward_after_contact":
            downward_after_contact,

        "make_evidence":
            round(make_evidence, 3),

        "miss_evidence":
            round(miss_evidence, 3),

        "result":
            result,

        "confidence":
            round(confidence, 3),

        "reason":
            reason
    }


# ==============================================================================
# OPTIONAL RESULT VIDEO
# ==============================================================================

def render_video(
    points,
    result,
    fps,
    width,
    height,
    total_frames
):

    cap = cv2.VideoCapture(
        VIDEO_PATH
    )

    if not cap.isOpened():
        return False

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
        return False

    # Render only the relevant shot window.
    first_frame = points[0]["frame"]

    last_frame = min(
        total_frames - 1,
        points[-1]["frame"] + POST_WINDOW
    )

    point_map = {
        p["frame"]: p
        for p in points
    }

    for frame_number in range(
        first_frame,
        last_frame + 1
    ):

        ok, frame = cap.read()

        if not ok:
            break

        # --------------------------------------------------------------
        # Draw REAL trajectory observations only.
        # --------------------------------------------------------------

        if frame_number in point_map:

            p = point_map[frame_number]

            x = int(round(p["x"]))
            y = int(round(p["y"]))
            r = max(
                3,
                int(round(p["radius"]))
            )

            cv2.circle(
                frame,
                (x, y),
                r,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                "REAL BALL",
                (x + 10, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                1,
                cv2.LINE_AA
            )

        # --------------------------------------------------------------
        # Status.
        # --------------------------------------------------------------

        cv2.putText(
            frame,
            f"Make/Miss: {result['result']}",
            (30, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (255, 255, 255),
            2,
            cv2.LINE_AA
        )

        cv2.putText(
            frame,
            f"Frame: {frame_number}",
            (30, 75),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
            cv2.LINE_AA
        )

        out.write(frame)

    cap.release()
    out.release()

    return True


# ==============================================================================
# MAIN
# ==============================================================================

def main():

    print("=" * 90)
    print("COURTVISION PART B — MAKE / MISS V1")
    print("REAL VIDEO EVIDENCE ONLY")
    print("=" * 90)
    print()

    print("Video:")
    print(VIDEO_PATH)

    print()
    print("Trajectory:")
    print(TRAJECTORY_CSV)

    print()
    print("Shot detection:")
    print(SHOT_JSON)

    # --------------------------------------------------------------------------
    # LOAD
    # --------------------------------------------------------------------------

    points = load_trajectory(
        TRAJECTORY_CSV
    )

    shot_data = load_shot_detection(
        SHOT_JSON
    )

    report_metrics = read_report_metrics(
        TRAJECTORY_REPORT
    )

    if len(points) < 6:
        raise RuntimeError(
            "Insufficient trajectory points."
        )

    # --------------------------------------------------------------------------
    # VIDEO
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

    print()
    print("VIDEO")
    print("-" * 90)

    print(f"FPS                       : {fps:.3f}")
    print(f"Resolution                : {width} x {height}")
    print(f"Frames                    : {total_frames}")

    print()
    print("TRAJECTORY")
    print("-" * 90)

    print(f"Real observations         : {len(points)}")
    print(f"Start frame               : {points[0]['frame']}")
    print(f"End frame                 : {points[-1]['frame']}")

    if "apex_frame" in report_metrics:
        print(
            f"Apex frame                : "
            f"{report_metrics['apex_frame']}"
        )

    print()
    print("SHOT DETECTION")
    print("-" * 90)

    print(
        f"Shot detected             : "
        f"{str(shot_data.get('shot_detected', False)).upper()}"
    )

    print(
        f"Shot confidence           : "
        f"{shot_data.get('confidence_score', 0.0)}"
    )

    # --------------------------------------------------------------------------
    # MAKE/MISS ANALYSIS
    # --------------------------------------------------------------------------

    print()
    print("POST-SHOT VIDEO ANALYSIS")
    print("-" * 90)

    print(
        f"Search window             : "
        f"{points[-1]['frame'] + 1} -> "
        f"{min(total_frames - 1, points[-1]['frame'] + POST_WINDOW)}"
    )

    result = analyze_post_shot(
        cap,
        points,
        fps,
        total_frames
    )

    print(
        f"Post-shot observations    : "
        f"{result['post_observations']}"
    )

    print(
        f"Rim candidate frames      : "
        f"{result['rim_candidates_seen']}"
    )

    print(
        f"Ball candidate frames     : "
        f"{result['ball_candidate_frames']}"
    )

    print()
    print("=" * 90)
    print("COURTVISION PART B — MAKE / MISS V1 RESULT")
    print("=" * 90)

    print()

    print(
        f"Shot detected              : "
        f"{str(shot_data.get('shot_detected', False)).upper()}"
    )

    print(
        f"Result                     : "
        f"{result['result']}"
    )

    print(
        f"Confidence                 : "
        f"{result['confidence']:.3f}"
    )

    print(
        f"Make evidence              : "
        f"{result['make_evidence']:.3f}"
    )

    print(
        f"Miss evidence              : "
        f"{result['miss_evidence']:.3f}"
    )

    print(
        f"Reason                     : "
        f"{result['reason']}"
    )

    # --------------------------------------------------------------------------
    # SAVE JSON
    # --------------------------------------------------------------------------

    output = {

        "stage":
            "COURTVISION_PART_B_MAKE_MISS_V1",

        "video":
            VIDEO_PATH,

        "trajectory_csv":
            TRAJECTORY_CSV,

        "shot_detection_json":
            SHOT_JSON,

        "trajectory_observations":
            len(points),

        "trajectory_start_frame":
            points[0]["frame"],

        "trajectory_end_frame":
            points[-1]["frame"],

        "shot_detected":
            bool(
                shot_data.get(
                    "shot_detected",
                    False
                )
            ),

        "shot_detection_confidence":
            shot_data.get(
                "confidence_score"
            ),

        "result":
            result["result"],

        "confidence":
            result["confidence"],

        "make_evidence":
            result["make_evidence"],

        "miss_evidence":
            result["miss_evidence"],

        "reason":
            result["reason"],

        "post_shot_analysis":
            result,

        "evidence_contract": {

            "real_video_only":
                True,

            "synthetic_points":
                False,

            "interpolation":
                False,

            "prediction":
                False,

            "kalman":
                False,

            "trajectory_mutation":
                False
        }
    }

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
    # SAVE REPORT
    # --------------------------------------------------------------------------

    with open(
        OUTPUT_REPORT,
        "w"
    ) as f:

        f.write(
            "=" * 90 + "\n"
        )

        f.write(
            "COURTVISION PART B — MAKE / MISS V1\n"
        )

        f.write(
            "REAL VIDEO EVIDENCE ONLY\n"
        )

        f.write(
            "=" * 90 + "\n\n"
        )

        f.write(
            f"Video: {VIDEO_PATH}\n"
        )

        f.write(
            f"Trajectory CSV: {TRAJECTORY_CSV}\n"
        )

        f.write(
            f"Shot JSON: {SHOT_JSON}\n\n"
        )

        f.write(
            "TRAJECTORY\n"
        )

        f.write(
            "-" * 90 + "\n"
        )

        f.write(
            f"Real observations: {len(points)}\n"
        )

        f.write(
            f"Start frame: {points[0]['frame']}\n"
        )

        f.write(
            f"End frame: {points[-1]['frame']}\n"
        )

        f.write("\n")

        f.write(
            "SHOT DETECTION\n"
        )

        f.write(
            "-" * 90 + "\n"
        )

        f.write(
            f"Shot detected: "
            f"{shot_data.get('shot_detected', False)}\n"
        )

        f.write(
            f"Shot confidence: "
            f"{shot_data.get('confidence_score')}\n"
        )

        f.write("\n")

        f.write(
            "MAKE / MISS\n"
        )

        f.write(
            "-" * 90 + "\n"
        )

        f.write(
            f"Result: {result['result']}\n"
        )

        f.write(
            f"Confidence: {result['confidence']}\n"
        )

        f.write(
            f"Make evidence: {result['make_evidence']}\n"
        )

        f.write(
            f"Miss evidence: {result['miss_evidence']}\n"
        )

        f.write(
            f"Reason: {result['reason']}\n"
        )

        f.write("\n")

        f.write(
            "POST-SHOT OBSERVATIONS\n"
        )

        f.write(
            "-" * 90 + "\n"
        )

        for key, value in result.items():

            f.write(
                f"{key}: {value}\n"
            )

        f.write("\n")

        f.write(
            "EVIDENCE CONTRACT\n"
        )

        f.write(
            "-" * 90 + "\n"
        )

        f.write(
            "Real video only: TRUE\n"
        )

        f.write(
            "Synthetic points: FALSE\n"
        )

        f.write(
            "Interpolation: FALSE\n"
        )

        f.write(
            "Prediction: FALSE\n"
        )

        f.write(
            "Kalman: FALSE\n"
        )

        f.write(
            "Trajectory mutation: FALSE\n"
        )

    # --------------------------------------------------------------------------
    # VIDEO RENDER
    # --------------------------------------------------------------------------

    video_created = render_video(
        points,
        result,
        fps,
        width,
        height,
        total_frames
    )

    cap.release()

    # --------------------------------------------------------------------------
    # FINAL OUTPUT
    # --------------------------------------------------------------------------

    print()
    print("OUTPUT FILES")
    print("-" * 90)

    print(
        f"JSON   : {OUTPUT_JSON}"
    )

    print(
        f"REPORT : {OUTPUT_REPORT}"
    )

    print(
        f"VIDEO  : {OUTPUT_VIDEO}"
    )

    print(
        f"Video created             : "
        f"{str(video_created).upper()}"
    )

    print()
    print("=" * 90)
    print("MAKE / MISS PART B V1 COMPLETE")
    print("=" * 90)


if __name__ == "__main__":
    main()