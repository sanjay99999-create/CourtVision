import os
import csv
import json
import math


# ==============================================================================
# COURTVISION PART B — SHOT DETECTION V1
# AUTHENTICATED REAL TRAJECTORY -> SHOT / NOT SHOT
# ==============================================================================


BASE_DIR = os.path.dirname(os.path.abspath(__file__))

TRAJECTORY_CSV = os.path.join(BASE_DIR, "trajectory_partB_v1.csv")
TRAJECTORY_REPORT = os.path.join(BASE_DIR, "trajectory_partB_v1_report.txt")

OUTPUT_JSON = os.path.join(BASE_DIR, "shot_detection_partB_v1.json")
OUTPUT_REPORT = os.path.join(BASE_DIR, "shot_detection_partB_v1_report.txt")


def load_points(path):
    points = []

    if not os.path.exists(path):
        raise FileNotFoundError(f"Trajectory CSV not found:\n{path}")

    with open(path, "r", newline="") as f:
        reader = csv.DictReader(f)

        for row in reader:
            try:
                frame = int(float(row["frame"]))
                x = float(row["x"])
                y = float(row["y"])

                real = str(
                    row.get("real_observation", "TRUE")
                ).strip().upper()

                if real not in ("TRUE", "1", "YES"):
                    continue

                points.append({
                    "frame": frame,
                    "x": x,
                    "y": y
                })

            except Exception:
                continue

    points.sort(key=lambda p: p["frame"])
    return points


def compute_motion(points):
    if len(points) < 3:
        return {
            "segments": [],
            "up_distance": 0.0,
            "down_distance": 0.0,
            "max_gap": 0,
            "reversals": 0
        }

    segments = []

    for i in range(1, len(points)):
        p0 = points[i - 1]
        p1 = points[i]

        dx = p1["x"] - p0["x"]
        dy = p1["y"] - p0["y"]

        frame_gap = p1["frame"] - p0["frame"]

        distance = math.sqrt(dx * dx + dy * dy)

        segments.append({
            "frame0": p0["frame"],
            "frame1": p1["frame"],
            "dx": dx,
            "dy": dy,
            "distance": distance,
            "gap": frame_gap
        })

    max_gap = max(s["gap"] for s in segments)

    return {
        "segments": segments,
        "max_gap": max_gap
    }


def detect_shot(points):
    if len(points) < 6:
        return {
            "shot_detected": False,
            "confidence": "LOW",
            "confidence_score": 0.0,
            "reason": "INSUFFICIENT_REAL_TRAJECTORY_OBSERVATIONS"
        }

    # In image coordinates:
    # smaller Y = higher on screen
    apex_index = min(range(len(points)), key=lambda i: points[i]["y"])

    apex = points[apex_index]

    start = points[0]
    end = points[-1]

    pre_points = points[:apex_index + 1]
    post_points = points[apex_index:]

    # Rise: start Y -> apex Y
    rise = start["y"] - apex["y"]

    # Fall: apex Y -> end Y
    fall = end["y"] - apex["y"]

    # Number of observations on each side
    pre_count = len(pre_points)
    post_count = len(post_points)

    # Frame duration
    duration_frames = end["frame"] - start["frame"]

    # Detect vertical direction signs using meaningful movements
    vertical_signs = []

    for i in range(1, len(points)):
        dy = points[i]["y"] - points[i - 1]["y"]

        # Ignore tiny jitter
        if abs(dy) < 1.0:
            continue

        vertical_signs.append(
            -1 if dy < 0 else 1
        )

    reversals = 0

    if vertical_signs:
        previous = vertical_signs[0]

        for sign in vertical_signs[1:]:
            if sign != previous:
                reversals += 1
                previous = sign

    # --------------------------------------------------------------------------
    # EVIDENCE
    # --------------------------------------------------------------------------

    enough_points = len(points) >= 12
    meaningful_rise = rise >= 25.0
    meaningful_fall = fall >= 20.0

    apex_internal = (
        apex_index >= 3 and
        apex_index <= len(points) - 4
    )

    rise_and_fall = meaningful_rise and meaningful_fall

    shot_pattern = (
        enough_points and
        meaningful_rise and
        meaningful_fall and
        apex_internal
    )

    # --------------------------------------------------------------------------
    # SCORE
    # --------------------------------------------------------------------------

    score = 0.0

    if enough_points:
        score += 0.20

    if meaningful_rise:
        score += 0.20

    if meaningful_fall:
        score += 0.20

    if apex_internal:
        score += 0.20

    if reversals >= 1:
        score += 0.20

    score = min(1.0, score)

    shot_detected = (
        shot_pattern and
        score >= 0.70
    )

    if shot_detected:
        confidence = "HIGH" if score >= 0.85 else "MEDIUM"
        reason = "AUTHENTICATED_REAL_TRAJECTORY_HAS_RISE_APEX_FALL_SHOT_PATTERN"
    else:
        confidence = "LOW"
        reason = "TRAJECTORY_DOES_NOT_MEET_SHOT_PATTERN_REQUIREMENTS"

    return {
        "shot_detected": shot_detected,
        "confidence": confidence,
        "confidence_score": round(score, 3),

        "reason": reason,

        "start_frame": start["frame"],
        "end_frame": end["frame"],

        "apex_frame": apex["frame"],
        "apex_x": round(apex["x"], 3),
        "apex_y": round(apex["y"], 3),

        "rise_px": round(rise, 3),
        "fall_px": round(fall, 3),

        "pre_apex_observations": pre_count,
        "post_apex_observations": post_count,

        "duration_frames": duration_frames,

        "direction_reversals": reversals,

        "evidence": {
            "enough_real_points": enough_points,
            "meaningful_rise": meaningful_rise,
            "meaningful_fall": meaningful_fall,
            "internal_apex": apex_internal,
            "rise_and_fall": rise_and_fall
        }
    }


def main():

    print("=" * 90)
    print("COURTVISION PART B — SHOT DETECTION V1")
    print("AUTHENTICATED REAL TRAJECTORY -> SHOT DETECTION")
    print("=" * 90)
    print()

    print("Input trajectory:")
    print(TRAJECTORY_CSV)
    print()

    points = load_points(TRAJECTORY_CSV)

    print(f"Real trajectory observations: {len(points)}")

    result = detect_shot(points)

    # ==========================================================================
    # CONSOLE OUTPUT
    # ==========================================================================

    print()
    print("=" * 90)
    print("COURTVISION PART B — SHOT DETECTION V1 RESULT")
    print("=" * 90)
    print()

    print(f"Shot detected              : {str(result['shot_detected']).upper()}")
    print(f"Confidence                 : {result['confidence']}")
    print(f"Confidence score           : {result['confidence_score']:.3f}")

    print()
    print("TRAJECTORY")
    print("-" * 90)

    if "start_frame" in result:
        print(f"Start frame                : {result['start_frame']}")
        print(f"End frame                  : {result['end_frame']}")
        print(f"Apex frame                 : {result['apex_frame']}")
        print(f"Rise                       : {result['rise_px']:.3f}px")
        print(f"Fall                       : {result['fall_px']:.3f}px")
        print(f"Direction reversals        : {result['direction_reversals']}")

    print()
    print(f"Reason                     : {result['reason']}")

    print()
    print("MAKE / MISS")
    print("-" * 90)
    print("Result                     : UNKNOWN")
    print("Make/Miss is NOT decided at this stage.")

    # ==========================================================================
    # SAVE JSON
    # ==========================================================================

    output = {
        "stage": "COURTVISION_PART_B_SHOT_DETECTION_V1",
        "input_csv": TRAJECTORY_CSV,
        "real_observations": len(points),
        **result,
        "make_miss": "UNKNOWN",
        "synthetic_points": False,
        "trajectory_mutation": False
    }

    with open(OUTPUT_JSON, "w") as f:
        json.dump(output, f, indent=4)

    # ==========================================================================
    # SAVE REPORT
    # ==========================================================================

    with open(OUTPUT_REPORT, "w") as f:

        f.write("=" * 90 + "\n")
        f.write("COURTVISION PART B — SHOT DETECTION V1\n")
        f.write("=" * 90 + "\n\n")

        f.write(f"Input CSV: {TRAJECTORY_CSV}\n")
        f.write(f"Real trajectory observations: {len(points)}\n\n")

        f.write("RESULT\n")
        f.write("-" * 90 + "\n")

        for key, value in result.items():
            if key != "evidence":
                f.write(f"{key}: {value}\n")

        f.write("\nEVIDENCE\n")
        f.write("-" * 90 + "\n")

        for key, value in result.get("evidence", {}).items():
            f.write(f"{key}: {value}\n")

        f.write("\nMAKE/MISS\n")
        f.write("-" * 90 + "\n")
        f.write("Result: UNKNOWN\n")
        f.write("This stage does not decide make/miss.\n")

        f.write("\nEVIDENCE CONTRACT\n")
        f.write("-" * 90 + "\n")
        f.write("Real observations only: TRUE\n")
        f.write("Synthetic points: FALSE\n")
        f.write("Trajectory mutation: FALSE\n")

    print()
    print()
    print("OUTPUT FILES")
    print("-" * 90)
    print(f"JSON   : {OUTPUT_JSON}")
    print(f"REPORT : {OUTPUT_REPORT}")

    print()
    print("=" * 90)
    print("SHOT DETECTION PART B V1 COMPLETE")
    print("=" * 90)


if __name__ == "__main__":
    main()