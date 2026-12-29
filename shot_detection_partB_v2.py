import os
import csv
import json
import math
import re


# ==============================================================================
# COURTVISION PART B — SHOT DETECTION V2
# TRAJECTORY QUALITY-AWARE SHOT CLASSIFICATION
#
# V2 improves on V1 by:
#   - preserving real-observation-only evidence
#   - detecting rise -> apex -> fall
#   - incorporating trajectory fit quality
#   - avoiding automatic 1.000 confidence from binary checks alone
#   - separating "shot detected" from "confidence in shot interpretation"
# ==============================================================================


BASE_DIR = os.path.dirname(os.path.abspath(__file__))

TRAJECTORY_CSV = os.path.join(BASE_DIR, "trajectory_partB_v1.csv")
TRAJECTORY_REPORT = os.path.join(BASE_DIR, "trajectory_partB_v1_report.txt")

OUTPUT_JSON = os.path.join(BASE_DIR, "shot_detection_partB_v2.json")
OUTPUT_REPORT = os.path.join(BASE_DIR, "shot_detection_partB_v2_report.txt")


# ==============================================================================
# LOAD REAL TRAJECTORY POINTS
# ==============================================================================

def load_points(path):

    if not os.path.exists(path):
        raise FileNotFoundError(f"Trajectory CSV not found:\n{path}")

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
                    "y": float(row["y"])
                })

            except Exception:
                continue

    points.sort(key=lambda p: p["frame"])

    return points


# ==============================================================================
# READ TRAJECTORY QUALITY FROM REPORT
# ==============================================================================

def read_trajectory_quality(path):

    metrics = {
        "y_r2": None,
        "y_rmse": None,
        "x_rmse": None,
        "max_gap": None,
        "trajectory_confidence": None
    }

    if not os.path.exists(path):
        return metrics

    with open(path, "r") as f:
        text = f.read()

    patterns = {
        "y_r2": r"Y R²\s*:\s*([0-9.]+)",
        "y_rmse": r"Y RMSE\s*:\s*([0-9.]+)",
        "x_rmse": r"X RMSE\s*:\s*([0-9.]+)",
        "max_gap": r"Maximum frame gap\s*:\s*([0-9.]+)",
        "trajectory_confidence": r"Trajectory confidence\s*:\s*([0-9.]+)"
    }

    for key, pattern in patterns.items():

        match = re.search(pattern, text)

        if match:
            try:
                metrics[key] = float(match.group(1))
            except Exception:
                pass

    return metrics


# ==============================================================================
# MOTION ANALYSIS
# ==============================================================================

def analyze_motion(points):

    if len(points) < 3:
        return {
            "direction_reversals": 0,
            "max_gap": 0
        }

    signs = []
    gaps = []

    for i in range(1, len(points)):

        dy = points[i]["y"] - points[i - 1]["y"]

        gaps.append(
            points[i]["frame"] - points[i - 1]["frame"]
        )

        # Ignore tiny vertical jitter
        if abs(dy) < 1.5:
            continue

        sign = -1 if dy < 0 else 1
        signs.append(sign)

    reversals = 0

    if len(signs) > 1:

        previous = signs[0]

        for sign in signs[1:]:

            if sign != previous:
                reversals += 1
                previous = sign

    return {
        "direction_reversals": reversals,
        "max_gap": max(gaps) if gaps else 0
    }


# ==============================================================================
# MAIN SHOT DETECTION
# ==============================================================================

def detect_shot(points, quality):

    if len(points) < 6:
        return {
            "shot_detected": False,
            "confidence": "LOW",
            "confidence_score": 0.0,
            "reason": "INSUFFICIENT_REAL_TRAJECTORY_OBSERVATIONS"
        }

    start = points[0]
    end = points[-1]

    # In image coordinates, smaller Y means higher in the frame
    apex_index = min(
        range(len(points)),
        key=lambda i: points[i]["y"]
    )

    apex = points[apex_index]

    rise = start["y"] - apex["y"]
    fall = end["y"] - apex["y"]

    duration_frames = end["frame"] - start["frame"]

    motion = analyze_motion(points)

    reversals = motion["direction_reversals"]
    observed_max_gap = motion["max_gap"]

    # ==========================================================================
    # STRUCTURAL EVIDENCE
    # ==========================================================================

    enough_points = len(points) >= 12

    meaningful_rise = rise >= 25.0
    meaningful_fall = fall >= 20.0

    internal_apex = (
        apex_index >= 3
        and apex_index <= len(points) - 4
    )

    # A shot should generally have one dominant rise->fall transition.
    # Allow small jitter around the apex, but reject heavily oscillating motion.
    stable_direction_pattern = reversals <= 3

    acceptable_gaps = observed_max_gap <= 4

    structural_score = 0.0

    if enough_points:
        structural_score += 0.20

    if meaningful_rise:
        structural_score += 0.20

    if meaningful_fall:
        structural_score += 0.20

    if internal_apex:
        structural_score += 0.20

    if stable_direction_pattern:
        structural_score += 0.10

    if acceptable_gaps:
        structural_score += 0.10

    structural_score = min(structural_score, 1.0)

    # ==========================================================================
    # TRAJECTORY QUALITY
    # ==========================================================================

    y_r2 = quality.get("y_r2")

    if y_r2 is None:
        fit_quality = 0.50
        fit_quality_reason = "TRAJECTORY_FIT_METRIC_UNAVAILABLE"

    elif y_r2 >= 0.90:
        fit_quality = 1.00
        fit_quality_reason = "VERY_STRONG_PARABOLIC_FIT"

    elif y_r2 >= 0.75:
        fit_quality = 0.85
        fit_quality_reason = "STRONG_PARABOLIC_FIT"

    elif y_r2 >= 0.55:
        fit_quality = 0.70
        fit_quality_reason = "MODERATE_PARABOLIC_FIT"

    elif y_r2 >= 0.35:
        fit_quality = 0.50
        fit_quality_reason = "WEAK_TO_MODERATE_PARABOLIC_FIT"

    else:
        fit_quality = 0.25
        fit_quality_reason = "WEAK_PARABOLIC_FIT"

    # ==========================================================================
    # FINAL CONFIDENCE
    #
    # Structural evidence is more important than curve fit because:
    # broadcast camera motion and perspective can distort a screen-space parabola.
    # ==========================================================================

    confidence_score = (
        0.75 * structural_score
        +
        0.25 * fit_quality
    )

    confidence_score = max(
        0.0,
        min(1.0, confidence_score)
    )

    # ==========================================================================
    # DECISION
    # ==========================================================================

    shot_detected = (
        enough_points
        and meaningful_rise
        and meaningful_fall
        and internal_apex
        and stable_direction_pattern
        and acceptable_gaps
        and confidence_score >= 0.70
    )

    if confidence_score >= 0.85:
        confidence = "HIGH"

    elif confidence_score >= 0.70:
        confidence = "MEDIUM"

    else:
        confidence = "LOW"

    if shot_detected:

        reason = (
            "AUTHENTICATED_REAL_TRAJECTORY_HAS_RISE_APEX_FALL_PATTERN_"
            "WITH_TRAJECTORY_QUALITY_AWARE_CONFIDENCE"
        )

    else:

        reason = (
            "TRAJECTORY_DOES_NOT_MEET_COMBINED_STRUCTURAL_AND_QUALITY_"
            "REQUIREMENTS"
        )

    return {

        "shot_detected": shot_detected,

        "confidence": confidence,

        "confidence_score": round(
            confidence_score,
            3
        ),

        "reason": reason,

        "start_frame": start["frame"],
        "end_frame": end["frame"],

        "apex_frame": apex["frame"],
        "apex_x": round(apex["x"], 3),
        "apex_y": round(apex["y"], 3),

        "rise_px": round(rise, 3),
        "fall_px": round(fall, 3),

        "pre_apex_observations": apex_index + 1,
        "post_apex_observations": len(points) - apex_index,

        "duration_frames": duration_frames,

        "direction_reversals": reversals,

        "trajectory_fit": {
            "y_r2": y_r2,
            "y_rmse": quality.get("y_rmse"),
            "x_rmse": quality.get("x_rmse"),
            "fit_quality_score": round(fit_quality, 3),
            "fit_quality_reason": fit_quality_reason
        },

        "evidence": {
            "enough_real_points": enough_points,
            "meaningful_rise": meaningful_rise,
            "meaningful_fall": meaningful_fall,
            "internal_apex": internal_apex,
            "stable_direction_pattern": stable_direction_pattern,
            "acceptable_frame_gaps": acceptable_gaps,
            "structural_score": round(structural_score, 3)
        }
    }


# ==============================================================================
# MAIN
# ==============================================================================

def main():

    print("=" * 90)
    print("COURTVISION PART B — SHOT DETECTION V2")
    print("TRAJECTORY QUALITY-AWARE SHOT CLASSIFICATION")
    print("=" * 90)
    print()

    print("Input trajectory:")
    print(TRAJECTORY_CSV)

    print()
    print("Trajectory report:")
    print(TRAJECTORY_REPORT)

    print()

    points = load_points(TRAJECTORY_CSV)
    quality = read_trajectory_quality(TRAJECTORY_REPORT)

    print(f"Real trajectory observations: {len(points)}")

    result = detect_shot(points, quality)

    # ==========================================================================
    # CONSOLE OUTPUT
    # ==========================================================================

    print()
    print("=" * 90)
    print("COURTVISION PART B — SHOT DETECTION V2 RESULT")
    print("=" * 90)

    print()
    print(f"Shot detected              : {str(result['shot_detected']).upper()}")
    print(f"Confidence                 : {result['confidence']}")
    print(f"Confidence score           : {result['confidence_score']:.3f}")

    print()
    print("TRAJECTORY")
    print("-" * 90)

    print(f"Start frame                : {result['start_frame']}")
    print(f"End frame                  : {result['end_frame']}")
    print(f"Apex frame                 : {result['apex_frame']}")
    print(f"Rise                       : {result['rise_px']:.3f}px")
    print(f"Fall                       : {result['fall_px']:.3f}px")
    print(f"Direction reversals        : {result['direction_reversals']}")

    print()
    print("TRAJECTORY QUALITY")
    print("-" * 90)

    fit = result["trajectory_fit"]

    print(f"Y R²                       : {fit['y_r2']}")
    print(f"Y RMSE                     : {fit['y_rmse']}")
    print(f"Fit quality score          : {fit['fit_quality_score']:.3f}")
    print(f"Fit interpretation         : {fit['fit_quality_reason']}")

    print()
    print("EVIDENCE")
    print("-" * 90)

    evidence = result["evidence"]

    for key, value in evidence.items():
        print(f"{key:<28}: {value}")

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
        "stage": "COURTVISION_PART_B_SHOT_DETECTION_V2",
        "input_csv": TRAJECTORY_CSV,
        "input_report": TRAJECTORY_REPORT,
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
        f.write("COURTVISION PART B — SHOT DETECTION V2\n")
        f.write("TRAJECTORY QUALITY-AWARE SHOT CLASSIFICATION\n")
        f.write("=" * 90 + "\n\n")

        f.write(f"Input CSV: {TRAJECTORY_CSV}\n")
        f.write(f"Input report: {TRAJECTORY_REPORT}\n")
        f.write(f"Real trajectory observations: {len(points)}\n\n")

        f.write("RESULT\n")
        f.write("-" * 90 + "\n")

        f.write(f"shot_detected: {result['shot_detected']}\n")
        f.write(f"confidence: {result['confidence']}\n")
        f.write(f"confidence_score: {result['confidence_score']}\n")
        f.write(f"reason: {result['reason']}\n")

        f.write(f"start_frame: {result['start_frame']}\n")
        f.write(f"end_frame: {result['end_frame']}\n")
        f.write(f"apex_frame: {result['apex_frame']}\n")
        f.write(f"rise_px: {result['rise_px']}\n")
        f.write(f"fall_px: {result['fall_px']}\n")
        f.write(f"direction_reversals: {result['direction_reversals']}\n")

        f.write("\nTRAJECTORY QUALITY\n")
        f.write("-" * 90 + "\n")

        for key, value in result["trajectory_fit"].items():
            f.write(f"{key}: {value}\n")

        f.write("\nEVIDENCE\n")
        f.write("-" * 90 + "\n")

        for key, value in result["evidence"].items():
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
    print("OUTPUT FILES")
    print("-" * 90)

    print(f"JSON   : {OUTPUT_JSON}")
    print(f"REPORT : {OUTPUT_REPORT}")

    print()
    print("=" * 90)
    print("SHOT DETECTION PART B V2 COMPLETE")
    print("=" * 90)


if __name__ == "__main__":
    main()