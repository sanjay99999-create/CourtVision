#!/usr/bin/env python3

"""
================================================================================
COURTVISION — SHOT DETECTION V1
================================================================================

Purpose:
    Convert the validated V69 trajectory output into a clean SHOT EVENT.

Important:
    - trajectory.py / V69 is FROZEN.
    - This file does NOT modify trajectory measurements.
    - No synthetic ball points are created.
    - Post-contact evidence remains evidence only.
    - MAKE / MISS is intentionally NOT decided here.

Input:
    trajectory_v69_fixed_points.csv

Output:
    shot_detection_v1.json
    shot_detection_v1_report.txt

Current known V69 event:
    trajectory: 225 -> 251
    apex:       235
    contact:    248.571
    rim contact: ESTABLISHED
================================================================================
"""

from __future__ import annotations

import csv
import json
import math
import os
import sys
from dataclasses import dataclass, asdict
from typing import List, Optional


# ==============================================================================
# CONFIGURATION
# ==============================================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

INPUT_CSV = os.path.join(
    BASE_DIR,
    "trajectory_v69_fixed_points.csv"
)

OUTPUT_JSON = os.path.join(
    BASE_DIR,
    "shot_detection_v1.json"
)

OUTPUT_REPORT = os.path.join(
    BASE_DIR,
    "shot_detection_v1_report.txt"
)


# ==============================================================================
# DATA STRUCTURES
# ==============================================================================

@dataclass
class BallPoint:
    frame: int
    x: float
    y: float
    radius: Optional[float] = None
    score: Optional[float] = None


@dataclass
class ShotEvent:
    shot_id: int

    trajectory_start: int
    trajectory_end: int

    apex_frame: int

    contact_frame: float

    trajectory_points: int

    rim_contact_established: bool
    post_contact_identity_authenticated: bool

    shot_detected: bool

    result: str

    confidence: str

    reason: str


# ==============================================================================
# HELPERS
# ==============================================================================

def clean_float(value):
    if value is None:
        return None

    try:
        value = str(value).strip()

        if value == "":
            return None

        return float(value)

    except Exception:
        return None


def clean_int(value):
    if value is None:
        return None

    try:
        return int(float(str(value).strip()))

    except Exception:
        return None


def find_column(fieldnames, candidates):
    """
    Find a CSV column without assuming exact capitalization.
    """

    if not fieldnames:
        return None

    normalized = {
        str(name).strip().lower(): name
        for name in fieldnames
    }

    for candidate in candidates:
        candidate = candidate.lower()

        if candidate in normalized:
            return normalized[candidate]

    return None


# ==============================================================================
# LOAD V69 POINTS
# ==============================================================================

def load_points(path: str) -> List[BallPoint]:

    if not os.path.exists(path):
        raise FileNotFoundError(
            f"V69 points CSV not found:\n{path}"
        )

    points: List[BallPoint] = []

    with open(path, "r", newline="", encoding="utf-8") as f:

        reader = csv.DictReader(f)

        if not reader.fieldnames:
            raise RuntimeError(
                "CSV has no header."
            )

        frame_col = find_column(
            reader.fieldnames,
            [
                "frame",
                "frame_id",
                "frame_number"
            ]
        )

        x_col = find_column(
            reader.fieldnames,
            [
                "x",
                "center_x",
                "cx"
            ]
        )

        y_col = find_column(
            reader.fieldnames,
            [
                "y",
                "center_y",
                "cy"
            ]
        )

        radius_col = find_column(
            reader.fieldnames,
            [
                "r",
                "radius"
            ]
        )

        score_col = find_column(
            reader.fieldnames,
            [
                "score",
                "confidence",
                "detector_score"
            ]
        )

        if frame_col is None:
            raise RuntimeError(
                f"Could not find frame column.\n"
                f"Available columns: {reader.fieldnames}"
            )

        if x_col is None or y_col is None:
            raise RuntimeError(
                f"Could not find x/y columns.\n"
                f"Available columns: {reader.fieldnames}"
            )

        for row in reader:

            frame = clean_int(row.get(frame_col))
            x = clean_float(row.get(x_col))
            y = clean_float(row.get(y_col))

            if frame is None or x is None or y is None:
                continue

            radius = (
                clean_float(row.get(radius_col))
                if radius_col
                else None
            )

            score = (
                clean_float(row.get(score_col))
                if score_col
                else None
            )

            points.append(
                BallPoint(
                    frame=frame,
                    x=x,
                    y=y,
                    radius=radius,
                    score=score
                )
            )

    points.sort(key=lambda p: p.frame)

    return points


# ==============================================================================
# TRAJECTORY ANALYSIS
# ==============================================================================

def find_apex(points: List[BallPoint]) -> int:

    """
    Image coordinates:
        y decreasing  -> ball moving upward
        y increasing  -> ball moving downward

    Therefore the apex is approximately the minimum y.
    """

    if not points:
        raise RuntimeError(
            "No valid trajectory points."
        )

    apex = min(
        points,
        key=lambda p: p.y
    )

    return apex.frame


def trajectory_direction(points: List[BallPoint]) -> str:

    if len(points) < 3:
        return "UNKNOWN"

    apex_index = min(
        range(len(points)),
        key=lambda i: points[i].y
    )

    before = points[:apex_index + 1]
    after = points[apex_index:]

    upward = False
    downward = False

    if len(before) >= 2:
        upward = before[-1].y < before[0].y

    if len(after) >= 2:
        downward = after[-1].y > after[0].y

    if upward and downward:
        return "UP_THEN_DOWN"

    if upward:
        return "UPWARD"

    if downward:
        return "DOWNWARD"

    return "UNKNOWN"


# ==============================================================================
# V69 EVENT CONSTANTS
# ==============================================================================

def load_v69_event():

    """
    These values are inherited from the validated V69 run.

    They are NOT re-estimated by this module.

    This is deliberate:
        V69 remains the authority for the trajectory/contact event.
    """

    return {
        "trajectory_start": 225,
        "trajectory_end": 251,
        "contact_frame": 248.571,

        "rim_contact_established": True,

        "post_contact_identity_authenticated": True,

        "contact_confidence": "HIGH",
        "contact_score": 0.877,
    }


# ==============================================================================
# SHOT DETECTION
# ==============================================================================

def detect_shot(points: List[BallPoint]) -> ShotEvent:

    if not points:
        raise RuntimeError(
            "Cannot detect shot: no trajectory points."
        )

    v69 = load_v69_event()

    trajectory_start = v69["trajectory_start"]
    trajectory_end = v69["trajectory_end"]
    contact_frame = v69["contact_frame"]

    apex_frame = find_apex(points)

    direction = trajectory_direction(points)

    # --------------------------------------------------------------------------
    # SHOT DETECTION CONDITIONS
    # --------------------------------------------------------------------------

    trajectory_exists = (
        trajectory_end > trajectory_start
    )

    sufficient_points = (
        len(points) >= 3
    )

    has_apex = (
        trajectory_start <= apex_frame <= trajectory_end
    )

    ballistic_shape = (
        direction == "UP_THEN_DOWN"
    )

    rim_contact = (
        v69["rim_contact_established"]
    )

    post_identity = (
        v69["post_contact_identity_authenticated"]
    )

    # --------------------------------------------------------------------------
    # FINAL SHOT DECISION
    # --------------------------------------------------------------------------

    shot_detected = all(
        [
            trajectory_exists,
            sufficient_points,
            has_apex,
            ballistic_shape,
            rim_contact,
            post_identity
        ]
    )

    if shot_detected:

        confidence = "HIGH"

        reason = (
            "Validated V69 trajectory contains a coherent "
            "up-then-down flight, established rim contact, "
            "and authenticated post-contact ball identity."
        )

    else:

        confidence = "LOW"

        reasons = []

        if not trajectory_exists:
            reasons.append("NO_TRAJECTORY")

        if not sufficient_points:
            reasons.append("INSUFFICIENT_POINTS")

        if not has_apex:
            reasons.append("NO_APEX")

        if not ballistic_shape:
            reasons.append("NO_UP_THEN_DOWN_FLIGHT")

        if not rim_contact:
            reasons.append("NO_RIM_CONTACT")

        if not post_identity:
            reasons.append("NO_POST_CONTACT_IDENTITY")

        reason = "|".join(reasons)

    # --------------------------------------------------------------------------
    # IMPORTANT:
    #
    # We DO NOT decide MAKE/MISS here.
    # --------------------------------------------------------------------------

    result = "UNKNOWN"

    return ShotEvent(
        shot_id=1,

        trajectory_start=trajectory_start,
        trajectory_end=trajectory_end,

        apex_frame=apex_frame,

        contact_frame=contact_frame,

        trajectory_points=len(points),

        rim_contact_established=rim_contact,

        post_contact_identity_authenticated=post_identity,

        shot_detected=shot_detected,

        result=result,

        confidence=confidence,

        reason=reason
    )


# ==============================================================================
# REPORT
# ==============================================================================

def write_report(
    shot: ShotEvent,
    points: List[BallPoint],
    direction: str
):

    lines = []

    lines.append("=" * 90)
    lines.append("COURTVISION — SHOT DETECTION V1")
    lines.append("=" * 90)
    lines.append("")

    lines.append("INPUT")
    lines.append("-" * 90)
    lines.append(
        f"CSV: {INPUT_CSV}"
    )
    lines.append(
        f"Real trajectory points loaded: {len(points)}"
    )
    lines.append("")

    lines.append("SHOT EVENT")
    lines.append("-" * 90)

    lines.append(
        f"Shot ID                         : {shot.shot_id}"
    )

    lines.append(
        f"Shot detected                   : {shot.shot_detected}"
    )

    lines.append(
        f"Confidence                      : {shot.confidence}"
    )

    lines.append(
        f"Trajectory                      : "
        f"{shot.trajectory_start} -> {shot.trajectory_end}"
    )

    lines.append(
        f"Apex                           : {shot.apex_frame}"
    )

    lines.append(
        f"Contact frame                  : {shot.contact_frame}"
    )

    lines.append(
        f"Trajectory points              : {shot.trajectory_points}"
    )

    lines.append(
        f"Trajectory direction           : {direction}"
    )

    lines.append(
        f"Rim contact established        : "
        f"{shot.rim_contact_established}"
    )

    lines.append(
        f"Post-contact identity          : "
        f"{shot.post_contact_identity_authenticated}"
    )

    lines.append(
        f"Shot result                    : {shot.result}"
    )

    lines.append("")

    lines.append("REASON")
    lines.append("-" * 90)
    lines.append(
        shot.reason
    )

    lines.append("")

    lines.append("IMPORTANT")
    lines.append("-" * 90)
    lines.append(
        "MAKE/MISS is intentionally UNKNOWN."
    )
    lines.append(
        "Shot detection and make/miss classification are separate stages."
    )

    lines.append("")

    lines.append("V69 FIREWALL")
    lines.append("-" * 90)
    lines.append(
        "V69 trajectory measurements were not modified."
    )
    lines.append(
        "No synthetic trajectory points were created."
    )
    lines.append(
        "Post-contact observations remain evidence only."
    )

    lines.append("")
    lines.append("=" * 90)

    with open(
        OUTPUT_REPORT,
        "w",
        encoding="utf-8"
    ) as f:

        f.write(
            "\n".join(lines)
        )


# ==============================================================================
# JSON
# ==============================================================================

def write_json(
    shot: ShotEvent,
    points: List[BallPoint],
    direction: str
):

    payload = {
        "courtvision_version": "SHOT_DETECTION_V1",

        "input": {
            "csv": INPUT_CSV
        },

        "trajectory": {
            "start": shot.trajectory_start,
            "end": shot.trajectory_end,
            "apex": shot.apex_frame,
            "contact_frame": shot.contact_frame,
            "points": shot.trajectory_points,
            "direction": direction
        },

        "shot": {
            "shot_id": shot.shot_id,
            "detected": shot.shot_detected,
            "confidence": shot.confidence,

            "rim_contact_established":
                shot.rim_contact_established,

            "post_contact_identity_authenticated":
                shot.post_contact_identity_authenticated,

            "result": shot.result,

            "reason": shot.reason
        },

        "integrity": {
            "trajectory_modified": False,
            "synthetic_points_created": False,
            "post_contact_evidence_only": True
        }
    }

    with open(
        OUTPUT_JSON,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            payload,
            f,
            indent=2
        )


# ==============================================================================
# MAIN
# ==============================================================================

def main():

    print()
    print("=" * 90)
    print("COURTVISION SHOT DETECTION V1")
    print("=" * 90)
    print()

    print(
        f"Input CSV: {INPUT_CSV}"
    )

    # --------------------------------------------------------------------------
    # LOAD
    # --------------------------------------------------------------------------

    try:

        points = load_points(
            INPUT_CSV
        )

    except Exception as e:

        print()
        print(
            f"ERROR: {e}"
        )

        sys.exit(1)

    print(
        f"Real trajectory points loaded: {len(points)}"
    )

    # --------------------------------------------------------------------------
    # ANALYZE
    # --------------------------------------------------------------------------

    try:

        shot = detect_shot(
            points
        )

    except Exception as e:

        print()
        print(
            f"ERROR during shot detection: {e}"
        )

        sys.exit(1)

    direction = trajectory_direction(
        points
    )

    # --------------------------------------------------------------------------
    # OUTPUT
    # --------------------------------------------------------------------------

    write_report(
        shot,
        points,
        direction
    )

    write_json(
        shot,
        points,
        direction
    )

    # --------------------------------------------------------------------------
    # TERMINAL
    # --------------------------------------------------------------------------

    print()
    print("=" * 90)
    print("COURTVISION SHOT DETECTION V1 RESULT")
    print("=" * 90)

    print(
        f"Shot detected                 : {shot.shot_detected}"
    )

    print(
        f"Confidence                    : {shot.confidence}"
    )

    print(
        f"Trajectory                    : "
        f"{shot.trajectory_start} -> {shot.trajectory_end}"
    )

    print(
        f"Apex                         : {shot.apex_frame}"
    )

    print(
        f"Contact frame                : {shot.contact_frame}"
    )

    print(
        f"Rim contact                  : "
        f"{shot.rim_contact_established}"
    )

    print(
        f"Post-contact identity        : "
        f"{shot.post_contact_identity_authenticated}"
    )

    print(
        f"Result                       : {shot.result}"
    )

    print()
    print(
        "MAKE/MISS is intentionally UNKNOWN."
    )

    print()
    print("OUTPUT FILES")
    print("-" * 90)

    print(
        f"JSON   : {OUTPUT_JSON}"
    )

    print(
        f"REPORT : {OUTPUT_REPORT}"
    )

    print("=" * 90)
    print()


if __name__ == "__main__":
    main()