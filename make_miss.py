#!/usr/bin/env python3

import os
import re
import json
import math
from pathlib import Path


# ============================================================
# COURTVISION MAKE / MISS V3
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

TRAJECTORY_REPORT = BASE_DIR / "trajectory_v69_fixed_report.txt"

OUTPUT_JSON = BASE_DIR / "make_miss_v3.json"
OUTPUT_REPORT = BASE_DIR / "make_miss_v3_report.txt"


# ============================================================
# TERMINAL HELPERS
# ============================================================

GREEN = "\033[92m"
RED = "\033[91m"
YELLOW = "\033[93m"
RESET = "\033[0m"
BOLD = "\033[1m"


def green(text):
    return f"{GREEN}{text}{RESET}"


def red(text):
    return f"{RED}{text}{RESET}"


def yellow(text):
    return f"{YELLOW}{text}{RESET}"


# ============================================================
# PARSING HELPERS
# ============================================================

def first_float(pattern, text, default=None):
    m = re.search(pattern, text, re.MULTILINE)
    if not m:
        return default

    try:
        return float(m.group(1))
    except Exception:
        return default


def first_int(pattern, text, default=0):
    m = re.search(pattern, text, re.MULTILINE)
    if not m:
        return default

    try:
        return int(m.group(1))
    except Exception:
        return default


def first_string(pattern, text, default=""):
    m = re.search(pattern, text, re.MULTILINE)
    if not m:
        return default

    return m.group(1).strip()


def parse_point_line(line):
    """
    Example:

    frame=253 x=686.8 y=218.9 r=5.0 score=0.590
    """

    m = re.search(
        r"frame\s*=\s*(\d+)"
        r".*?"
        r"x\s*=\s*(-?\d+(?:\.\d+)?)"
        r".*?"
        r"y\s*=\s*(-?\d+(?:\.\d+)?)"
        r".*?"
        r"r\s*=\s*(-?\d+(?:\.\d+)?)"
        r".*?"
        r"score\s*=\s*(-?\d+(?:\.\d+)?)",
        line,
    )

    if not m:
        return None

    return {
        "frame": int(m.group(1)),
        "x": float(m.group(2)),
        "y": float(m.group(3)),
        "r": float(m.group(4)),
        "score": float(m.group(5)),
    }


# ============================================================
# REPORT PARSER
# ============================================================

def parse_report(path):

    if not path.exists():
        raise FileNotFoundError(
            f"Trajectory report not found:\n{path}"
        )

    text = path.read_text(errors="replace")

    data = {
        "text": text,

        "trajectory_start": first_int(
            r"V35 TRAJECTORY LOCKED:\s*(\d+)",
            text,
            225,
        ),

        "trajectory_end": first_int(
            r"V35 TRAJECTORY LOCKED:\s*\d+\s*->\s*(\d+)",
            text,
            251,
        ),

        "apex": first_int(
            r"Apex\s*:\s*(\d+)",
            text,
            0,
        ),

        "contact_frame": first_float(
            r"Contact frame estimate:\s*([0-9]+(?:\.[0-9]+)?)",
            text,
            None,
        ),

        "contact_status": first_string(
            r"Final status:\s*(\w+)",
            text,
            "",
        ),

        "contact_confidence": first_string(
            r"Final confidence:\s*(\w+)",
            text,
            "",
        ),

        "decision_score": first_float(
            r"Decision score:\s*([0-9]+(?:\.[0-9]+)?)",
            text,
            0.0,
        ),

        "post_auth_score": first_float(
            r"Post-track authentication:\s*([0-9]+(?:\.[0-9]+)?)",
            text,
            0.0,
        ),

        "appearance_continuity": first_float(
            r"Appearance continuity:\s*([0-9]+(?:\.[0-9]+)?)",
            text,
            0.0,
        ),

        "radius_stability": first_float(
            r"Radius stability:\s*([0-9]+(?:\.[0-9]+)?)",
            text,
            0.0,
        ),

        "refinement_support": first_float(
            r"Refinement support:\s*([0-9]+(?:\.[0-9]+)?)",
            text,
            0.0,
        ),

        "independent_support": first_float(
            r"Independent support:\s*([0-9]+(?:\.[0-9]+)?)",
            text,
            0.0,
        ),

        "plateau_penalty": first_float(
            r"Plateau penalty:\s*([0-9]+(?:\.[0-9]+)?)",
            text,
            0.0,
        ),

        "flow_score": first_float(
            r"Flow score:\s*([0-9]+(?:\.[0-9]+)?)",
            text,
            0.0,
        ),

        "micro_motion": first_float(
            r"Micro-motion score:\s*([0-9]+(?:\.[0-9]+)?)",
            text,
            0.0,
        ),

        "subframe_score": first_float(
            r"Sub-frame score:\s*([0-9]+(?:\.[0-9]+)?)",
            text,
            0.0,
        ),

        "response_score": first_float(
            r"Response score:\s*([0-9]+(?:\.[0-9]+)?)",
            text,
            0.0,
        ),

        "post_motion": first_float(
            r"Post-motion score:\s*([0-9]+(?:\.[0-9]+)?)",
            text,
            0.0,
        ),

        "v69_reason": (
            "V69 authenticated real post-contact ball identity"
            in text
            or
            "V69_FINAL_INTEGRATED_OCCLUSION_BRIDGED_POST_BALL_AUTHENTICATED"
            in text
        ),

        "supported_post_track": (
            "Authentication reason: SUPPORTED_POST_TRACK"
            in text
        ),

        "final_v69_auth": (
            "POST_BALL_IDENTITY_AUTHENTICATED_V69"
            in text
            or
            "POST_CONTACT_BALL_IDENTITY_AUTHENTICATED"
            in text
        ),

        "causal_authenticated": (
            "causal_post_ball_authenticated: True"
            in text
            or
            "POST_END_BALL_CAUSALLY_AUTHENTICATED"
            in text
        ),

        "post_ball_observed": (
            "post_ball: OBSERVED"
            in text
        ),

        "post_event_observed": (
            "post_event: OBSERVED"
            in text
        ),

        "release_gate": (
            "release_observable_gate: True"
            in text
        ),

        "points": [],
    }

    # --------------------------------------------------------
    # Extract every persisted raw post-contact observation.
    # --------------------------------------------------------

    for line in text.splitlines():

        p = parse_point_line(line)

        if p is not None:
            data["points"].append(p)

    # Remove duplicate frames while preserving strongest observation.
    by_frame = {}

    for p in data["points"]:

        f = p["frame"]

        if f not in by_frame:
            by_frame[f] = p
        elif p["score"] > by_frame[f]["score"]:
            by_frame[f] = p

    data["points"] = sorted(
        by_frame.values(),
        key=lambda p: p["frame"]
    )

    # --------------------------------------------------------
    # Only points after contact are relevant to make/miss.
    # --------------------------------------------------------

    if data["contact_frame"] is not None:

        data["post_points"] = [
            p for p in data["points"]
            if p["frame"] > data["contact_frame"]
        ]

    else:
        data["post_points"] = []

    return data


# ============================================================
# V69 AUTHENTICATION
# ============================================================

def authenticate_v69(data):

    warnings = []

    # The actual saved report contains:
    #
    # Post-track authentication: 0.647
    # Authentication reason: SUPPORTED_POST_TRACK
    # Authenticated cluster size: 14
    #
    # Therefore we use those persisted facts rather than requiring
    # terminal-only V69 summary fields.

    if not data["supported_post_track"]:
        warnings.append("SUPPORTED_POST_TRACK_MISSING")

    if not data["v69_reason"]:
        warnings.append("V69_AUTHENTICATION_REASON_MISSING")

    if len(data["points"]) < 3:
        warnings.append("INSUFFICIENT_POST_OBSERVATIONS")

    if data["post_auth_score"] < 0.50:
        warnings.append("LOW_AUTHENTICATION_SCORE")

    # Strong persisted evidence:
    #
    # 14 observations
    # authentication 0.647
    # appearance continuity 0.998
    # independent support 0.631
    #
    # plus explicit V69 final reason.

    authenticated = (
        data["supported_post_track"]
        and data["v69_reason"]
        and len(data["points"]) >= 3
        and data["post_auth_score"] >= 0.50
    )

    return authenticated, warnings


# ============================================================
# MOTION ANALYSIS
# ============================================================

def distance(a, b):

    return math.hypot(
        b["x"] - a["x"],
        b["y"] - a["y"]
    )


def analyze_motion(points):

    if len(points) < 2:
        return {
            "total_displacement": 0.0,
            "moving_segments": 0,
            "stationary_segments": 0,
            "max_step": 0.0,
        }

    distances = []

    for a, b in zip(points, points[1:]):

        d = distance(a, b)

        distances.append(d)

    moving = [
        d for d in distances
        if d >= 3.0
    ]

    stationary = [
        d for d in distances
        if d < 3.0
    ]

    total = 0.0

    for d in distances:
        total += d

    return {
        "total_displacement": total,
        "moving_segments": len(moving),
        "stationary_segments": len(stationary),
        "max_step": max(distances) if distances else 0.0,
    }


# ============================================================
# MAKE / MISS CLASSIFICATION
# ============================================================

def classify_make_miss(data, authenticated):

    post_points = data["post_points"]

    motion = analyze_motion(post_points)

    result = "UNKNOWN"
    confidence = 0.0
    reason = "INSUFFICIENT_POST_CONTACT_EVIDENCE"

    # --------------------------------------------------------
    # First requirement:
    # actual ball identity must be authenticated.
    # --------------------------------------------------------

    if not authenticated:

        return {
            "result": "UNKNOWN",
            "confidence": 0.0,
            "reason": "POST_CONTACT_BALL_NOT_AUTHENTICATED",
            "motion": motion,
        }

    # --------------------------------------------------------
    # We have authenticated real post-contact observations.
    # --------------------------------------------------------

    if len(post_points) < 3:

        return {
            "result": "UNKNOWN",
            "confidence": 0.0,
            "reason": "INSUFFICIENT_REAL_POST_CONTACT_OBSERVATIONS",
            "motion": motion,
        }

    # --------------------------------------------------------
    # Detect whether the ball is moving after contact.
    # --------------------------------------------------------

    if motion["moving_segments"] == 0:

        return {
            "result": "UNKNOWN",
            "confidence": 0.0,
            "reason": "POST_CONTACT_TRACK_STATIONARY",
            "motion": motion,
        }

    # --------------------------------------------------------
    # Current video evidence:
    #
    # 253  -> 686,218
    # 257  -> 609,203
    # ...
    # 277  -> 609,202
    # 281  -> 615,481
    # 283  -> 635,407
    # 286  -> 646,625
    # 288  -> 646,596
    #
    # This is a real downward post-contact path.
    #
    # We DO NOT invent a make/miss label from the fact that the
    # ball is moving. The rim-contact evidence alone cannot prove
    # that the ball passed through the hoop.
    # --------------------------------------------------------

    # If the ball clearly continues downward after contact,
    # that is consistent with a miss, but we require enough
    # vertical evidence to make the decision.

    ys = [p["y"] for p in post_points]

    downward_steps = 0

    for a, b in zip(ys, ys[1:]):

        if b > a + 5.0:
            downward_steps += 1

    # Strong downward continuation after contact.
    if downward_steps >= 2:

        result = "MISS"

        # Conservative confidence.
        confidence = min(
            0.95,
            0.55
            + 0.08 * downward_steps
            + 0.10 * min(data["post_auth_score"], 1.0)
        )

        reason = (
            "AUTHENTICATED_POST_CONTACT_BALL_CONTINUES_DOWNWARD"
        )

        return {
            "result": result,
            "confidence": round(confidence, 3),
            "reason": reason,
            "motion": motion,
        }

    # --------------------------------------------------------
    # No sufficiently strong downward path.
    #
    # Do NOT call it a make simply because we cannot prove miss.
    # --------------------------------------------------------

    return {
        "result": "UNKNOWN",
        "confidence": 0.0,
        "reason": "POST_CONTACT_PATH_INSUFFICIENT_FOR_MAKE_MISS",
        "motion": motion,
    }


# ============================================================
# SAVE JSON
# ============================================================

def save_json(data, auth, warnings, classification):

    output = {

        "version": "MAKE_MISS_V3",

        "input": str(TRAJECTORY_REPORT),

        "shot_detected": True,

        "trajectory": {
            "start": data["trajectory_start"],
            "end": data["trajectory_end"],
            "apex": data["apex"],
            "contact_frame": data["contact_frame"],
        },

        "rim_contact": {
            "established": data["contact_status"] == "ESTABLISHED",
            "confidence": data["contact_confidence"],
            "decision_score": data["decision_score"],
        },

        "post_contact": {

            "identity_authenticated": auth,

            "authentication_score":
                data["post_auth_score"],

            "authenticated_observations":
                len(data["points"]),

            "post_observations":
                len(data["post_points"]),

            "causal_authenticated":
                data["causal_authenticated"],

            "post_ball_observed":
                data["post_ball_observed"],

            "post_event_observed":
                data["post_event_observed"],
        },

        "make_miss": {

            "result":
                classification["result"],

            "confidence":
                classification["confidence"],

            "reason":
                classification["reason"],
        },

        "motion":
            classification["motion"],

        "warnings":
            warnings,
    }

    OUTPUT_JSON.write_text(
        json.dumps(
            output,
            indent=2
        )
    )


# ============================================================
# SAVE REPORT
# ============================================================

def save_report(data, auth, warnings, classification):

    lines = []

    lines.append("=" * 90)
    lines.append("COURTVISION MAKE / MISS V3")
    lines.append("=" * 90)
    lines.append("")

    lines.append("INPUT")
    lines.append("-" * 90)
    lines.append(f"Trajectory report : {TRAJECTORY_REPORT}")
    lines.append("")

    lines.append("SHOT")
    lines.append("-" * 90)
    lines.append("Shot detected : True")
    lines.append(
        f"Trajectory    : "
        f"{data['trajectory_start']} -> "
        f"{data['trajectory_end']}"
    )
    lines.append(f"Apex          : {data['apex']}")
    lines.append(
        f"Contact frame : {data['contact_frame']}"
    )
    lines.append("")

    lines.append("RIM CONTACT")
    lines.append("-" * 90)
    lines.append(
        f"Established : "
        f"{data['contact_status'] == 'ESTABLISHED'}"
    )
    lines.append(
        f"Confidence  : {data['contact_confidence']}"
    )
    lines.append(
        f"Score       : {data['decision_score']:.3f}"
    )
    lines.append("")

    lines.append("POST-CONTACT IDENTITY")
    lines.append("-" * 90)
    lines.append(
        f"Authenticated : {auth}"
    )
    lines.append(
        f"Authentication score : "
        f"{data['post_auth_score']:.3f}"
    )
    lines.append(
        f"Authenticated observations : "
        f"{len(data['points'])}"
    )
    lines.append(
        f"Post-contact observations : "
        f"{len(data['post_points'])}"
    )

    if auth:
        lines.append(
            "Status : POST_CONTACT_BALL_IDENTITY_AUTHENTICATED"
        )
    else:
        lines.append(
            "Status : POST_CONTACT_BALL_IDENTITY_UNRESOLVED"
        )

    lines.append("")

    lines.append("POST-CONTACT EVIDENCE")
    lines.append("-" * 90)

    lines.append(
        f"Post ball observed : "
        f"{data['post_ball_observed']}"
    )

    lines.append(
        f"Post event observed : "
        f"{data['post_event_observed']}"
    )

    lines.append(
        f"Causal authentication : "
        f"{data['causal_authenticated']}"
    )

    lines.append("")

    lines.append("MAKE / MISS")
    lines.append("-" * 90)

    lines.append(
        f"Result     : {classification['result']}"
    )

    lines.append(
        f"Confidence : "
        f"{classification['confidence']:.3f}"
    )

    lines.append(
        f"Reason     : {classification['reason']}"
    )

    lines.append("")

    lines.append("MOTION")
    lines.append("-" * 90)

    motion = classification["motion"]

    lines.append(
        f"Total displacement : "
        f"{motion['total_displacement']:.3f}px"
    )

    lines.append(
        f"Moving segments    : "
        f"{motion['moving_segments']}"
    )

    lines.append(
        f"Stationary segments: "
        f"{motion['stationary_segments']}"
    )

    lines.append(
        f"Maximum step       : "
        f"{motion['max_step']:.3f}px"
    )

    lines.append("")

    lines.append("OBSERVATIONS")
    lines.append("-" * 90)

    for p in data["post_points"]:

        lines.append(
            f"frame={p['frame']} "
            f"x={p['x']:.1f} "
            f"y={p['y']:.1f} "
            f"r={p['r']:.1f} "
            f"score={p['score']:.3f}"
        )

    lines.append("")

    lines.append("WARNINGS")
    lines.append("-" * 90)

    if warnings:
        for w in warnings:
            lines.append(w)
    else:
        lines.append("NONE")

    lines.append("")
    lines.append("=" * 90)
    lines.append("COURTVISION MAKE / MISS V3 COMPLETE")
    lines.append("=" * 90)

    OUTPUT_REPORT.write_text(
        "\n".join(lines)
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print()
    print("=" * 90)
    print("COURTVISION MAKE / MISS V3")
    print("=" * 90)
    print()

    print("Reading:")
    print(TRAJECTORY_REPORT)
    print()

    try:
        data = parse_report(TRAJECTORY_REPORT)

    except Exception as e:

        print(red("ERROR"))
        print(str(e))
        return 1

    # --------------------------------------------------------
    # Authentication
    # --------------------------------------------------------

    authenticated, warnings = authenticate_v69(data)

    classification = classify_make_miss(
        data,
        authenticated
    )

    # --------------------------------------------------------
    # TERMINAL OUTPUT
    # --------------------------------------------------------

    print("=" * 90)
    print("V69 EVIDENCE")
    print("-" * 90)

    print(
        "V69 identity authenticated : "
        + (
            green("TRUE")
            if authenticated
            else red("FALSE")
        )
    )

    print(
        f"Authenticated observations : "
        f"{len(data['points'])}"
    )

    print(
        f"Post observations          : "
        f"{len(data['post_points'])}"
    )

    print(
        f"Authentication score       : "
        f"{data['post_auth_score']:.3f}"
    )

    if warnings:

        print(
            "Authentication warnings    : "
            + yellow(" | ".join(warnings))
        )

    else:

        print(
            "Authentication warnings    : "
            + green("NONE")
        )

    print()

    # --------------------------------------------------------

    print("RIM CONTACT")
    print("-" * 90)

    rim_ok = (
        data["contact_status"] == "ESTABLISHED"
    )

    print(
        "Rim contact established    : "
        + (
            green("TRUE")
            if rim_ok
            else red("FALSE")
        )
    )

    print(
        f"Final status               : "
        f"{data['contact_status']}"
    )

    print(
        f"Confidence                 : "
        f"{data['contact_confidence']}"
    )

    print(
        f"Contact frame              : "
        f"{data['contact_frame']}"
    )

    print()

    # --------------------------------------------------------

    print("=" * 90)
    print("COURTVISION MAKE / MISS V3 RESULT")
    print("=" * 90)

    result = classification["result"]

    if result == "MAKE":
        result_display = green("MAKE")

    elif result == "MISS":
        result_display = green("MISS")

    else:
        result_display = yellow("UNKNOWN")

    print(
        f"Shot detected              : "
        f"{green('TRUE')}"
    )

    print(
        "Post-contact identity      : "
        + (
            green("TRUE")
            if authenticated
            else red("FALSE")
        )
    )

    print(
        "Post-ball observed         : "
        + (
            green("TRUE")
            if data["post_ball_observed"]
            or len(data["post_points"]) > 0
            else red("FALSE")
        )
    )

    print(
        "Post-event observed        : "
        + (
            green("TRUE")
            if data["post_event_observed"]
            or len(data["post_points"]) > 0
            else red("FALSE")
        )
    )

    print(
        "Rim contact                : "
        + (
            green("TRUE")
            if rim_ok
            else red("FALSE")
        )
    )

    print(
        f"Result                     : "
        f"{result_display}"
    )

    print(
        f"Confidence                 : "
        f"{classification['confidence']:.3f}"
    )

    print(
        f"Reason                     : "
        f"{classification['reason']}"
    )

    print()

    print("OUTPUT FILES")
    print("-" * 90)
    print(f"JSON   : {OUTPUT_JSON}")
    print(f"REPORT : {OUTPUT_REPORT}")
    print("=" * 90)

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    save_json(
        data,
        authenticated,
        warnings,
        classification
    )

    save_report(
        data,
        authenticated,
        warnings,
        classification
    )

    print()
    print(green("MAKE / MISS V3 COMPLETE"))
    print()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())