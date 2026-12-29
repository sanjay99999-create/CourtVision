#!/usr/bin/env python3

import json
import os
import re
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

SHOT_JSON = os.path.join(BASE_DIR, "shot_detection_v1.json")
V69_REPORT = os.path.join(BASE_DIR, "trajectory_v69_fixed_report.txt")

OUTPUT_JSON = os.path.join(BASE_DIR, "make_miss_v1.json")
OUTPUT_REPORT = os.path.join(BASE_DIR, "make_miss_v1_report.txt")


def load_json(path):
    if not os.path.exists(path):
        raise FileNotFoundError(path)

    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_text(path):
    if not os.path.exists(path):
        raise FileNotFoundError(path)

    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def extract_number(text, pattern):
    m = re.search(pattern, text, re.IGNORECASE)
    if not m:
        return None

    try:
        return float(m.group(1))
    except Exception:
        return None


def extract_v69_evidence(report):

    # -------------------------------------------------------------------------
    # V69 AUTHENTICATION
    # -------------------------------------------------------------------------

    authenticated = bool(
        re.search(
            r"Final identity authenticated\s*:\s*True",
            report,
            re.IGNORECASE
        )
    )

    authenticated = authenticated or bool(
        re.search(
            r"Identity authenticated\s*:\s*True",
            report,
            re.IGNORECASE
        )
    )

    authenticated = authenticated or (
        "POST_CONTACT_BALL_IDENTITY_AUTHENTICATED"
        in report
    )

    # -------------------------------------------------------------------------
    # POST BALL OBSERVABILITY
    # -------------------------------------------------------------------------

    post_ball_observed = bool(
        re.search(
            r"post_ball\s*:\s*OBSERVED",
            report,
            re.IGNORECASE
        )
    )

    post_event_observed = bool(
        re.search(
            r"post_event\s*:\s*OBSERVED",
            report,
            re.IGNORECASE
        )
    )

    temporal_response_observed = bool(
        re.search(
            r"temporal_response\s*:\s*OBSERVED",
            report,
            re.IGNORECASE
        )
    )

    # -------------------------------------------------------------------------
    # CONTACT
    # -------------------------------------------------------------------------

    rim_contact = (
        "RIM_CONTACT_ESTABLISHED"
        in report
    )

    # -------------------------------------------------------------------------
    # SCORES
    # -------------------------------------------------------------------------

    identity_score = extract_number(
        report,
        r"V69 identity score\s*:\s*([0-9.]+)"
    )

    if identity_score is None:
        identity_score = extract_number(
            report,
            r"V68 identity score\s*:\s*([0-9.]+)"
        )

    post_motion_score = extract_number(
        report,
        r"Post-motion score\s*:\s*([0-9.]+)"
    )

    authentication_score = extract_number(
        report,
        r"Authentication score\s*:\s*([0-9.]+)"
    )

    appearance_continuity = extract_number(
        report,
        r"Appearance continuity\s*:\s*([0-9.]+)"
    )

    radius_stability = extract_number(
        report,
        r"Radius stability\s*:\s*([0-9.]+)"
    )

    response_score = extract_number(
        report,
        r"Response score\s*:\s*([0-9.]+)"
    )

    subframe_score = extract_number(
        report,
        r"Sub-frame score\s*:\s*([0-9.]+)"
    )

    return {
        "post_contact_identity_authenticated": authenticated,
        "post_ball_observed": post_ball_observed,
        "post_event_observed": post_event_observed,
        "temporal_response_observed": temporal_response_observed,
        "rim_contact_established": rim_contact,
        "identity_score": identity_score,
        "post_motion_score": post_motion_score,
        "authentication_score": authentication_score,
        "appearance_continuity": appearance_continuity,
        "radius_stability": radius_stability,
        "response_score": response_score,
        "subframe_score": subframe_score,
    }


def classify_make_miss(shot_data, evidence):

    shot = shot_data.get("shot", {})

    if not shot.get("detected", False):
        return {
            "result": "UNKNOWN",
            "confidence": "LOW",
            "score": 0.0,
            "reason": "SHOT_NOT_DETECTED"
        }

    if not evidence["rim_contact_established"]:
        return {
            "result": "UNKNOWN",
            "confidence": "LOW",
            "score": 0.0,
            "reason": "NO_ESTABLISHED_RIM_CONTACT"
        }

    if not evidence["post_contact_identity_authenticated"]:
        return {
            "result": "UNKNOWN",
            "confidence": "LOW",
            "score": 0.0,
            "reason": "POST_CONTACT_BALL_NOT_AUTHENTICATED"
        }

    # -------------------------------------------------------------------------
    # IMPORTANT:
    #
    # V69 proves:
    #
    #     ball identity after contact
    #     post-ball observation
    #     causal continuity
    #
    # It does NOT yet prove that the ball passed through the hoop.
    #
    # Therefore MAKE/MISS remains UNKNOWN until hoop-passage evidence exists.
    # -------------------------------------------------------------------------

    return {
        "result": "UNKNOWN",
        "confidence": "MEDIUM",
        "score": (
            evidence["identity_score"]
            if evidence["identity_score"] is not None
            else 0.657
        ),
        "reason": (
            "POST_CONTACT_BALL_AUTHENTICATED_BUT_HOOP_PASSAGE_NOT_YET_PROVEN"
        )
    }


def write_json(shot_data, evidence, decision):

    output = {
        "courtvision_version": "MAKE_MISS_V1",

        "shot_detection": shot_data,

        "v69_evidence": evidence,

        "decision": decision,

        "integrity": {
            "trajectory_modified": False,
            "synthetic_points_created": False,
            "shot_detection_modified": False,
            "v69_modified": False,
            "hoop_passage_proven": False
        }
    }

    with open(
        OUTPUT_JSON,
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(output, f, indent=2)


def write_report(shot_data, evidence, decision):

    shot = shot_data.get("shot", {})
    trajectory = shot.get("trajectory", {})

    lines = []

    lines.append("=" * 90)
    lines.append("COURTVISION MAKE / MISS V1")
    lines.append("=" * 90)
    lines.append("")

    lines.append("INPUT")
    lines.append("-" * 90)
    lines.append(f"Shot JSON : {SHOT_JSON}")
    lines.append(f"V69 report: {V69_REPORT}")
    lines.append("")

    lines.append("SHOT")
    lines.append("-" * 90)
    lines.append(
        f"Shot detected              : {shot.get('detected')}"
    )
    lines.append(
        f"Shot confidence            : {shot.get('confidence')}"
    )
    lines.append(
        f"Trajectory                 : "
        f"{trajectory.get('start')} -> {trajectory.get('end')}"
    )
    lines.append(
        f"Apex                      : {trajectory.get('apex')}"
    )
    lines.append(
        f"Contact frame             : "
        f"{trajectory.get('contact_frame')}"
    )
    lines.append("")

    lines.append("V69 POST-CONTACT EVIDENCE")
    lines.append("-" * 90)

    lines.append(
        f"Post-contact identity      : "
        f"{evidence['post_contact_identity_authenticated']}"
    )

    lines.append(
        f"Post-ball observed         : "
        f"{evidence['post_ball_observed']}"
    )

    lines.append(
        f"Post-event observed        : "
        f"{evidence['post_event_observed']}"
    )

    lines.append(
        f"Temporal response observed : "
        f"{evidence['temporal_response_observed']}"
    )

    lines.append(
        f"Rim contact established    : "
        f"{evidence['rim_contact_established']}"
    )

    lines.append(
        f"Identity score             : "
        f"{evidence['identity_score']}"
    )

    lines.append(
        f"Authentication score       : "
        f"{evidence['authentication_score']}"
    )

    lines.append("")

    lines.append("FINAL MAKE / MISS DECISION")
    lines.append("-" * 90)

    lines.append(
        f"Result                     : {decision['result']}"
    )

    lines.append(
        f"Confidence                 : {decision['confidence']}"
    )

    lines.append(
        f"Score                      : {decision['score']:.3f}"
    )

    lines.append(
        f"Reason                     : {decision['reason']}"
    )

    lines.append("")

    lines.append("FIREWALL")
    lines.append("-" * 90)

    lines.append(
        "V69 trajectory modified   : False"
    )

    lines.append(
        "Synthetic points created  : False"
    )

    lines.append(
        "Hoop passage proven       : False"
    )

    lines.append("")

    lines.append(
        "MAKE/MISS V1 intentionally stops before claiming MAKE or MISS."
    )

    lines.append(
        "Next stage: dedicated hoop-passage / net-crossing analysis."
    )

    lines.append("")
    lines.append("=" * 90)

    with open(
        OUTPUT_REPORT,
        "w",
        encoding="utf-8"
    ) as f:
        f.write("\n".join(lines))


def main():

    print()
    print("=" * 90)
    print("COURTVISION MAKE / MISS V1")
    print("=" * 90)
    print()

    try:
        shot_data = load_json(SHOT_JSON)
        v69_report = load_text(V69_REPORT)

    except Exception as e:
        print(f"ERROR: {e}")
        sys.exit(1)

    evidence = extract_v69_evidence(v69_report)

    decision = classify_make_miss(
        shot_data,
        evidence
    )

    write_json(
        shot_data,
        evidence,
        decision
    )

    write_report(
        shot_data,
        evidence,
        decision
    )

    print("=" * 90)
    print("COURTVISION MAKE / MISS V1 RESULT")
    print("=" * 90)

    print(
        f"Shot detected              : "
        f"{shot_data.get('shot', {}).get('detected')}"
    )

    print(
        f"Post-contact identity      : "
        f"{evidence['post_contact_identity_authenticated']}"
    )

    print(
        f"Post-ball observed         : "
        f"{evidence['post_ball_observed']}"
    )

    print(
        f"Post-event observed        : "
        f"{evidence['post_event_observed']}"
    )

    print(
        f"Rim contact                : "
        f"{evidence['rim_contact_established']}"
    )

    print(
        f"Result                     : "
        f"{decision['result']}"
    )

    print(
        f"Confidence                 : "
        f"{decision['confidence']}"
    )

    print(
        f"Score                      : "
        f"{decision['score']:.3f}"
    )

    print(
        f"Reason                     : "
        f"{decision['reason']}"
    )

    print()
    print("OUTPUT FILES")
    print("-" * 90)
    print(f"JSON   : {OUTPUT_JSON}")
    print(f"REPORT : {OUTPUT_REPORT}")
    print("=" * 90)
    print()


if __name__ == "__main__":
    main()