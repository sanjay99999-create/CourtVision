#!/usr/bin/env python3
"""
CourtVision Part B - Make / Miss V2

Real evidence contract:
    - Uses the authenticated Part B trajectory as the shot input.
    - Uses detection_partB_v2.csv YOLO observations for post-shot ball evidence.
    - Uses raw video frames only for scene-cut and rim visibility checks.
    - Does not create ball observations from orange blobs, motion, interpolation,
      prediction, Kalman filters, or trajectory mutation.

V2 is intentionally conservative. If the broadcast cuts away before the ball-rim
outcome is visible, or if the post-shot ball identity cannot be continued with
real detections, the result remains UNKNOWN.
"""

import csv
import json
import math
import os
from pathlib import Path

import cv2
import numpy as np


# =============================================================================
# FILES
# =============================================================================

BASE_DIR = Path(__file__).resolve().parent

VIDEO_PATH = BASE_DIR / "basketball_partB.mp4"
TRAJECTORY_CSV = BASE_DIR / "trajectory_partB_v1.csv"
SHOT_JSON = BASE_DIR / "shot_detection_partB_v2.json"
DETECTION_CSV = BASE_DIR / "detection_partB_v2.csv"

OUTPUT_JSON = BASE_DIR / "make_miss_partB_v2.json"
OUTPUT_REPORT = BASE_DIR / "make_miss_partB_v2_report.txt"
OUTPUT_VIDEO = BASE_DIR / "make_miss_partB_v2.mp4"


# =============================================================================
# CONFIGURATION
# =============================================================================

POST_WINDOW_FRAMES = 180

# If the cut happens this soon after the last tracked ball point, the basket
# outcome is not visible for enough real frames to decide make/miss.
MIN_SAME_SCENE_POST_FRAMES = 8

# These thresholds are loose enough for normal camera movement and strict enough
# to catch a broadcast cut like frame 3164 -> 3165 in basketball_partB.mp4.
CUT_MEAN_ABS_DIFF = 35.0
CUT_HIST_CORRELATION = 0.55
HARD_CUT_MEAN_ABS_DIFF = 55.0
HARD_CUT_HIST_CORRELATION = 0.35

# Post-shot continuation from real YOLO detections only.
MIN_YOLO_CONFIDENCE = 0.06
MIN_VERIFICATION_SCORE = 0.20
POST_LINK_MAX_GAP = 8
POST_LINK_MAX_SPEED = 95.0
POST_LINK_MAX_COST = 0.68
MIN_POST_TRACK_POINTS = 5
MIN_POST_TRACK_SPAN = 5

# Rim detection is used only as supporting real-video geometry.
RIM_SEARCH_PRE_FRAMES = 60
RIM_SAMPLE_STRIDE = 2
MIN_RIM_CLUSTER_FRAMES = 4

# Conservative final decision thresholds.
MAKE_THRESHOLD = 0.84
MISS_THRESHOLD = 0.84
DECISION_MARGIN = 0.15


# =============================================================================
# BASIC HELPERS
# =============================================================================

def safe_float(value, default=None):
    try:
        if value is None:
            return default
        if str(value).strip() == "":
            return default
        return float(value)
    except Exception:
        return default


def safe_int(value, default=None):
    try:
        if value is None:
            return default
        if str(value).strip() == "":
            return default
        return int(float(value))
    except Exception:
        return default


def truthy(value):
    return str(value).strip().lower() in {
        "true",
        "1",
        "yes",
        "y",
    }


def distance(a, b):
    return math.hypot(
        float(a["x"]) - float(b["x"]),
        float(a["y"]) - float(b["y"]),
    )


def clamp(value, low=0.0, high=1.0):
    return max(low, min(high, value))


def rounded(value, digits=3):
    if value is None:
        return None
    return round(float(value), digits)


def median(values, default=0.0):
    if not values:
        return default
    return float(np.median(np.array(values, dtype=float)))


def vector_cosine(v1, v2):
    ax, ay = v1
    bx, by = v2
    amag = math.hypot(ax, ay)
    bmag = math.hypot(bx, by)
    if amag <= 1e-9 or bmag <= 1e-9:
        return 0.0
    return clamp((ax * bx + ay * by) / (amag * bmag), -1.0, 1.0)


def point_summary(points):
    if not points:
        return {
            "count": 0,
            "start_frame": None,
            "end_frame": None,
            "frame_span": 0,
        }

    frames = [p["frame"] for p in points]
    return {
        "count": len(points),
        "start_frame": min(frames),
        "end_frame": max(frames),
        "frame_span": max(frames) - min(frames),
    }


# =============================================================================
# LOAD INPUTS
# =============================================================================

def load_trajectory(path):
    if not path.exists():
        raise FileNotFoundError(f"Trajectory CSV not found:\n{path}")

    points = []

    with open(path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)

        for row in reader:
            frame = safe_int(row.get("frame"))
            x = safe_float(row.get("x"))
            y = safe_float(row.get("y"))
            radius = safe_float(row.get("radius"), 0.0)
            score = safe_float(row.get("score"), 0.0)
            track_id = safe_int(row.get("track_id"))
            real_observation = row.get("real_observation", "TRUE")

            if frame is None or x is None or y is None:
                continue

            if not truthy(real_observation):
                continue

            points.append({
                "frame": frame,
                "x": x,
                "y": y,
                "radius": radius,
                "score": score,
                "track_id": track_id,
                "real_observation": True,
                "source": "TRAJECTORY_REAL_OBSERVATION",
            })

    points.sort(key=lambda p: p["frame"])

    if not points:
        raise RuntimeError("No usable real trajectory observations found.")

    return points


def load_shot_detection(path):
    if not path.exists():
        raise FileNotFoundError(f"Shot detection JSON not found:\n{path}")

    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_detection_rows(path):
    if not path.exists():
        return []

    rows = []

    with open(path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)

        for row in reader:
            frame = safe_int(row.get("frame"))
            x = safe_float(row.get("x"))
            y = safe_float(row.get("y"))
            radius = safe_float(row.get("radius"), 0.0)
            yolo_conf = safe_float(row.get("yolo_confidence"), 0.0)
            verification = safe_float(row.get("verification_score"), 0.0)
            orange = safe_float(row.get("orange_support"), 0.0)
            shape = safe_float(row.get("shape_support"), 0.0)
            source = str(row.get("source", "")).strip().upper()

            if frame is None or x is None or y is None:
                continue

            rows.append({
                "frame": frame,
                "x": x,
                "y": y,
                "radius": radius,
                "yolo_confidence": yolo_conf,
                "verification_score": verification,
                "orange_support": orange,
                "shape_support": shape,
                "source": source,
                "real_observation": True,
            })

    rows.sort(key=lambda r: (r["frame"], -r["verification_score"]))
    return rows


def filter_post_shot_detections(rows, start_frame, end_frame):
    filtered = []

    for row in rows:
        if row["frame"] < start_frame or row["frame"] > end_frame:
            continue

        if row["source"] != "YOLO":
            continue

        if row["yolo_confidence"] < MIN_YOLO_CONFIDENCE:
            continue

        if row["verification_score"] < MIN_VERIFICATION_SCORE:
            continue

        if row["radius"] <= 0:
            continue

        filtered.append(row)

    return filtered


# =============================================================================
# VIDEO AND SCENE CONTINUITY
# =============================================================================

def read_frame(cap, frame_number):
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_number))
    ok, frame = cap.read()
    if not ok:
        return None
    return frame


def frame_signature(frame):
    small = cv2.resize(frame, (160, 90))
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist(
        [hsv],
        [0, 1],
        None,
        [32, 32],
        [0, 180, 0, 256],
    )
    cv2.normalize(hist, hist)
    return small, hist


def compare_frame_signatures(previous, current):
    previous_small, previous_hist = previous
    current_small, current_hist = current

    mean_abs_diff = float(
        np.mean(cv2.absdiff(previous_small, current_small))
    )

    hist_correlation = float(
        cv2.compareHist(
            previous_hist,
            current_hist,
            cv2.HISTCMP_CORREL,
        )
    )

    return mean_abs_diff, hist_correlation


def is_scene_cut(mean_abs_diff, hist_correlation):
    if mean_abs_diff >= HARD_CUT_MEAN_ABS_DIFF:
        return True

    if hist_correlation <= HARD_CUT_HIST_CORRELATION:
        return True

    return (
        mean_abs_diff >= CUT_MEAN_ABS_DIFF
        and hist_correlation <= CUT_HIST_CORRELATION
    )


def detect_scene_cut(cap, last_frame, end_frame):
    previous_frame = read_frame(cap, last_frame)

    if previous_frame is None:
        return {
            "first_scene_cut_frame": None,
            "same_scene_end_frame": last_frame,
            "same_scene_post_frames": 0,
            "checked_until_frame": last_frame,
            "metrics": [],
            "reason": "COULD_NOT_READ_LAST_TRAJECTORY_FRAME",
        }

    previous_signature = frame_signature(previous_frame)
    metrics = []
    first_cut = None

    for frame_number in range(last_frame + 1, end_frame + 1):
        current_frame = read_frame(cap, frame_number)
        if current_frame is None:
            continue

        current_signature = frame_signature(current_frame)
        mean_abs_diff, hist_correlation = compare_frame_signatures(
            previous_signature,
            current_signature,
        )

        item = {
            "from_frame": frame_number - 1,
            "to_frame": frame_number,
            "mean_abs_diff": round(mean_abs_diff, 3),
            "hist_correlation": round(hist_correlation, 3),
            "scene_cut": bool(is_scene_cut(
                mean_abs_diff,
                hist_correlation,
            )),
        }

        if len(metrics) < 24 or item["scene_cut"]:
            metrics.append(item)

        if item["scene_cut"]:
            first_cut = frame_number
            break

        previous_signature = current_signature

    if first_cut is None:
        same_scene_end = end_frame
        checked_until = end_frame
        reason = "NO_SCENE_CUT_DETECTED_IN_POST_WINDOW"
    else:
        same_scene_end = first_cut - 1
        checked_until = first_cut
        reason = "BROADCAST_SCENE_CUT_DETECTED"

    return {
        "first_scene_cut_frame": first_cut,
        "same_scene_end_frame": same_scene_end,
        "same_scene_post_frames": max(0, same_scene_end - last_frame),
        "checked_until_frame": checked_until,
        "metrics": metrics,
        "reason": reason,
    }


# =============================================================================
# POST-SHOT REAL BALL CONTINUATION
# =============================================================================

def recent_motion_vector(points, count=8):
    if len(points) < 2:
        return (0.0, 0.0)

    recent = points[-count:]
    xs = []
    ys = []

    for a, b in zip(recent[:-1], recent[1:]):
        gap = b["frame"] - a["frame"]
        if gap <= 0:
            continue
        xs.append((b["x"] - a["x"]) / gap)
        ys.append((b["y"] - a["y"]) / gap)

    return (
        median(xs, 0.0),
        median(ys, 0.0),
    )


def candidate_quality(candidate):
    yolo_score = clamp(candidate["yolo_confidence"] / 0.50)
    verification = clamp(candidate["verification_score"])
    orange = clamp(candidate["orange_support"])
    shape = clamp(candidate["shape_support"])

    return clamp(
        0.45 * verification
        + 0.25 * yolo_score
        + 0.15 * orange
        + 0.15 * shape
    )


def radius_ratio(a, b):
    ar = float(a.get("radius", 0.0))
    br = float(b.get("radius", 0.0))

    if ar <= 0 or br <= 0:
        return 0.5

    return min(ar, br) / max(ar, br)


def link_cost(previous, candidate, reference_vector):
    gap = candidate["frame"] - previous["frame"]
    if gap <= 0 or gap > POST_LINK_MAX_GAP:
        return None

    d = distance(previous, candidate)
    speed = d / gap

    if speed > POST_LINK_MAX_SPEED:
        return None

    rr = radius_ratio(previous, candidate)
    if rr < 0.35:
        return None

    movement = (
        candidate["x"] - previous["x"],
        candidate["y"] - previous["y"],
    )
    cosine = vector_cosine(reference_vector, movement)
    direction_score = (cosine + 1.0) / 2.0

    quality = candidate_quality(candidate)
    speed_score = clamp(speed / POST_LINK_MAX_SPEED)

    cost = (
        0.42 * speed_score
        + 0.22 * (1.0 - rr)
        + 0.22 * (1.0 - quality)
        + 0.14 * (1.0 - direction_score)
    )

    return cost


def build_post_shot_continuation(trajectory_points, detection_rows):
    if not detection_rows:
        return [], []

    by_frame = {}
    for row in detection_rows:
        by_frame.setdefault(row["frame"], []).append(row)

    linked = []
    link_events = []

    seed = trajectory_points[-1]
    last = {
        "frame": seed["frame"],
        "x": seed["x"],
        "y": seed["y"],
        "radius": seed["radius"],
    }
    reference_vector = recent_motion_vector(trajectory_points)

    for frame_number in sorted(by_frame.keys()):
        if frame_number <= last["frame"]:
            continue

        candidates = by_frame[frame_number]
        best = None
        best_cost = None

        for candidate in candidates:
            cost = link_cost(last, candidate, reference_vector)
            if cost is None:
                continue

            if best_cost is None or cost < best_cost:
                best = candidate
                best_cost = cost

        if best is None:
            continue

        linked.append(best)
        link_events.append({
            "frame": best["frame"],
            "x": round(best["x"], 3),
            "y": round(best["y"], 3),
            "radius": round(best["radius"], 3),
            "yolo_confidence": round(best["yolo_confidence"], 6),
            "verification_score": round(best["verification_score"], 6),
            "link_cost": round(best_cost, 4),
        })

        new_vector = (
            best["x"] - last["x"],
            best["y"] - last["y"],
        )

        if math.hypot(*new_vector) > 1e-6:
            reference_vector = new_vector

        last = best

    return linked, link_events


# =============================================================================
# RIM GEOMETRY FROM REAL VIDEO FRAMES
# =============================================================================

def orange_red_support(frame, x, y, radius):
    h, w = frame.shape[:2]
    pad = max(6, int(radius * 1.6))
    x1 = max(0, int(x - pad))
    y1 = max(0, int(y - pad))
    x2 = min(w, int(x + pad))
    y2 = min(h, int(y + pad))

    if x2 <= x1 or y2 <= y1:
        return 0.0

    crop = frame[y1:y2, x1:x2]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)

    orange_1 = cv2.inRange(
        hsv,
        np.array([0, 55, 55]),
        np.array([28, 255, 255]),
    )
    orange_2 = cv2.inRange(
        hsv,
        np.array([170, 45, 45]),
        np.array([179, 255, 255]),
    )
    mask = cv2.bitwise_or(orange_1, orange_2)
    return float(np.count_nonzero(mask)) / float(mask.size)


def detect_rim_candidates(frame, shot_side):
    if frame is None:
        return []

    height, width = frame.shape[:2]

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 1.2)

    circles = cv2.HoughCircles(
        gray,
        cv2.HOUGH_GRADIENT,
        dp=1.25,
        minDist=30,
        param1=110,
        param2=22,
        minRadius=7,
        maxRadius=45,
    )

    if circles is None:
        return []

    circles = np.round(circles[0]).astype(int)
    candidates = []

    for x, y, radius in circles:
        if x < 0 or x >= width or y < 0 or y >= height:
            continue

        if y > height * 0.58:
            continue

        if shot_side == "right" and x < width * 0.44:
            continue

        if shot_side == "left" and x > width * 0.56:
            continue

        color = orange_red_support(frame, x, y, radius)

        # Rim can be partly white/red in broadcast footage, so color support is
        # helpful but not mandatory.
        geometry_score = 1.0 - abs(radius - 16.0) / 35.0
        score = clamp(0.65 * clamp(geometry_score) + 0.35 * clamp(color * 8.0))

        if score < 0.28:
            continue

        candidates.append({
            "x": float(x),
            "y": float(y),
            "radius": float(radius),
            "color_support": color,
            "score": score,
        })

    return candidates


def cluster_rim_candidates(candidates):
    clusters = []

    for candidate in candidates:
        assigned = False

        for cluster in clusters:
            center = {
                "x": cluster["x"],
                "y": cluster["y"],
            }

            if distance(center, candidate) <= 24.0:
                cluster["items"].append(candidate)
                n = len(cluster["items"])
                cluster["x"] = (
                    (cluster["x"] * (n - 1)) + candidate["x"]
                ) / n
                cluster["y"] = (
                    (cluster["y"] * (n - 1)) + candidate["y"]
                ) / n
                cluster["radius"] = (
                    (cluster["radius"] * (n - 1)) + candidate["radius"]
                ) / n
                cluster["score"] = (
                    (cluster["score"] * (n - 1)) + candidate["score"]
                ) / n
                cluster["frames"].add(candidate["frame"])
                assigned = True
                break

        if not assigned:
            clusters.append({
                "x": candidate["x"],
                "y": candidate["y"],
                "radius": candidate["radius"],
                "score": candidate["score"],
                "frames": {candidate["frame"]},
                "items": [candidate],
            })

    return clusters


def find_stable_rim(cap, trajectory_points, same_scene_end_frame):
    first_frame = trajectory_points[0]["frame"]
    last_frame = trajectory_points[-1]["frame"]
    last_x = trajectory_points[-1]["x"]

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    shot_side = "right" if last_x >= width * 0.50 else "left"

    search_start = max(first_frame, last_frame - RIM_SEARCH_PRE_FRAMES)
    search_end = max(search_start, min(last_frame, same_scene_end_frame))

    all_candidates = []
    frames_sampled = 0

    for frame_number in range(search_start, search_end + 1, RIM_SAMPLE_STRIDE):
        frame = read_frame(cap, frame_number)
        if frame is None:
            continue

        frames_sampled += 1
        for candidate in detect_rim_candidates(frame, shot_side):
            candidate["frame"] = frame_number
            all_candidates.append(candidate)

    clusters = cluster_rim_candidates(all_candidates)

    if not clusters:
        return {
            "rim_found": False,
            "rim": None,
            "frames_sampled": frames_sampled,
            "candidate_count": len(all_candidates),
            "cluster_count": 0,
            "reason": "NO_STABLE_RIM_CANDIDATE_FOUND",
        }

    clusters.sort(
        key=lambda c: (
            len(c["frames"]),
            c["score"],
        ),
        reverse=True,
    )

    best = clusters[0]
    support_frames = len(best["frames"])

    if support_frames < MIN_RIM_CLUSTER_FRAMES:
        return {
            "rim_found": False,
            "rim": {
                "x": rounded(best["x"], 3),
                "y": rounded(best["y"], 3),
                "radius": rounded(best["radius"], 3),
                "support_frames": support_frames,
                "score": rounded(best["score"], 3),
            },
            "frames_sampled": frames_sampled,
            "candidate_count": len(all_candidates),
            "cluster_count": len(clusters),
            "reason": "RIM_CANDIDATE_NOT_STABLE_ENOUGH",
        }

    return {
        "rim_found": True,
        "rim": {
            "x": rounded(best["x"], 3),
            "y": rounded(best["y"], 3),
            "radius": rounded(best["radius"], 3),
            "support_frames": support_frames,
            "score": rounded(best["score"], 3),
        },
        "frames_sampled": frames_sampled,
        "candidate_count": len(all_candidates),
        "cluster_count": len(clusters),
        "reason": "STABLE_RIM_GEOMETRY_FOUND_IN_REAL_VIDEO",
    }


# =============================================================================
# MAKE / MISS DECISION
# =============================================================================

def evaluate_ball_rim_events(post_track, rim_info):
    if not post_track or not rim_info.get("rim_found"):
        return {
            "near_rim_frames": [],
            "inside_cylinder_frames": [],
            "downward_crossing_frames": [],
            "below_rim_after_near": False,
            "away_after_near": False,
            "minimum_center_distance": None,
        }

    rim = rim_info["rim"]
    rx = rim["x"]
    ry = rim["y"]
    rr = max(8.0, rim["radius"])

    near_rim_frames = []
    inside_cylinder_frames = []
    downward_crossing_frames = []

    minimum_center_distance = None

    for point in post_track:
        ball_radius = max(2.0, point["radius"])
        dx = point["x"] - rx
        dy = point["y"] - ry
        center_distance = math.hypot(dx, dy)

        if minimum_center_distance is None:
            minimum_center_distance = center_distance
        else:
            minimum_center_distance = min(
                minimum_center_distance,
                center_distance,
            )

        cylinder_half_width = rr * 0.90 + ball_radius * 0.80
        near_radius = rr * 1.90 + ball_radius * 1.60

        if center_distance <= near_radius:
            near_rim_frames.append(point["frame"])

        if abs(dx) <= cylinder_half_width:
            inside_cylinder_frames.append(point["frame"])

    for previous, current in zip(post_track[:-1], post_track[1:]):
        previous_inside = abs(previous["x"] - rx) <= (
            rr * 0.90 + max(2.0, previous["radius"]) * 0.80
        )
        current_inside = abs(current["x"] - rx) <= (
            rr * 0.90 + max(2.0, current["radius"]) * 0.80
        )

        crosses_rim_y = previous["y"] <= ry and current["y"] >= ry
        moving_down = current["y"] > previous["y"]

        if previous_inside and current_inside and crosses_rim_y and moving_down:
            downward_crossing_frames.append(current["frame"])

    below_rim_after_near = False
    away_after_near = False

    if near_rim_frames:
        first_near = min(near_rim_frames)
        after_near = [p for p in post_track if p["frame"] > first_near]

        if after_near:
            below_rim_after_near = any(
                p["y"] >= ry + rr * 0.85
                and abs(p["x"] - rx) <= rr * 1.25 + max(2.0, p["radius"])
                for p in after_near
            )

            away_after_near = any(
                p["y"] >= ry - rr * 0.25
                and abs(p["x"] - rx) >= rr * 1.80 + max(2.0, p["radius"])
                for p in after_near
            )

    return {
        "near_rim_frames": near_rim_frames,
        "inside_cylinder_frames": inside_cylinder_frames,
        "downward_crossing_frames": downward_crossing_frames,
        "below_rim_after_near": below_rim_after_near,
        "away_after_near": away_after_near,
        "minimum_center_distance": (
            None
            if minimum_center_distance is None
            else round(minimum_center_distance, 3)
        ),
    }


def decide_make_miss(
    shot_detection,
    trajectory_points,
    scene,
    post_track,
    rim_info,
    full_window_candidates,
    same_scene_candidates,
):
    shot_detected = bool(shot_detection.get("shot_detected", False))
    shot_confidence = safe_float(
        shot_detection.get("confidence_score"),
        0.0,
    )

    if not shot_detected:
        return {
            "result": "UNKNOWN",
            "confidence": 0.0,
            "make_evidence": 0.0,
            "miss_evidence": 0.0,
            "reason": "SHOT_DETECTION_FALSE_NO_MAKE_MISS_ATTEMPT",
            "events": evaluate_ball_rim_events([], rim_info),
        }

    if scene["same_scene_post_frames"] < MIN_SAME_SCENE_POST_FRAMES:
        return {
            "result": "UNKNOWN",
            "confidence": 0.05,
            "make_evidence": 0.0,
            "miss_evidence": 0.0,
            "reason": "BROADCAST_CUT_BEFORE_MAKE_MISS_EVIDENCE",
            "events": evaluate_ball_rim_events([], rim_info),
        }

    post_summary = point_summary(post_track)

    if (
        post_summary["count"] < MIN_POST_TRACK_POINTS
        or post_summary["frame_span"] < MIN_POST_TRACK_SPAN
    ):
        confidence = 0.10
        if full_window_candidates and not same_scene_candidates:
            confidence = 0.15

        return {
            "result": "UNKNOWN",
            "confidence": confidence,
            "make_evidence": 0.0,
            "miss_evidence": 0.0,
            "reason": "NO_RELIABLE_REAL_POST_SHOT_BALL_CONTINUATION",
            "events": evaluate_ball_rim_events(post_track, rim_info),
        }

    if not rim_info.get("rim_found"):
        return {
            "result": "UNKNOWN",
            "confidence": 0.20,
            "make_evidence": 0.0,
            "miss_evidence": 0.0,
            "reason": "NO_STABLE_RIM_GEOMETRY_FOR_MAKE_MISS_DECISION",
            "events": evaluate_ball_rim_events(post_track, rim_info),
        }

    events = evaluate_ball_rim_events(post_track, rim_info)

    linked_quality = median(
        [candidate_quality(p) for p in post_track],
        0.0,
    )

    make_evidence = 0.0
    miss_evidence = 0.0

    if events["downward_crossing_frames"]:
        make_evidence += 0.46

    if events["below_rim_after_near"]:
        make_evidence += 0.22

    if len(events["near_rim_frames"]) >= 2:
        make_evidence += 0.10

    if len(events["inside_cylinder_frames"]) >= 2:
        make_evidence += 0.08

    make_evidence += 0.08 * linked_quality
    make_evidence += 0.04 * clamp(float(rim_info["rim"]["score"]))
    make_evidence += 0.02 * clamp(shot_confidence)

    if events["near_rim_frames"] and events["away_after_near"]:
        miss_evidence += 0.34

    if (
        events["minimum_center_distance"] is not None
        and events["minimum_center_distance"] > rim_info["rim"]["radius"] * 2.3
    ):
        miss_evidence += 0.20

    if len(events["near_rim_frames"]) == 0:
        miss_evidence += 0.10

    miss_evidence += 0.08 * linked_quality
    miss_evidence += 0.04 * clamp(float(rim_info["rim"]["score"]))
    miss_evidence += 0.02 * clamp(shot_confidence)

    make_evidence = round(clamp(make_evidence), 3)
    miss_evidence = round(clamp(miss_evidence), 3)

    if (
        make_evidence >= MAKE_THRESHOLD
        and make_evidence >= miss_evidence + DECISION_MARGIN
    ):
        return {
            "result": "MAKE",
            "confidence": make_evidence,
            "make_evidence": make_evidence,
            "miss_evidence": miss_evidence,
            "reason": "REAL_POST_SHOT_BALL_TRACK_CROSSES_RIM_CYLINDER_DOWNWARD",
            "events": events,
        }

    if (
        miss_evidence >= MISS_THRESHOLD
        and miss_evidence >= make_evidence + DECISION_MARGIN
    ):
        return {
            "result": "MISS",
            "confidence": miss_evidence,
            "make_evidence": make_evidence,
            "miss_evidence": miss_evidence,
            "reason": "REAL_POST_SHOT_BALL_TRACK_SHOWS_CLEAR_MISS_GEOMETRY",
            "events": events,
        }

    return {
        "result": "UNKNOWN",
        "confidence": max(make_evidence, miss_evidence),
        "make_evidence": make_evidence,
        "miss_evidence": miss_evidence,
        "reason": "POST_SHOT_EVIDENCE_INSUFFICIENT_FOR_CONFIDENT_MAKE_MISS",
        "events": events,
    }


# =============================================================================
# OUTPUTS
# =============================================================================

def json_safe(value):
    if isinstance(value, dict):
        return {k: json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [json_safe(v) for v in value]
    if isinstance(value, tuple):
        return [json_safe(v) for v in value]
    if isinstance(value, set):
        return sorted(json_safe(v) for v in value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def write_report(analysis):
    lines = []
    line = "=" * 90
    sub = "-" * 90

    decision = analysis["decision"]
    traj = analysis["trajectory"]
    scene = analysis["scene_continuity"]
    post = analysis["post_shot_continuation"]
    rim = analysis["rim_analysis"]

    lines.append(line)
    lines.append("COURTVISION PART B - MAKE / MISS V2")
    lines.append("REAL VIDEO EVIDENCE ONLY")
    lines.append(line)
    lines.append("")

    lines.append("INPUT")
    lines.append(sub)
    lines.append(f"Video                    : {analysis['video']}")
    lines.append(f"Trajectory CSV           : {analysis['trajectory_csv']}")
    lines.append(f"Shot JSON                : {analysis['shot_detection_json']}")
    lines.append(f"Detection CSV            : {analysis['detection_csv']}")
    lines.append("")

    lines.append("VIDEO")
    lines.append(sub)
    lines.append(f"FPS                      : {analysis['video_metadata']['fps']:.3f}")
    lines.append(
        "Resolution               : "
        f"{analysis['video_metadata']['width']} x "
        f"{analysis['video_metadata']['height']}"
    )
    lines.append(f"Frames                   : {analysis['video_metadata']['frames']}")
    lines.append("")

    lines.append("UPSTREAM REVIEW")
    lines.append(sub)
    lines.append(f"Shot detected            : {analysis['shot_detection']['shot_detected']}")
    lines.append(
        "Shot confidence          : "
        f"{analysis['shot_detection']['confidence_score']}"
    )
    lines.append(f"Trajectory observations  : {traj['real_observations']}")
    lines.append(f"Trajectory start frame   : {traj['start_frame']}")
    lines.append(f"Trajectory end frame     : {traj['end_frame']}")
    lines.append(f"Trajectory apex frame    : {traj['apex_frame']}")
    lines.append(f"Trajectory max gap       : {traj['max_frame_gap']}")
    lines.append(f"Trajectory all real      : {traj['all_real_observations']}")
    lines.append("")

    lines.append("SCENE CONTINUITY")
    lines.append(sub)
    lines.append(f"Post-shot window         : {post['window_start_frame']} -> {post['window_end_frame']}")
    lines.append(f"First scene cut frame    : {scene['first_scene_cut_frame']}")
    lines.append(f"Same-scene end frame     : {scene['same_scene_end_frame']}")
    lines.append(f"Same-scene post frames   : {scene['same_scene_post_frames']}")
    lines.append(f"Scene reason             : {scene['reason']}")
    lines.append("")

    if scene["metrics"]:
        first_metric = scene["metrics"][0]
        lines.append("FIRST POST-SHOT FRAME COMPARISON")
        lines.append(sub)
        lines.append(
            "Frames                   : "
            f"{first_metric['from_frame']} -> {first_metric['to_frame']}"
        )
        lines.append(f"Mean abs diff            : {first_metric['mean_abs_diff']}")
        lines.append(f"Histogram correlation    : {first_metric['hist_correlation']}")
        lines.append(f"Scene cut                : {first_metric['scene_cut']}")
        lines.append("")

    lines.append("POST-SHOT REAL BALL CONTINUATION")
    lines.append(sub)
    lines.append(f"Full-window YOLO rows    : {post['full_window_candidate_rows']}")
    lines.append(f"Full-window YOLO frames  : {post['full_window_candidate_frames']}")
    lines.append(f"Same-scene YOLO rows     : {post['same_scene_candidate_rows']}")
    lines.append(f"Same-scene YOLO frames   : {post['same_scene_candidate_frames']}")
    lines.append(f"Linked real observations : {post['linked_real_observations']}")
    lines.append(f"Linked frame span        : {post['linked_frame_span']}")
    lines.append(f"Continuation source      : {post['source']}")
    lines.append("")

    lines.append("RIM ANALYSIS")
    lines.append(sub)
    lines.append(f"Rim found                : {rim['rim_found']}")
    lines.append(f"Reason                   : {rim['reason']}")
    lines.append(f"Frames sampled           : {rim['frames_sampled']}")
    lines.append(f"Candidate count          : {rim['candidate_count']}")
    lines.append(f"Cluster count            : {rim['cluster_count']}")
    lines.append(f"Rim                      : {rim['rim']}")
    lines.append("")

    lines.append("MAKE / MISS")
    lines.append(sub)
    lines.append(f"Result                   : {decision['result']}")
    lines.append(f"Confidence               : {decision['confidence']}")
    lines.append(f"Make evidence            : {decision['make_evidence']}")
    lines.append(f"Miss evidence            : {decision['miss_evidence']}")
    lines.append(f"Reason                   : {decision['reason']}")
    lines.append(f"Events                   : {decision['events']}")
    lines.append("")

    lines.append("V2 ACCOUNTING")
    lines.append(sub)
    lines.append("V1's broad orange/Hough search produced thousands of unrelated combinations.")
    lines.append("V2 does not allow orange-only regions to become ball evidence.")
    lines.append("V2 quarantines detections after a broadcast scene cut.")
    lines.append("V2 returns UNKNOWN unless the same shot view contains real linked ball evidence.")
    lines.append("")

    lines.append("EVIDENCE CONTRACT")
    lines.append(sub)
    contract = analysis["evidence_contract"]
    for key, value in contract.items():
        lines.append(f"{key:30}: {value}")
    lines.append(line)

    with open(OUTPUT_REPORT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def draw_text(frame, text, origin, scale=0.65, color=(255, 255, 255)):
    x, y = origin
    cv2.putText(
        frame,
        text,
        (x, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        (0, 0, 0),
        3,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        text,
        (x, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        1,
        cv2.LINE_AA,
    )


def render_video(analysis, trajectory_points, post_track):
    cap = cv2.VideoCapture(str(VIDEO_PATH))
    if not cap.isOpened():
        return False

    fps = cap.get(cv2.CAP_PROP_FPS) or 59.94
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    decision = analysis["decision"]
    scene = analysis["scene_continuity"]
    rim_info = analysis["rim_analysis"]

    shot_start = trajectory_points[0]["frame"]
    shot_end = trajectory_points[-1]["frame"]
    cut_frame = scene["first_scene_cut_frame"]

    render_start = max(0, shot_start - 30)
    if cut_frame is not None:
        render_end = min(total_frames - 1, cut_frame + 120)
    else:
        render_end = min(total_frames - 1, shot_end + POST_WINDOW_FRAMES)

    writer = cv2.VideoWriter(
        str(OUTPUT_VIDEO),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )

    if not writer.isOpened():
        cap.release()
        return False

    trajectory_by_frame = {}
    for point in trajectory_points:
        trajectory_by_frame.setdefault(point["frame"], []).append(point)

    post_by_frame = {}
    for point in post_track:
        post_by_frame.setdefault(point["frame"], []).append(point)

    history = []
    post_history = []

    for frame_number in range(render_start, render_end + 1):
        frame = read_frame(cap, frame_number)
        if frame is None:
            continue

        if frame_number in trajectory_by_frame:
            history.extend(trajectory_by_frame[frame_number])

        if frame_number in post_by_frame:
            post_history.extend(post_by_frame[frame_number])

        for a, b in zip(history[:-1], history[1:]):
            cv2.line(
                frame,
                (int(a["x"]), int(a["y"])),
                (int(b["x"]), int(b["y"])),
                (0, 255, 255),
                2,
            )

        for point in history[-14:]:
            cv2.circle(
                frame,
                (int(point["x"]), int(point["y"])),
                max(3, int(point["radius"])),
                (0, 255, 255),
                2,
            )

        for a, b in zip(post_history[:-1], post_history[1:]):
            cv2.line(
                frame,
                (int(a["x"]), int(a["y"])),
                (int(b["x"]), int(b["y"])),
                (255, 180, 0),
                2,
            )

        for point in post_history[-8:]:
            cv2.circle(
                frame,
                (int(point["x"]), int(point["y"])),
                max(3, int(point["radius"])),
                (255, 180, 0),
                2,
            )

        if rim_info.get("rim_found") and frame_number <= scene["same_scene_end_frame"]:
            rim = rim_info["rim"]
            cv2.circle(
                frame,
                (int(rim["x"]), int(rim["y"])),
                max(4, int(rim["radius"])),
                (0, 0, 255),
                2,
            )

        if cut_frame is not None and frame_number >= cut_frame:
            cv2.rectangle(frame, (0, 0), (width, 78), (0, 0, 0), -1)
            draw_text(
                frame,
                "BROADCAST CUT: basket outcome not visible in this shot",
                (18, 30),
                0.78,
                (255, 255, 255),
            )
            draw_text(
                frame,
                "Later detections are ignored for make/miss evidence",
                (18, 62),
                0.62,
                (180, 220, 255),
            )
        else:
            cv2.rectangle(frame, (0, 0), (width, 78), (0, 0, 0), -1)
            draw_text(
                frame,
                f"MAKE/MISS V2: {decision['result']}  confidence={decision['confidence']}",
                (18, 30),
                0.78,
                (255, 255, 255),
            )
            draw_text(
                frame,
                f"reason={decision['reason']}",
                (18, 62),
                0.62,
                (180, 220, 255),
            )

        writer.write(frame)

    cap.release()
    writer.release()

    return OUTPUT_VIDEO.exists() and OUTPUT_VIDEO.stat().st_size > 1024


# =============================================================================
# MAIN
# =============================================================================

def max_frame_gap(points):
    frames = [p["frame"] for p in points]
    gaps = [
        b - a
        for a, b in zip(frames[:-1], frames[1:])
        if b - a > 0
    ]
    return max(gaps) if gaps else 0


def main():
    print("=" * 90)
    print("COURTVISION PART B - MAKE / MISS V2")
    print("REAL VIDEO EVIDENCE ONLY")
    print("=" * 90)

    trajectory_points = load_trajectory(TRAJECTORY_CSV)
    shot_detection = load_shot_detection(SHOT_JSON)
    detection_rows = load_detection_rows(DETECTION_CSV)

    cap = cv2.VideoCapture(str(VIDEO_PATH))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video:\n{VIDEO_PATH}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 59.94
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    last_frame = trajectory_points[-1]["frame"]
    window_start = last_frame + 1
    window_end = min(total_frames - 1, last_frame + POST_WINDOW_FRAMES)

    scene = detect_scene_cut(cap, last_frame, window_end)

    full_window_candidates = filter_post_shot_detections(
        detection_rows,
        window_start,
        window_end,
    )

    same_scene_candidates = filter_post_shot_detections(
        detection_rows,
        window_start,
        scene["same_scene_end_frame"],
    )

    post_track, link_events = build_post_shot_continuation(
        trajectory_points,
        same_scene_candidates,
    )

    if scene["same_scene_post_frames"] < MIN_SAME_SCENE_POST_FRAMES:
        rim_info = {
            "rim_found": False,
            "rim": None,
            "frames_sampled": 0,
            "candidate_count": 0,
            "cluster_count": 0,
            "reason": "RIM_NOT_EVALUATED_BECAUSE_BROADCAST_CUT_REMOVED_OUTCOME_VIEW",
        }
    else:
        rim_info = find_stable_rim(
            cap,
            trajectory_points,
            scene["same_scene_end_frame"],
        )

    cap.release()

    decision = decide_make_miss(
        shot_detection,
        trajectory_points,
        scene,
        post_track,
        rim_info,
        full_window_candidates,
        same_scene_candidates,
    )

    apex_frame = shot_detection.get("apex_frame")

    analysis = {
        "stage": "COURTVISION_PART_B_MAKE_MISS_V2",
        "video": str(VIDEO_PATH),
        "trajectory_csv": str(TRAJECTORY_CSV),
        "shot_detection_json": str(SHOT_JSON),
        "detection_csv": str(DETECTION_CSV),
        "video_metadata": {
            "fps": fps,
            "width": width,
            "height": height,
            "frames": total_frames,
        },
        "trajectory": {
            "real_observations": len(trajectory_points),
            "start_frame": trajectory_points[0]["frame"],
            "end_frame": last_frame,
            "apex_frame": apex_frame,
            "max_frame_gap": max_frame_gap(trajectory_points),
            "track_id": trajectory_points[0].get("track_id"),
            "all_real_observations": all(
                p.get("real_observation", False)
                for p in trajectory_points
            ),
        },
        "shot_detection": {
            "shot_detected": bool(shot_detection.get("shot_detected", False)),
            "confidence": shot_detection.get("confidence"),
            "confidence_score": shot_detection.get("confidence_score"),
            "reason": shot_detection.get("reason"),
        },
        "scene_continuity": scene,
        "post_shot_continuation": {
            "source": "detection_partB_v2.csv YOLO rows only",
            "window_start_frame": window_start,
            "window_end_frame": window_end,
            "full_window_candidate_rows": len(full_window_candidates),
            "full_window_candidate_frames": len({
                row["frame"]
                for row in full_window_candidates
            }),
            "same_scene_candidate_rows": len(same_scene_candidates),
            "same_scene_candidate_frames": len({
                row["frame"]
                for row in same_scene_candidates
            }),
            "linked_real_observations": len(post_track),
            "linked_start_frame": (
                post_track[0]["frame"]
                if post_track
                else None
            ),
            "linked_end_frame": (
                post_track[-1]["frame"]
                if post_track
                else None
            ),
            "linked_frame_span": point_summary(post_track)["frame_span"],
            "linked_points": link_events[:30],
        },
        "rim_analysis": rim_info,
        "decision": decision,
        "v2_findings_from_existing_outputs": {
            "detection_partB_v2": (
                "Internally usable for real YOLO ball candidates. "
                "Orange and shape remain verification only."
            ),
            "tracking_partB_v1": (
                "Internally consistent authenticated track 244 with 70 real "
                "YOLO observations from frame 3090 to 3164."
            ),
            "trajectory_partB_v1": (
                "CSV/JSON/report are usable and real-only. The rendered "
                "trajectory video may need regeneration if it is unreadable."
            ),
            "shot_detection_partB_v2": (
                "Sound as a shot/no-shot stage. It correctly does not decide "
                "make/miss."
            ),
            "make_miss_partB_v1": (
                "Conservative UNKNOWN result was appropriate, but its "
                "post-shot candidate search was too broad and included "
                "unrelated orange/Hough combinations after the broadcast cut."
            ),
        },
        "evidence_contract": {
            "real_video_only": True,
            "trajectory_real_observations_only": True,
            "post_shot_ball_candidates_from_detection_partB_v2_only": True,
            "orange_creates_ball": False,
            "motion_creates_ball": False,
            "interpolation": False,
            "prediction": False,
            "kalman": False,
            "synthetic_points": False,
            "trajectory_mutation": False,
            "post_cut_detections_quarantined": True,
            "conservative_unknown_fallback": True,
        },
    }

    video_created = render_video(
        analysis,
        trajectory_points,
        post_track,
    )
    analysis["video_created"] = bool(video_created)
    analysis["output_files"] = {
        "json": str(OUTPUT_JSON),
        "report": str(OUTPUT_REPORT),
        "video": str(OUTPUT_VIDEO),
    }

    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(json_safe(analysis), f, indent=4)

    write_report(analysis)

    print()
    print("RESULT")
    print("-" * 90)
    print(f"Result       : {decision['result']}")
    print(f"Confidence   : {decision['confidence']}")
    print(f"Make evidence: {decision['make_evidence']}")
    print(f"Miss evidence: {decision['miss_evidence']}")
    print(f"Reason       : {decision['reason']}")
    print()

    print("SCENE CONTINUITY")
    print("-" * 90)
    print(f"Post window             : {window_start} -> {window_end}")
    print(f"First scene cut frame   : {scene['first_scene_cut_frame']}")
    print(f"Same-scene post frames  : {scene['same_scene_post_frames']}")
    print()

    print("POST-SHOT YOLO CONTINUATION")
    print("-" * 90)
    print(f"Full-window candidates  : {len(full_window_candidates)}")
    print(f"Same-scene candidates   : {len(same_scene_candidates)}")
    print(f"Linked real observations: {len(post_track)}")
    print()

    print("OUTPUT FILES")
    print("-" * 90)
    print(f"JSON   : {OUTPUT_JSON}")
    print(f"REPORT : {OUTPUT_REPORT}")
    print(f"VIDEO  : {OUTPUT_VIDEO}")
    print(f"Video created: {video_created}")
    print("=" * 90)


if __name__ == "__main__":
    main()
