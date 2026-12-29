import csv
import json
import math
import os
from collections import defaultdict


# ============================================================
# COURTVISION
# FULL-VIDEO SHOT CANDIDATE ENGINE V4
# ============================================================
#
# V4 focuses on trajectory SHAPE rather than requiring every
# individual YOLO observation to move monotonically.
#
# REAL OBSERVATIONS ONLY.
#
# The polynomial fit is an evaluation tool only.
# It never creates or replaces ball observations.
#
# ============================================================


INPUT_CSV = "../detection_partB_v2.csv"

OUTPUT_CSV = "shot_candidates_v4.csv"
OUTPUT_JSON = "shot_candidates_v4.json"
OUTPUT_REPORT = "shot_candidates_v4_report.txt"


# ------------------------------------------------------------
# Detection quality
# ------------------------------------------------------------

MIN_YOLO_CONFIDENCE = 0.06
MIN_VERIFICATION_SCORE = 0.20


# ------------------------------------------------------------
# Apex search
# ------------------------------------------------------------

APEX_NEIGHBOR_FRAMES = 15

MIN_APEX_RISE = 25.0
MIN_APEX_FALL = 15.0


# ------------------------------------------------------------
# Candidate windows
# ------------------------------------------------------------

MIN_POINTS = 10

MIN_SPAN = 10
MAX_SPAN = 120

MIN_COVERAGE = 0.40

# Search this many frames on either side of apex.
SEARCH_BACK_FRAMES = 70
SEARCH_FORWARD_FRAMES = 70


# ------------------------------------------------------------
# Association
# ------------------------------------------------------------

MAX_GAP = 5
MAX_SPEED = 125.0

# Maximum number of observations considered from each frame.
MAX_PER_FRAME = 6


# ------------------------------------------------------------
# Shape thresholds
# ------------------------------------------------------------

MIN_RISE = 30.0
MIN_FALL = 15.0

# At least this fraction of Y transitions should have the
# expected direction.
MIN_DIRECTION_FRACTION = 0.55

# Quadratic fit quality is deliberately not required to be
# perfect because broadcast detections are noisy.
MIN_R2 = 0.20


# ------------------------------------------------------------
# Helpers
# ------------------------------------------------------------

def as_float(value, default=0.0):

    try:
        return float(value)
    except Exception:
        return default


def as_int(value, default=0):

    try:
        return int(value)
    except Exception:
        return default


def median(values):

    if not values:
        return 0.0

    values = sorted(values)

    n = len(values)

    if n % 2 == 1:
        return float(values[n // 2])

    return float(
        (values[n // 2 - 1] + values[n // 2]) / 2.0
    )


def distance(a, b):

    dx = b["x"] - a["x"]
    dy = b["y"] - a["y"]

    return math.sqrt(
        dx * dx + dy * dy
    )


def speed(a, b):

    gap = b["frame"] - a["frame"]

    if gap <= 0:
        return float("inf")

    return distance(a, b) / gap


# ------------------------------------------------------------
# Load CSV
# ------------------------------------------------------------

def load_detections():

    if not os.path.exists(INPUT_CSV):

        raise FileNotFoundError(
            f"Input CSV not found: {INPUT_CSV}"
        )

    by_frame = defaultdict(list)

    total = 0
    accepted = 0
    rejected = 0

    with open(
        INPUT_CSV,
        "r",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        required = {
            "frame",
            "time_sec",
            "x",
            "y",
            "radius",
            "yolo_confidence",
            "verification_score",
            "orange_support",
            "shape_support",
            "player_penalty",
            "source"
        }

        actual = set(
            reader.fieldnames or []
        )

        missing = required - actual

        if missing:

            raise RuntimeError(
                "Missing columns: "
                + ", ".join(sorted(missing))
            )

        for row in reader:

            total += 1

            yolo = as_float(
                row["yolo_confidence"]
            )

            verification = as_float(
                row["verification_score"]
            )

            if yolo < MIN_YOLO_CONFIDENCE:

                rejected += 1
                continue

            if verification < MIN_VERIFICATION_SCORE:

                rejected += 1
                continue

            point = {

                "frame":
                    as_int(row["frame"]),

                "time_sec":
                    as_float(row["time_sec"]),

                "x":
                    as_float(row["x"]),

                "y":
                    as_float(row["y"]),

                "radius":
                    as_float(row["radius"]),

                "yolo_confidence":
                    yolo,

                "verification_score":
                    verification,

                "shape_support":
                    as_float(
                        row["shape_support"]
                    ),

                "orange_support":
                    as_float(
                        row["orange_support"]
                    ),

                "player_penalty":
                    as_float(
                        row["player_penalty"]
                    ),

                "source":
                    row["source"]
            }

            point["quality"] = (
                0.45
                * point["verification_score"]
                + 0.35
                * point["yolo_confidence"]
                + 0.20
                * point["shape_support"]
            )

            by_frame[
                point["frame"]
            ].append(point)

            accepted += 1

    # Keep strongest observations on each frame.
    for frame in by_frame:

        by_frame[frame].sort(
            key=lambda p: p["quality"],
            reverse=True
        )

        by_frame[frame] = by_frame[frame][
            :MAX_PER_FRAME
        ]

    return (
        by_frame,
        total,
        accepted,
        rejected
    )


# ------------------------------------------------------------
# Estimate FPS
# ------------------------------------------------------------

def estimate_fps(by_frame):

    frames = sorted(by_frame.keys())

    if len(frames) < 2:
        return 0.0

    first = by_frame[frames[0]][0]
    last = by_frame[frames[-1]][0]

    frame_delta = (
        last["frame"]
        - first["frame"]
    )

    time_delta = (
        last["time_sec"]
        - first["time_sec"]
    )

    if time_delta <= 0:
        return 0.0

    return frame_delta / time_delta


# ------------------------------------------------------------
# Find local apex candidates
# ------------------------------------------------------------

def find_apexes(by_frame):

    frames = sorted(
        by_frame.keys()
    )

    apexes = []

    frame_set = set(frames)

    for frame in frames:

        # Use strongest observation on this frame
        # as the apex hypothesis.
        point = by_frame[frame][0]

        nearby = []

        for other_frame in frames:

            gap = abs(
                other_frame - frame
            )

            if gap > APEX_NEIGHBOR_FRAMES:
                if other_frame > frame:
                    break
                continue

            if other_frame == frame:
                continue

            # Use strongest point for local-shape search.
            other = by_frame[
                other_frame
            ][0]

            nearby.append(other)

        if len(nearby) < 4:
            continue

        local_min_y = min(
            [point["y"]]
            + [p["y"] for p in nearby]
        )

        # Candidate must actually be near the local minimum.
        if (
            point["y"]
            > local_min_y + 12.0
        ):
            continue

        # Evidence of lower ball position before apex.
        before = [
            p
            for p in nearby
            if p["frame"] < frame
            and p["y"] > point["y"] + MIN_APEX_RISE
        ]

        # Evidence of lower ball position after apex.
        after = [
            p
            for p in nearby
            if p["frame"] > frame
            and p["y"] > point["y"] + MIN_APEX_FALL
        ]

        if not before or not after:
            continue

        apexes.append(
            point
        )

    return apexes


# ------------------------------------------------------------
# Build a path around an apex
# ------------------------------------------------------------

def build_path(
    by_frame,
    apex
):

    all_frames = sorted(
        by_frame.keys()
    )

    apex_frame = apex["frame"]

    # --------------------------------------------------------
    # Backward search.
    #
    # We allow noisy Y movement.
    # The important condition is that the candidate remains
    # spatially plausible and generally moves toward the apex.
    # --------------------------------------------------------

    backward = []

    current = apex

    previous_speed = None

    for frame in reversed(all_frames):

        if frame >= apex_frame:
            continue

        if (
            apex_frame - frame
            > SEARCH_BACK_FRAMES
        ):
            break

        best = None
        best_cost = float("inf")

        for point in by_frame[frame]:

            gap = (
                current["frame"]
                - point["frame"]
            )

            if gap <= 0:
                continue

            if gap > MAX_GAP:
                continue

            s = speed(
                point,
                current
            )

            if s > MAX_SPEED:
                continue

            # Earlier point should generally be lower on screen.
            dy = (
                current["y"]
                - point["y"]
            )

            direction_penalty = 0.0

            if dy < -5.0:
                direction_penalty = 1.0

            elif dy < 5.0:
                direction_penalty = 0.20

            spatial_cost = (
                s / MAX_SPEED
            )

            quality_cost = (
                1.0
                - point["quality"]
            )

            cost = (
                spatial_cost
                + direction_penalty
                + 0.15 * quality_cost
            )

            if cost < best_cost:

                best_cost = cost
                best = point

        if best is not None:

            backward.append(best)
            current = best

    # --------------------------------------------------------
    # Forward search.
    # --------------------------------------------------------

    forward = []

    current = apex

    for frame in all_frames:

        if frame <= apex_frame:
            continue

        if (
            frame - apex_frame
            > SEARCH_FORWARD_FRAMES
        ):
            break

        best = None
        best_cost = float("inf")

        for point in by_frame[frame]:

            gap = (
                point["frame"]
                - current["frame"]
            )

            if gap <= 0:
                continue

            if gap > MAX_GAP:
                continue

            s = speed(
                current,
                point
            )

            if s > MAX_SPEED:
                continue

            # After apex, ball should generally move down.
            dy = (
                point["y"]
                - current["y"]
            )

            direction_penalty = 0.0

            if dy < -5.0:
                direction_penalty = 1.0

            elif dy < 5.0:
                direction_penalty = 0.20

            spatial_cost = (
                s / MAX_SPEED
            )

            quality_cost = (
                1.0
                - point["quality"]
            )

            cost = (
                spatial_cost
                + direction_penalty
                + 0.15 * quality_cost
            )

            if cost < best_cost:

                best_cost = cost
                best = point

        if best is not None:

            forward.append(best)
            current = best

    path = (
        list(reversed(backward))
        + [apex]
        + forward
    )

    # Remove duplicate frames.
    unique = {}

    for point in path:

        frame = point["frame"]

        if (
            frame not in unique
            or point["quality"]
            > unique[frame]["quality"]
        ):

            unique[frame] = point

    path = list(
        unique.values()
    )

    path.sort(
        key=lambda p: p["frame"]
    )

    return path


# ------------------------------------------------------------
# Quadratic fit
# ------------------------------------------------------------

def quadratic_fit(points):

    if len(points) < 5:
        return None

    try:

        import numpy as np

        x = np.array(
            [
                p["frame"]
                for p in points
            ],
            dtype=float
        )

        y = np.array(
            [
                p["y"]
                for p in points
            ],
            dtype=float
        )

        # Normalize frame coordinate to improve numerical
        # stability.
        x0 = x.mean()

        xn = x - x0

        coefficients = np.polyfit(
            xn,
            y,
            2
        )

        a, b, c = coefficients

        predicted = (
            a * xn * xn
            + b * xn
            + c
        )

        ss_res = float(
            ((y - predicted) ** 2).sum()
        )

        ss_tot = float(
            ((y - y.mean()) ** 2).sum()
        )

        if ss_tot <= 1e-9:

            r2 = 0.0

        else:

            r2 = (
                1.0
                - ss_res / ss_tot
            )

        # A positive quadratic coefficient means the parabola
        # opens upward in image coordinates, corresponding to
        # an arc that rises to a minimum Y and then falls.
        opens_upward = (
            a > 0
        )

        return {
            "a": float(a),
            "b": float(b),
            "c": float(c),
            "r2": float(r2),
            "opens_upward": opens_upward,
            "center_frame": float(x0)
        }

    except Exception:

        return None


# ------------------------------------------------------------
# Validate path
# ------------------------------------------------------------

def validate_path(
    path
):

    if len(path) < MIN_POINTS:
        return None

    path = sorted(
        path,
        key=lambda p: p["frame"]
    )

    start = path[0]
    end = path[-1]

    span = (
        end["frame"]
        - start["frame"]
    )

    if span < MIN_SPAN:
        return None

    if span > MAX_SPAN:
        return None

    # --------------------------------------------------------
    # Find observed apex = minimum Y.
    # --------------------------------------------------------

    apex_index = min(
        range(len(path)),
        key=lambda j:
            path[j]["y"]
    )

    apex = path[
        apex_index
    ]

    rise_side = path[
        :apex_index + 1
    ]

    fall_side = path[
        apex_index:
    ]

    if len(rise_side) < 5:
        return None

    if len(fall_side) < 5:
        return None

    rise = (
        rise_side[0]["y"]
        - apex["y"]
    )

    fall = (
        fall_side[-1]["y"]
        - apex["y"]
    )

    if rise < MIN_RISE:
        return None

    if fall < MIN_FALL:
        return None

    # --------------------------------------------------------
    # Frame gaps.
    # --------------------------------------------------------

    gaps = []

    for j in range(
        1,
        len(path)
    ):

        gap = (
            path[j]["frame"]
            - path[j - 1]["frame"]
        )

        if gap <= 0:
            return None

        gaps.append(gap)

        if gap > MAX_GAP:
            return None

    coverage = (
        len(path)
        / (span + 1)
    )

    if coverage < MIN_COVERAGE:
        return None

    # --------------------------------------------------------
    # Direction consistency.
    #
    # We don't demand perfect monotonicity.
    # --------------------------------------------------------

    rise_total = 0
    rise_expected = 0

    for j in range(
        1,
        len(rise_side)
    ):

        dy = (
            rise_side[j]["y"]
            - rise_side[j - 1]["y"]
        )

        if abs(dy) < 2.0:
            continue

        rise_total += 1

        if dy < 0:
            rise_expected += 1

    fall_total = 0
    fall_expected = 0

    for j in range(
        1,
        len(fall_side)
    ):

        dy = (
            fall_side[j]["y"]
            - fall_side[j - 1]["y"]
        )

        if abs(dy) < 2.0:
            continue

        fall_total += 1

        if dy > 0:
            fall_expected += 1

    rise_fraction = (
        rise_expected / rise_total
        if rise_total
        else 0.0
    )

    fall_fraction = (
        fall_expected / fall_total
        if fall_total
        else 0.0
    )

    if rise_fraction < MIN_DIRECTION_FRACTION:
        return None

    if fall_fraction < MIN_DIRECTION_FRACTION:
        return None

    # --------------------------------------------------------
    # Quadratic fit.
    # --------------------------------------------------------

    fit = quadratic_fit(
        path
    )

    if fit is None:
        return None

    if not fit["opens_upward"]:
        return None

    if fit["r2"] < MIN_R2:
        return None

    # --------------------------------------------------------
    # Observation quality.
    # --------------------------------------------------------

    mean_quality = (
        sum(
            p["quality"]
            for p in path
        )
        / len(path)
    )

    speeds = []

    for j in range(
        1,
        len(path)
    ):

        speeds.append(
            speed(
                path[j - 1],
                path[j]
            )
        )

    median_speed = median(
        speeds
    )

    max_speed = max(
        speeds
    )

    # --------------------------------------------------------
    # Structural score.
    # --------------------------------------------------------

    rise_score = min(
        1.0,
        rise / 100.0
    )

    fall_score = min(
        1.0,
        fall / 80.0
    )

    direction_score = (
        rise_fraction
        + fall_fraction
    ) / 2.0

    fit_score = max(
        0.0,
        min(
            1.0,
            fit["r2"]
        )
    )

    coverage_score = min(
        1.0,
        coverage
    )

    structural_score = (
        0.20 * rise_score
        + 0.15 * fall_score
        + 0.20 * direction_score
        + 0.25 * fit_score
        + 0.10 * coverage_score
        + 0.10 * mean_quality
    )

    return {

        "start_frame":
            start["frame"],

        "end_frame":
            end["frame"],

        "apex_frame":
            apex["frame"],

        "points":
            len(path),

        "span_frames":
            span,

        "coverage":
            coverage,

        "rise_px":
            rise,

        "fall_px":
            fall,

        "apex_y":
            apex["y"],

        "max_gap":
            max(gaps),

        "median_speed":
            median_speed,

        "max_speed":
            max_speed,

        "rise_direction_fraction":
            rise_fraction,

        "fall_direction_fraction":
            fall_fraction,

        "y_r2":
            fit["r2"],

        "mean_quality":
            mean_quality,

        "structural_score":
            structural_score
    }


# ------------------------------------------------------------
# Deduplicate
# ------------------------------------------------------------

def overlap_ratio(a, b):

    start = max(
        a["start_frame"],
        b["start_frame"]
    )

    end = min(
        a["end_frame"],
        b["end_frame"]
    )

    if end < start:
        return 0.0

    overlap = (
        end - start + 1
    )

    span_a = (
        a["end_frame"]
        - a["start_frame"]
        + 1
    )

    span_b = (
        b["end_frame"]
        - b["start_frame"]
        + 1
    )

    smaller = min(
        span_a,
        span_b
    )

    return (
        overlap / smaller
        if smaller > 0
        else 0.0
    )


def deduplicate(candidates):

    candidates.sort(
        key=lambda c: (
            c["structural_score"],
            c["points"]
        ),
        reverse=True
    )

    selected = []

    for candidate in candidates:

        duplicate = False

        for existing in selected:

            if overlap_ratio(
                candidate,
                existing
            ) >= 0.60:

                duplicate = True
                break

        if not duplicate:

            selected.append(
                candidate
            )

    selected.sort(
        key=lambda c:
            c["start_frame"]
    )

    return selected


# ------------------------------------------------------------
# Save CSV
# ------------------------------------------------------------

def save_csv(candidates):

    fields = [

        "candidate_id",

        "start_frame",
        "end_frame",
        "apex_frame",

        "points",
        "span_frames",

        "coverage",

        "rise_px",
        "fall_px",

        "apex_y",

        "max_gap",

        "median_speed",
        "max_speed",

        "rise_direction_fraction",
        "fall_direction_fraction",

        "y_r2",

        "mean_quality",

        "structural_score"
    ]

    with open(
        OUTPUT_CSV,
        "w",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fields
        )

        writer.writeheader()

        for n, candidate in enumerate(
            candidates,
            start=1
        ):

            row = {
                field:
                    candidate[field]
                for field in fields
                if field != "candidate_id"
            }

            row[
                "candidate_id"
            ] = n

            writer.writerow(
                row
            )


# ------------------------------------------------------------
# Save JSON
# ------------------------------------------------------------

def save_json(
    fps,
    total,
    accepted,
    rejected,
    apex_count,
    raw_count,
    candidates
):

    data = {

        "stage":
            "FULL_VIDEO_SHOT_CANDIDATE_ENGINE_V4",

        "input_csv":
            INPUT_CSV,

        "fps":
            fps,

        "detection_rows":
            total,

        "accepted_detections":
            accepted,

        "rejected_detections":
            rejected,

        "possible_apexes":
            apex_count,

        "raw_candidates":
            raw_count,

        "final_candidates":
            len(candidates),

        "evidence_contract": {

            "real_observations_only":
                True,

            "synthetic_points":
                False,

            "interpolation":
                False,

            "prediction":
                False,

            "kalman_filter":
                False,

            "trajectory_mutation":
                False,

            "make_miss":
                False
        },

        "candidates":
            candidates
    }

    with open(
        OUTPUT_JSON,
        "w"
    ) as file:

        json.dump(
            data,
            file,
            indent=2
        )


# ------------------------------------------------------------
# Save report
# ------------------------------------------------------------

def save_report(
    fps,
    total,
    accepted,
    rejected,
    apex_count,
    raw_count,
    candidates
):

    with open(
        OUTPUT_REPORT,
        "w"
    ) as file:

        file.write(
            "COURTVISION — FULL VIDEO "
            "SHOT CANDIDATE ENGINE V4\n"
        )

        file.write(
            "=" * 70
            + "\n\n"
        )

        file.write(
            f"Input: {INPUT_CSV}\n"
        )

        file.write(
            f"FPS: {fps:.6f}\n"
        )

        file.write(
            f"Detection rows: {total}\n"
        )

        file.write(
            f"Accepted detections: {accepted}\n"
        )

        file.write(
            f"Rejected detections: {rejected}\n"
        )

        file.write(
            f"Possible apexes: {apex_count}\n"
        )

        file.write(
            f"Raw candidates: {raw_count}\n"
        )

        file.write(
            f"Final candidates: {len(candidates)}\n\n"
        )

        file.write(
            "DISCOVERED CANDIDATES\n"
        )

        file.write(
            "-" * 70
            + "\n"
        )

        for n, c in enumerate(
            candidates,
            start=1
        ):

            start_time = (
                c["start_frame"] / fps
                if fps > 0
                else 0
            )

            end_time = (
                c["end_frame"] / fps
                if fps > 0
                else 0
            )

            apex_time = (
                c["apex_frame"] / fps
                if fps > 0
                else 0
            )

            file.write(
                f"\nCandidate {n}\n"
            )

            file.write(
                f"  Frames: "
                f"{c['start_frame']} -> "
                f"{c['end_frame']}\n"
            )

            file.write(
                f"  Time: "
                f"{start_time:.3f}s -> "
                f"{end_time:.3f}s\n"
            )

            file.write(
                f"  Apex: "
                f"{c['apex_frame']} "
                f"({apex_time:.3f}s)\n"
            )

            file.write(
                f"  Points: "
                f"{c['points']}\n"
            )

            file.write(
                f"  Rise: "
                f"{c['rise_px']:.3f}px\n"
            )

            file.write(
                f"  Fall: "
                f"{c['fall_px']:.3f}px\n"
            )

            file.write(
                f"  Coverage: "
                f"{c['coverage']:.3f}\n"
            )

            file.write(
                f"  Y R2: "
                f"{c['y_r2']:.3f}\n"
            )

            file.write(
                f"  Rise direction fraction: "
                f"{c['rise_direction_fraction']:.3f}\n"
            )

            file.write(
                f"  Fall direction fraction: "
                f"{c['fall_direction_fraction']:.3f}\n"
            )

            file.write(
                f"  Structural score: "
                f"{c['structural_score']:.3f}\n"
            )

        file.write(
            "\nEVIDENCE CONTRACT\n"
        )

        file.write(
            "-" * 70
            + "\n"
        )

        file.write(
            "Real observations only: TRUE\n"
        )

        file.write(
            "Synthetic points: FALSE\n"
        )

        file.write(
            "Interpolation: FALSE\n"
        )

        file.write(
            "Prediction: FALSE\n"
        )

        file.write(
            "Kalman filter: FALSE\n"
        )

        file.write(
            "Trajectory mutation: FALSE\n"
        )

        file.write(
            "Make/Miss: NOT PERFORMED\n"
        )


# ------------------------------------------------------------
# MAIN
# ------------------------------------------------------------

def main():

    print()
    print("=" * 70)
    print(
        "COURTVISION — FULL VIDEO "
        "SHOT CANDIDATE ENGINE V4"
    )
    print("=" * 70)
    print()

    print(
        "[1/5] Loading validated detections..."
    )

    (
        by_frame,
        total,
        accepted,
        rejected
    ) = load_detections()

    print(
        f"      Detection rows: {total}"
    )

    print(
        f"      Accepted: {accepted}"
    )

    print(
        f"      Rejected: {rejected}"
    )

    print()
    print(
        "[2/5] Finding possible apexes..."
    )

    apexes = find_apexes(
        by_frame
    )

    print(
        f"      Possible apexes: "
        f"{len(apexes)}"
    )

    print()
    print(
        "[3/5] Building real observation "
        "paths around apexes..."
    )

    raw_candidates = []

    for n, apex in enumerate(
        apexes,
        start=1
    ):

        path = build_path(
            by_frame,
            apex
        )

        candidate = validate_path(
            path
        )

        if candidate is not None:

            raw_candidates.append(
                candidate
            )

        if n % 100 == 0:

            print(
                f"      Apexes checked: "
                f"{n}/{len(apexes)}"
            )

    print(
        f"      Raw candidates: "
        f"{len(raw_candidates)}"
    )

    print()
    print(
        "[4/5] Deduplicating overlapping candidates..."
    )

    candidates = deduplicate(
        raw_candidates
    )

    print(
        f"      Final candidates: "
        f"{len(candidates)}"
    )

    fps = estimate_fps(
        by_frame
    )

    print()
    print(
        "[5/5] Saving outputs..."
    )

    save_csv(
        candidates
    )

    save_json(
        fps,
        total,
        accepted,
        rejected,
        len(apexes),
        len(raw_candidates),
        candidates
    )

    save_report(
        fps,
        total,
        accepted,
        rejected,
        len(apexes),
        len(raw_candidates),
        candidates
    )

    print()
    print("=" * 70)
    print(
        "SHOT CANDIDATE ENGINE V4 COMPLETE"
    )
    print("=" * 70)
    print()

    print(
        f"Detection rows: {total}"
    )

    print(
        f"Accepted detections: {accepted}"
    )

    print(
        f"Possible apexes: {len(apexes)}"
    )

    print(
        f"Raw candidates: {len(raw_candidates)}"
    )

    print(
        f"FINAL SHOT CANDIDATES: {len(candidates)}"
    )

    print()

    if candidates:

        print(
            "DISCOVERED CANDIDATES"
        )

        print(
            "-" * 70
        )

        for n, c in enumerate(
            candidates,
            start=1
        ):

            if fps > 0:

                start_time = (
                    c["start_frame"] / fps
                )

                end_time = (
                    c["end_frame"] / fps
                )

                apex_time = (
                    c["apex_frame"] / fps
                )

            else:

                start_time = 0
                end_time = 0
                apex_time = 0

            print(
                f"Candidate {n:>2}: "
                f"{c['start_frame']}-"
                f"{c['end_frame']} | "
                f"apex={c['apex_frame']} | "
                f"{start_time:.2f}s-"
                f"{end_time:.2f}s | "
                f"R2={c['y_r2']:.3f} | "
                f"score="
                f"{c['structural_score']:.3f}"
            )

    else:

        print(
            "NO SHOT CANDIDATES FOUND."
        )

    print()

    print(
        "Outputs:"
    )

    print(
        f"  {OUTPUT_CSV}"
    )

    print(
        f"  {OUTPUT_JSON}"
    )

    print(
        f"  {OUTPUT_REPORT}"
    )

    print()


if __name__ == "__main__":
    main()