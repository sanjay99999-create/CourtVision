# ============================================================
# COURTVISION PART B — TRACKING V1
# TEMPORAL BALL IDENTITY AUTHENTICATION
#
# INPUT:
#   detection_partB_v2.csv
#
# OUTPUT:
#   tracking_partB_v1.csv
#   tracking_partB_v1.mp4
#   tracking_partB_v1_report.txt
#
# HARD CONTRACT:
#   REAL DETECTIONS ONLY
#   NO INTERPOLATION
#   NO PREDICTION
#   NO KALMAN
#   NO SYNTHETIC POINTS
# ============================================================

import csv
import math
from pathlib import Path

import cv2


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

VIDEO_PATH = BASE_DIR / "basketball_partB.mp4"
INPUT_CSV = BASE_DIR / "detection_partB_v2.csv"

OUTPUT_CSV = BASE_DIR / "tracking_partB_v2.csv"
OUTPUT_VIDEO = BASE_DIR / "tracking_partB_v2.mp4"
OUTPUT_REPORT = BASE_DIR / "tracking_partB_v2_report.txt"


# ============================================================
# TRACKING PARAMETERS
# ============================================================

# At 59.94 FPS, allow short detector dropouts.
MAX_GAP = 8

# Maximum physically plausible image displacement per frame.
MAX_SPEED = 180.0

# Maximum displacement allowed across a gap.
MAX_GAP_SPEED = 220.0

# Minimum YOLO confidence for accepted observation.
MIN_YOLO = 0.06

# Minimum verification score.
MIN_SCORE = 0.22

# Track quality.
MIN_TRACK_POINTS = 5

# Tracks this short are not authenticated.
MIN_AUTH_POINTS = 8

# Maximum direction reversal.
# Large reversal is suspicious for identity switching.
MAX_TURN_DEG = 165.0


# ============================================================
# HELPERS
# ============================================================

def safe_float(v, default=0.0):
    try:
        return float(v)
    except Exception:
        return default


def safe_int(v, default=0):
    try:
        return int(v)
    except Exception:
        return default


def distance(a, b):
    return math.hypot(
        b["_x"] - a["_x"],
        b["_y"] - a["_y"]
    )


def angle_between(v1, v2):

    x1, y1 = v1
    x2, y2 = v2

    n1 = math.hypot(x1, y1)
    n2 = math.hypot(x2, y2)

    if n1 <= 1e-9 or n2 <= 1e-9:
        return 0.0

    dot = (
        x1 * x2
        +
        y1 * y2
    )

    c = dot / (n1 * n2)

    c = max(
        -1.0,
        min(1.0, c)
    )

    return math.degrees(
        math.acos(c)
    )


def observation_quality(row):

    yolo = safe_float(
        row["yolo_confidence"]
    )

    score = safe_float(
        row["verification_score"]
    )

    orange = safe_float(
        row["orange_support"]
    )

    shape = safe_float(
        row["shape_support"]
    )

    player = safe_float(
        row["player_penalty"]
    )

    quality = (
        0.45 * min(1.0, yolo / 0.50)
        +
        0.35 * score
        +
        0.10 * orange
        +
        0.10 * shape
        -
        0.20 * player
    )

    return max(
        0.0,
        min(1.0, quality)
    )


# ============================================================
# LOAD DETECTIONS
# ============================================================

def load_detections():

    rows = []

    with open(
        INPUT_CSV,
        "r",
        encoding="utf-8"
    ) as f:

        reader = csv.DictReader(f)

        for row in reader:

            frame = safe_int(
                row.get("frame")
            )

            row["_frame"] = frame
            row["_x"] = safe_float(
                row.get("x")
            )
            row["_y"] = safe_float(
                row.get("y")
            )
            row["_r"] = safe_float(
                row.get("radius")
            )

            row["_quality"] = observation_quality(
                row
            )

            rows.append(row)

    rows.sort(
        key=lambda r: (
            r["_frame"],
            -r["_quality"]
        )
    )

    return rows


# ============================================================
# GROUP BY FRAME
# ============================================================

def group_by_frame(rows):

    frames = {}

    for row in rows:

        frame = row["_frame"]

        frames.setdefault(
            frame,
            []
        ).append(row)

    return frames


# ============================================================
# LINK COST
# ============================================================

def link_cost(previous, current):

    gap = (
        current["_frame"]
        -
        previous["_frame"]
    )

    if gap <= 0:
        return None

    d = distance(
        previous,
        current
    )

    speed = d / gap

    max_allowed = (
        MAX_SPEED
        if gap == 1
        else MAX_GAP_SPEED
    )

    if speed > max_allowed:
        return None

    # --------------------------------------------------------
    # Radius continuity
    # --------------------------------------------------------

    r1 = previous["_r"]
    r2 = current["_r"]

    if r1 > 0 and r2 > 0:

        radius_ratio = min(
            r1,
            r2
        ) / max(
            r1,
            r2
        )

    else:

        radius_ratio = 0.5

    # --------------------------------------------------------
    # Detection confidence
    # --------------------------------------------------------

    q1 = previous["_quality"]
    q2 = current["_quality"]

    quality = (
        q1 + q2
    ) / 2.0

    # --------------------------------------------------------
    # Gap penalty
    # --------------------------------------------------------

    gap_penalty = (
        max(
            0,
            gap - 1
        )
        * 0.08
    )

    # --------------------------------------------------------
    # Distance cost
    # --------------------------------------------------------

    distance_cost = min(
        1.0,
        speed / MAX_GAP_SPEED
    )

    cost = (
        0.45 * distance_cost
        +
        0.20 * (1.0 - radius_ratio)
        +
        0.20 * (1.0 - quality)
        +
        gap_penalty
    )

    return cost


# ============================================================
# GREEDY TEMPORAL TRACKING
# ============================================================

def build_tracks(rows):

    frames = group_by_frame(rows)

    sorted_frames = sorted(
        frames.keys()
    )

    tracks = []

    active = []

    next_id = 1

    for frame_number in sorted_frames:

        candidates = frames[
            frame_number
        ]

        # ----------------------------------------------------
        # Remove expired tracks.
        # ----------------------------------------------------

        still_active = []

        for track in active:

            gap = (
                frame_number
                -
                track["last"]["_frame"]
            )

            if gap <= MAX_GAP:

                still_active.append(
                    track
                )

        active = still_active

        # ----------------------------------------------------
        # Candidate assignment.
        # ----------------------------------------------------

        available = list(
            candidates
        )

        assignments = []

        for track in active:

            best = None
            best_cost = None

            for candidate in available:

                cost = link_cost(
                    track["last"],
                    candidate
                )

                if cost is None:
                    continue

                if (
                    best_cost is None
                    or
                    cost < best_cost
                ):

                    best = candidate
                    best_cost = cost

            if best is not None:

                assignments.append(
                    (
                        track,
                        best,
                        best_cost
                    )
                )

                available.remove(
                    best
                )

        # ----------------------------------------------------
        # Apply assignments.
        # ----------------------------------------------------

        assigned_candidates = set()

        for track, candidate, cost in assignments:

            track["points"].append(
                candidate
            )

            track["last"] = candidate

            assigned_candidates.add(
                id(candidate)
            )

        # ----------------------------------------------------
        # Start new tracks from unused candidates.
        # ----------------------------------------------------

        for candidate in available:

            track = {
                "id": next_id,
                "points": [
                    candidate
                ],
                "last": candidate
            }

            next_id += 1

            active.append(
                track
            )

        # ----------------------------------------------------
        # Avoid runaway memory.
        # ----------------------------------------------------

        for track in active:

            if (
                len(track["points"])
                >= MIN_TRACK_POINTS
                and track not in tracks
            ):

                tracks.append(
                    track
                )

    return tracks


# ============================================================
# TRACK QUALITY
# ============================================================

def track_quality(track):

    points = track["points"]

    if not points:
        return 0.0

    mean_quality = sum(
        p["_quality"]
        for p in points
    ) / len(points)

    frame_span = (
        points[-1]["_frame"]
        -
        points[0]["_frame"]
        +
        1
    )

    density = (
        len(points)
        /
        max(1, frame_span)
    )

    density_score = min(
        1.0,
        density
    )

    # Longer tracks are better,
    # but do not let length dominate.
    length_score = min(
        1.0,
        len(points) / 40.0
    )

    score = (
        0.45 * mean_quality
        +
        0.30 * density_score
        +
        0.25 * length_score
    )

    return max(
        0.0,
        min(1.0, score)
    )


# ============================================================
# AUTHENTICATE TRACKS
# ============================================================

def authenticate_tracks(tracks):

    authenticated = []

    rejected = []

    for track in tracks:

        points = track["points"]

        if len(points) < MIN_AUTH_POINTS:

            rejected.append(
                (
                    track,
                    "TOO_SHORT"
                )
            )

            continue

        # ----------------------------------------------------
        # Real observation count.
        # ----------------------------------------------------

        real_points = len(points)

        # ----------------------------------------------------
        # Average quality.
        # ----------------------------------------------------

        quality = (
            sum(
                p["_quality"]
                for p in points
            )
            /
            real_points
        )

        # ----------------------------------------------------
        # Maximum observed speed.
        # ----------------------------------------------------

        max_speed = 0.0

        direction_reversals = 0

        previous_velocity = None

        for i in range(1, len(points)):

            a = points[i - 1]
            b = points[i]

            gap = (
                b["_frame"]
                -
                a["_frame"]
            )

            if gap <= 0:
                continue

            vx = (
                b["_x"]
                -
                a["_x"]
            ) / gap

            vy = (
                b["_y"]
                -
                a["_y"]
            ) / gap

            speed = math.hypot(
                vx,
                vy
            )

            max_speed = max(
                max_speed,
                speed
            )

            if previous_velocity is not None:

                turn = angle_between(
                    previous_velocity,
                    (vx, vy)
                )

                if turn > MAX_TURN_DEG:
                    direction_reversals += 1

            previous_velocity = (
                vx,
                vy
            )

        # ----------------------------------------------------
        # Require reasonable quality.
        # ----------------------------------------------------

        if quality < 0.30:

            rejected.append(
                (
                    track,
                    "LOW_QUALITY"
                )
            )

            continue

        # ----------------------------------------------------
        # Excessive reversals are suspicious.
        # ----------------------------------------------------

        if direction_reversals > 3:

            rejected.append(
                (
                    track,
                    "DIRECTION_REVERSAL"
                )
            )

            continue

        track["quality"] = quality
        track["max_speed"] = max_speed
        track["direction_reversals"] = (
            direction_reversals
        )

        authenticated.append(
            track
        )

    authenticated.sort(
        key=lambda t: (
            t["quality"],
            len(t["points"])
        ),
        reverse=True
    )

    return authenticated, rejected


# ============================================================
# WRITE CSV
# ============================================================

def write_csv(track):

    with open(
        OUTPUT_CSV,
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "track_id",
            "frame",
            "time_sec",
            "x",
            "y",
            "radius",
            "yolo_confidence",
            "verification_score",
            "quality",
            "source"
        ])

        for p in track["points"]:

            writer.writerow([
                track["id"],
                p["_frame"],
                p.get("time_sec", ""),
                f"{p['_x']:.3f}",
                f"{p['_y']:.3f}",
                f"{p['_r']:.3f}",
                p.get(
                    "yolo_confidence",
                    ""
                ),
                p.get(
                    "verification_score",
                    ""
                ),
                f"{p['_quality']:.6f}",
                "REAL_YOLO"
            ])


# ============================================================
# VISUALIZATION
# ============================================================

def render_video(track):

    cap = cv2.VideoCapture(
        str(VIDEO_PATH)
    )

    if not cap.isOpened():
        return False

    fps = cap.get(
        cv2.CAP_PROP_FPS
    )

    if fps <= 0:
        fps = 59.94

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

    fourcc = cv2.VideoWriter_fourcc(
        *"mp4v"
    )

    writer = cv2.VideoWriter(
        str(OUTPUT_VIDEO),
        fourcc,
        fps,
        (width, height)
    )

    point_map = {
        p["_frame"]: p
        for p in track["points"]
    }

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        frame_number = int(
            cap.get(
                cv2.CAP_PROP_POS_FRAMES
            )
        ) - 1

        p = point_map.get(
            frame_number
        )

        if p is not None:

            x = int(
                round(p["_x"])
            )

            y = int(
                round(p["_y"])
            )

            r = max(
                3,
                int(
                    round(p["_r"])
                )
            )

            cv2.circle(
                frame,
                (x, y),
                r,
                (0, 255, 0),
                2
            )

            cv2.circle(
                frame,
                (x, y),
                2,
                (0, 255, 0),
                -1
            )

            cv2.putText(
                frame,
                "AUTHENTIC BALL",
                (
                    max(5, x + 8),
                    max(20, y - 8)
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2,
                cv2.LINE_AA
            )

        cv2.putText(
            frame,
            "COURTVISION PART B - TRACKING V1",
            (20, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
            cv2.LINE_AA
        )

        writer.write(frame)

    cap.release()
    writer.release()

    return True


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 90)
    print("COURTVISION PART B — TRACKING V1")
    print("TEMPORAL BALL IDENTITY AUTHENTICATION")
    print("=" * 90)

    if not INPUT_CSV.exists():

        print(
            "ERROR: detection_partB_v2.csv not found:"
        )

        print(INPUT_CSV)

        return

    if not VIDEO_PATH.exists():

        print(
            "ERROR: basketball_partB.mp4 not found:"
        )

        print(VIDEO_PATH)

        return

    print()
    print("Input CSV:")
    print(INPUT_CSV)

    rows = load_detections()

    print()
    print(
        "Real detection observations:",
        len(rows)
    )

    if not rows:

        print(
            "ERROR: no detections."
        )

        return

    tracks = build_tracks(
        rows
    )

    print(
        "Temporal tracks created:",
        len(tracks)
    )

    authenticated, rejected = (
        authenticate_tracks(tracks)
    )

    print(
        "Authenticated tracks:",
        len(authenticated)
    )

    print(
        "Rejected tracks:",
        len(rejected)
    )

    if not authenticated:

        print()
        print(
            "NO AUTHENTICATED BALL TRACK."
        )

        print(
            "Nothing synthetic will be created."
        )

        report = f"""
==========================================================================================
COURTVISION PART B — TRACKING V1
==========================================================================================

Input detections       : {INPUT_CSV}
Detection observations : {len(rows)}
Temporal tracks        : {len(tracks)}
Authenticated tracks   : 0
Rejected tracks         : {len(rejected)}

IDENTITY DECISION
------------------------------------------------------------------------------------------
POST-DETECTION BALL IDENTITY COULD NOT BE AUTHENTICATED.

No trajectory was created.
No synthetic points were created.
No interpolation was performed.

==========================================================================================
"""

        with open(
            OUTPUT_REPORT,
            "w",
            encoding="utf-8"
        ) as f:
            f.write(report)

        return

    # --------------------------------------------------------
    # Select best authenticated track.
    # --------------------------------------------------------

    best = authenticated[0]

    write_csv(
        best
    )

    video_ok = render_video(
        best
    )

    start_frame = best["points"][0]["_frame"]
    end_frame = best["points"][-1]["_frame"]

    report = f"""
==========================================================================================
COURTVISION PART B — TRACKING V1
TEMPORAL BALL IDENTITY AUTHENTICATION
==========================================================================================

INPUT
------------------------------------------------------------------------------------------
Video                    : {VIDEO_PATH}
Detection CSV            : {INPUT_CSV}

DETECTION OBSERVATIONS
------------------------------------------------------------------------------------------
Real observations        : {len(rows)}
Temporal tracks created  : {len(tracks)}
Authenticated tracks     : {len(authenticated)}
Rejected tracks          : {len(rejected)}

AUTHENTICATED BALL TRACK
------------------------------------------------------------------------------------------
Track ID                 : {best["id"]}
Real observations        : {len(best["points"])}
Start frame              : {start_frame}
End frame                : {end_frame}
Frame span               : {end_frame - start_frame + 1}
Track quality            : {best["quality"]:.6f}
Maximum observed speed   : {best["max_speed"]:.3f}px/frame
Direction reversals     : {best["direction_reversals"]}

IDENTITY CONTRACT
------------------------------------------------------------------------------------------
YOLO observations only   : TRUE
Real observations only   : TRUE
Synthetic points         : FALSE
Interpolation            : FALSE
Prediction               : FALSE
Kalman                   : FALSE
Motion-created points    : FALSE
Trajectory mutation      : FALSE

IDENTITY DECISION
------------------------------------------------------------------------------------------
POST-DETECTION BALL IDENTITY AUTHENTICATED.

This is a temporal identity track.
It is NOT yet a shot trajectory.

NEXT STAGE
------------------------------------------------------------------------------------------
Authenticated ball track
        |
        v
Trajectory / shot segmentation
        |
        v
Shot detection

OUTPUT FILES
------------------------------------------------------------------------------------------
CSV                      : {OUTPUT_CSV}
VIDEO                    : {OUTPUT_VIDEO if video_ok else "FAILED"}
REPORT                   : {OUTPUT_REPORT}
==========================================================================================
"""

    with open(
        OUTPUT_REPORT,
        "w",
        encoding="utf-8"
    ) as f:
        f.write(report)

    print(report)


if __name__ == "__main__":
    main()