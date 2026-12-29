import csv
import json
import math
import os

import cv2
from ultralytics import YOLO


# ============================================================
# COURTVISION — SHOT RELEASE ENGINE V4
# ============================================================
#
# PURPOSE
#
# Estimate ONE release event for each distinct shot-like
# event discovered by the V4 flight candidate engine.
#
# V4 improvement over previous release engine:
#
#     Multiple overlapping V4 candidates can represent the
#     SAME physical event.
#
#     Example:
#
#         3891
#         3893
#         3893
#
#     becomes:
#
#         ONE release event
#
# The strongest release estimate is retained.
#
# IMPORTANT:
#
# This is still a RELEASE CANDIDATE engine.
#
# It does NOT decide:
#     - whether the event is definitely a shot
#     - Make/Miss
#     - shooter identity
#     - player identity
#     - court geometry
#
# Evidence:
#     REAL validated ball observations
#     REAL video frames
#     REAL YOLO person detections
#
# No:
#     interpolation
#     prediction
#     Kalman filtering
#     synthetic ball points
# ============================================================


# ------------------------------------------------------------
# INPUTS
# ------------------------------------------------------------

VIDEO_PATH = "../basketball_partB.mp4"

MODEL_PATH = "../yolo11n.pt"

V4_CANDIDATE_CSV = "shot_candidates_v4.csv"

BALL_CSV = "../detection_partB_v2.csv"


# ------------------------------------------------------------
# OUTPUTS
# ------------------------------------------------------------

OUTPUT_CSV = "shot_release_candidates_v1.csv"

OUTPUT_JSON = "shot_release_candidates_v1.json"

OUTPUT_REPORT = "shot_release_candidates_v1_report.txt"

PREVIEW_DIR = "shot_release_previews_v1"


# ------------------------------------------------------------
# YOLO
# ------------------------------------------------------------

PERSON_CLASS = 0

PERSON_CONFIDENCE = 0.25

IMAGE_SIZE = 960


# ------------------------------------------------------------
# SEARCH WINDOW
# ------------------------------------------------------------

LOOKBACK_FRAMES = 70

MAX_FRAMES_BEFORE_APEX = 35


# ------------------------------------------------------------
# PLAYER / BALL RELATIONSHIP
# ------------------------------------------------------------

MAX_ASSOCIATION_DISTANCE = 180.0


# ------------------------------------------------------------
# FLIGHT TEST
# ------------------------------------------------------------

FORWARD_WINDOW = 10

MIN_UPWARD_MOVEMENT = 10.0

MIN_UPWARD_STEPS = 4


# ------------------------------------------------------------
# SEPARATION SUPPORT
# ------------------------------------------------------------

MIN_DISTANCE_INCREASE = 5.0


# ------------------------------------------------------------
# RELEASE DEDUPLICATION
# ------------------------------------------------------------
#
# Releases within this many frames are treated as the same
# physical event.
#
# At 59.94 FPS:
#
#     30 frames ≈ 0.50 sec
#     45 frames ≈ 0.75 sec
#
# We use 30 because genuinely separate shots should normally
# have more temporal separation than this.
# ------------------------------------------------------------

RELEASE_DEDUP_FRAMES = 30


# ------------------------------------------------------------
# PREVIEW
# ------------------------------------------------------------

PREVIEW_BEFORE = 1.0

PREVIEW_AFTER = 1.8


# ============================================================
# HELPERS
# ============================================================


def to_int(value):

    try:
        return int(value)

    except Exception:
        return 0


def to_float(value):

    try:
        return float(value)

    except Exception:
        return 0.0


def distance(
    x1,
    y1,
    x2,
    y2
):

    return math.sqrt(
        (x2 - x1) ** 2
        +
        (y2 - y1) ** 2
    )


# ============================================================
# LOAD V4 CANDIDATES
# ============================================================


def load_v4_candidates():

    if not os.path.exists(
        V4_CANDIDATE_CSV
    ):

        raise FileNotFoundError(
            f"V4 candidate file not found: "
            f"{V4_CANDIDATE_CSV}"
        )

    candidates = []

    with open(
        V4_CANDIDATE_CSV,
        "r",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        for row in reader:

            candidates.append({

                "candidate_id":
                    to_int(
                        row["candidate_id"]
                    ),

                "start_frame":
                    to_int(
                        row["start_frame"]
                    ),

                "end_frame":
                    to_int(
                        row["end_frame"]
                    ),

                "apex_frame":
                    to_int(
                        row["apex_frame"]
                    ),

                "points":
                    to_int(
                        row["points"]
                    ),

                "coverage":
                    to_float(
                        row["coverage"]
                    ),

                "rise_px":
                    to_float(
                        row["rise_px"]
                    ),

                "fall_px":
                    to_float(
                        row["fall_px"]
                    ),

                "y_r2":
                    to_float(
                        row["y_r2"]
                    ),

                "mean_quality":
                    to_float(
                        row["mean_quality"]
                    ),

                "structural_score":
                    to_float(
                        row["structural_score"]
                    )
            })

    return candidates


# ============================================================
# LOAD VALIDATED BALL DETECTIONS
# ============================================================


def load_ball_data():

    if not os.path.exists(
        BALL_CSV
    ):

        raise FileNotFoundError(
            f"Ball CSV not found: {BALL_CSV}"
        )

    ball_by_frame = {}

    with open(
        BALL_CSV,
        "r",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        for row in reader:

            frame = to_int(
                row["frame"]
            )

            ball_by_frame[
                frame
            ] = {

                "frame":
                    frame,

                "time_sec":
                    to_float(
                        row["time_sec"]
                    ),

                "x":
                    to_float(
                        row["x"]
                    ),

                "y":
                    to_float(
                        row["y"]
                    ),

                "quality":
                    (
                        0.55
                        *
                        to_float(
                            row[
                                "verification_score"
                            ]
                        )
                        +
                        0.45
                        *
                        to_float(
                            row[
                                "yolo_confidence"
                            ]
                        )
                    )
            }

    return ball_by_frame


# ============================================================
# PERSON DETECTION
# ============================================================


def detect_people(
    model,
    frame
):

    results = model.predict(
        source=frame,
        imgsz=IMAGE_SIZE,
        conf=PERSON_CONFIDENCE,
        classes=[PERSON_CLASS],
        verbose=False
    )

    people = []

    if not results:
        return people

    boxes = results[0].boxes

    if boxes is None:
        return people

    for box in boxes:

        x1, y1, x2, y2 = (
            box.xyxy[0].tolist()
        )

        confidence = float(
            box.conf[0]
        )

        upper_x = (
            x1 + x2
        ) / 2.0

        upper_y = (
            y1
            +
            0.32
            *
            (y2 - y1)
        )

        people.append({

            "x1": x1,
            "y1": y1,

            "x2": x2,
            "y2": y2,

            "upper_x":
                upper_x,

            "upper_y":
                upper_y,

            "confidence":
                confidence
        })

    return people


# ============================================================
# BALL / PLAYER RELATIONSHIP
# ============================================================


def get_ball_player_relation(
    ball,
    people
):

    if not people:
        return None

    bx = ball["x"]
    by = ball["y"]

    best = None

    for person in people:

        upper_distance = distance(
            bx,
            by,
            person["upper_x"],
            person["upper_y"]
        )

        dx = max(
            person["x1"] - bx,
            0,
            bx - person["x2"]
        )

        dy = max(
            person["y1"] - by,
            0,
            by - person["y2"]
        )

        box_distance = math.sqrt(
            dx * dx
            +
            dy * dy
        )

        combined_distance = min(
            upper_distance,
            box_distance + 15.0
        )

        relation = {

            "distance":
                combined_distance,

            "upper_distance":
                upper_distance,

            "box_distance":
                box_distance
        }

        if (
            best is None
            or combined_distance
            < best["distance"]
        ):

            best = relation

    return best


# ============================================================
# GET SEARCH FRAMES
# ============================================================


def get_search_frames(
    candidate,
    ball_by_frame
):

    start = candidate[
        "start_frame"
    ]

    apex = candidate[
        "apex_frame"
    ]

    search_start = max(
        0,
        start - LOOKBACK_FRAMES
    )

    search_end = max(
        search_start,
        apex - 1
    )

    search_end = min(
        search_end,
        apex - 1
    )

    frames = [

        frame

        for frame in sorted(
            ball_by_frame.keys()
        )

        if search_start
        <= frame
        <= search_end
    ]

    return frames


# ============================================================
# EVALUATE POSSIBLE RELEASE
# ============================================================


def evaluate_release_point(
    idx,
    frames,
    ball_by_frame,
    person_context
):

    if idx < 3:
        return None

    if (
        idx + FORWARD_WINDOW
        >= len(frames)
    ):

        return None

    release_frame = frames[
        idx
    ]

    ball = ball_by_frame[
        release_frame
    ]

    # --------------------------------------------------------
    # Previous player association
    # --------------------------------------------------------

    before_relations = []

    for j in range(
        max(0, idx - 8),
        idx
    ):

        relation = person_context.get(
            frames[j]
        )

        if relation is not None:

            before_relations.append(
                relation
            )

    if len(before_relations) < 2:
        return None

    closest_before = min(
        r["distance"]
        for r in before_relations
    )

    if (
        closest_before
        > MAX_ASSOCIATION_DISTANCE
    ):

        return None

    # --------------------------------------------------------
    # Future ball movement
    # --------------------------------------------------------

    future_frames = frames[
        idx + 1:
        idx + 1 + FORWARD_WINDOW
    ]

    future_y = [

        ball_by_frame[
            frame
        ]["y"]

        for frame in future_frames
    ]

    if len(future_y) < 4:
        return None

    upward_steps = 0

    max_upward = 0.0

    total_upward = 0.0

    previous_y = ball["y"]

    for y in future_y:

        upward = (
            previous_y
            -
            y
        )

        if upward > 0:

            upward_steps += 1

            total_upward += upward

            max_upward = max(
                max_upward,
                upward
            )

        previous_y = y

    if (
        total_upward
        < MIN_UPWARD_MOVEMENT
    ):

        return None

    if (
        upward_steps
        < MIN_UPWARD_STEPS
    ):

        return None

    # --------------------------------------------------------
    # Player distance after release
    # --------------------------------------------------------

    after_relations = []

    for frame in future_frames:

        relation = person_context.get(
            frame
        )

        if relation is not None:

            after_relations.append(
                relation
            )

    if not after_relations:
        return None

    after_distances = sorted(
        r["distance"]
        for r in after_relations
    )

    middle = (
        len(after_distances)
        // 2
    )

    median_after = (
        after_distances[
            middle
        ]
    )

    distance_increase = (
        median_after
        -
        closest_before
    )

    if (
        distance_increase
        < MIN_DISTANCE_INCREASE
    ):

        separation_support = 0.0

    else:

        separation_support = min(
            1.0,
            distance_increase
            / 100.0
        )

    # --------------------------------------------------------
    # Scores
    # --------------------------------------------------------

    upward_fraction = (
        upward_steps
        /
        len(future_y)
    )

    upward_score = min(
        1.0,
        total_upward
        / 50.0
    )

    sustained_score = min(
        1.0,
        upward_fraction
    )

    association_score = min(
        1.0,
        MAX_ASSOCIATION_DISTANCE
        /
        max(
            closest_before,
            1.0
        )
    )

    quality_score = ball[
        "quality"
    ]

    # --------------------------------------------------------
    # Release ranking score
    # --------------------------------------------------------

    score = (

        0.30
        * association_score

        + 0.30
        * upward_score

        + 0.20
        * sustained_score

        + 0.15
        * separation_support

        + 0.05
        * quality_score
    )

    return {

        "release_frame":
            release_frame,

        "release_time_sec":
            ball["time_sec"],

        "release_x":
            ball["x"],

        "release_y":
            ball["y"],

        "player_distance_before":
            closest_before,

        "player_distance_after":
            median_after,

        "distance_increase":
            distance_increase,

        "total_upward":
            total_upward,

        "upward_steps":
            upward_steps,

        "upward_fraction":
            upward_fraction,

        "association_score":
            association_score,

        "upward_score":
            upward_score,

        "sustained_score":
            sustained_score,

        "separation_support":
            separation_support,

        "ball_quality":
            quality_score,

        "release_score":
            score
    }


# ============================================================
# FIND BEST RELEASE FOR ONE V4 CANDIDATE
# ============================================================


def find_best_release(
    candidate,
    ball_by_frame,
    person_context
):

    frames = get_search_frames(
        candidate,
        ball_by_frame
    )

    if len(frames) < 8:

        return None

    possible = []

    for idx in range(
        3,
        len(frames) - FORWARD_WINDOW
    ):

        result = evaluate_release_point(
            idx,
            frames,
            ball_by_frame,
            person_context
        )

        if result is not None:

            possible.append(
                result
            )

    if not possible:
        return None

    possible.sort(
        key=lambda x:
            x["release_score"],
        reverse=True
    )

    return possible[0]


# ============================================================
# DEDUPLICATE RELEASE EVENTS
# ============================================================


def deduplicate_releases(
    releases
):

    if not releases:
        return []

    # Highest-quality candidates first.
    ranked = sorted(
        releases,
        key=lambda x:
            x["release_score"],
        reverse=True
    )

    selected = []

    for release in ranked:

        duplicate = False

        for existing in selected:

            frame_difference = abs(
                release["release_frame"]
                -
                existing["release_frame"]
            )

            if (
                frame_difference
                <= RELEASE_DEDUP_FRAMES
            ):

                duplicate = True
                break

        if not duplicate:

            selected.append(
                release
            )

    # Put events back into chronological order.
    selected.sort(
        key=lambda x:
            x["release_frame"]
    )

    return selected


# ============================================================
# CREATE PREVIEWS
# ============================================================


def create_previews(
    releases,
    fps,
    total_frames
):

    os.makedirs(
        PREVIEW_DIR,
        exist_ok=True
    )

    cap = cv2.VideoCapture(
        VIDEO_PATH
    )

    if not cap.isOpened():

        raise RuntimeError(
            "Could not open video."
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

    for n, release in enumerate(
        releases,
        start=1
    ):

        release_frame = release[
            "release_frame"
        ]

        start_frame = max(
            0,
            release_frame
            -
            int(
                PREVIEW_BEFORE
                * fps
            )
        )

        end_frame = min(
            total_frames - 1,
            release_frame
            +
            int(
                PREVIEW_AFTER
                * fps
            )
        )

        output_path = os.path.join(
            PREVIEW_DIR,
            f"release_{n:02d}.mp4"
        )

        writer = cv2.VideoWriter(
            output_path,
            cv2.VideoWriter_fourcc(
                *"mp4v"
            ),
            fps,
            (width, height)
        )

        cap.set(
            cv2.CAP_PROP_POS_FRAMES,
            start_frame
        )

        frame_number = start_frame

        while (
            frame_number
            <= end_frame
        ):

            ret, frame = cap.read()

            if not ret:
                break

            cv2.putText(
                frame,
                f"Release Candidate {n}",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (255, 255, 255),
                2,
                cv2.LINE_AA
            )

            cv2.putText(
                frame,
                f"Frame: {frame_number}",
                (20, 68),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (255, 255, 255),
                2,
                cv2.LINE_AA
            )

            cv2.putText(
                frame,
                f"Estimated release: "
                f"{release_frame}",
                (20, 101),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (255, 255, 255),
                2,
                cv2.LINE_AA
            )

            cv2.putText(
                frame,
                f"Score: "
                f"{release['release_score']:.3f}",
                (20, 134),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (255, 255, 255),
                2,
                cv2.LINE_AA
            )

            if (
                frame_number
                == release_frame
            ):

                cv2.putText(
                    frame,
                    "ESTIMATED RELEASE",
                    (20, height - 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.90,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA
                )

            writer.write(
                frame
            )

            frame_number += 1

        writer.release()

        print(
            f"      Preview {n}: "
            f"{start_frame} -> "
            f"{end_frame} saved"
        )

    cap.release()


# ============================================================
# MAIN
# ============================================================


def main():

    print()
    print("=" * 70)
    print(
        "COURTVISION — SHOT RELEASE ENGINE V4"
    )
    print("=" * 70)
    print()

    # --------------------------------------------------------
    # Check files
    # --------------------------------------------------------

    required_files = [

        VIDEO_PATH,

        MODEL_PATH,

        V4_CANDIDATE_CSV,

        BALL_CSV
    ]

    for path in required_files:

        if not os.path.exists(path):

            raise FileNotFoundError(
                f"Required file not found: {path}"
            )

    # --------------------------------------------------------
    # Load YOLO
    # --------------------------------------------------------

    print(
        "[1/6] Loading YOLO model..."
    )

    model = YOLO(
        MODEL_PATH
    )

    print(
        "      Model loaded."
    )

    # --------------------------------------------------------
    # Load V4 candidates
    # --------------------------------------------------------

    print()
    print(
        "[2/6] Loading V4 candidates..."
    )

    candidates = load_v4_candidates()

    print(
        f"      V4 candidates: "
        f"{len(candidates)}"
    )

    # --------------------------------------------------------
    # Load ball detections
    # --------------------------------------------------------

    print()
    print(
        "[3/6] Loading validated ball data..."
    )

    ball_by_frame = load_ball_data()

    print(
        f"      Ball observations: "
        f"{len(ball_by_frame)}"
    )

    # --------------------------------------------------------
    # Open video
    # --------------------------------------------------------

    cap = cv2.VideoCapture(
        VIDEO_PATH
    )

    if not cap.isOpened():

        raise RuntimeError(
            "Could not open video."
        )

    fps = cap.get(
        cv2.CAP_PROP_FPS
    )

    total_frames = int(
        cap.get(
            cv2.CAP_PROP_FRAME_COUNT
        )
    )

    print(
        f"      FPS: "
        f"{fps:.6f}"
    )

    print(
        f"      Total frames: "
        f"{total_frames}"
    )

    # --------------------------------------------------------
    # Build required context frames
    # --------------------------------------------------------

    print()
    print(
        "[4/6] Building player-ball context..."
    )

    required_frames = set()

    for candidate in candidates:

        frames = get_search_frames(
            candidate,
            ball_by_frame
        )

        for frame in frames:

            required_frames.add(
                frame
            )

        # Future frames for release evaluation.
        for frame in frames:

            for extra in range(
                1,
                FORWARD_WINDOW + 1
            ):

                future = (
                    frame
                    + extra
                )

                if future in ball_by_frame:

                    required_frames.add(
                        future
                    )

    required_frames = sorted(
        required_frames
    )

    print(
        f"      Context frames required: "
        f"{len(required_frames)}"
    )

    person_context = {}

    for count, target_frame in enumerate(
        required_frames,
        start=1
    ):

        cap.set(
            cv2.CAP_PROP_POS_FRAMES,
            target_frame
        )

        ret, frame = cap.read()

        if not ret:
            continue

        people = detect_people(
            model,
            frame
        )

        relation = get_ball_player_relation(
            ball_by_frame[
                target_frame
            ],
            people
        )

        person_context[
            target_frame
        ] = relation

        if count % 100 == 0:

            print(
                f"      Context: "
                f"{count}/"
                f"{len(required_frames)}"
            )

    cap.release()

    print(
        f"      Context frames built: "
        f"{len(person_context)}"
    )

    # --------------------------------------------------------
    # Find one release for each V4 candidate
    # --------------------------------------------------------

    print()
    print(
        "[5/6] Estimating releases..."
    )

    raw_releases = []

    for candidate in candidates:

        release = find_best_release(
            candidate,
            ball_by_frame,
            person_context
        )

        if release is None:

            print(
                f"      V4 Candidate "
                f"{candidate['candidate_id']}: "
                f"NO RELEASE EVIDENCE"
            )

            continue

        release[
            "v4_candidate_id"
        ] = candidate[
            "candidate_id"
        ]

        release[
            "v4_start_frame"
        ] = candidate[
            "start_frame"
        ]

        release[
            "v4_end_frame"
        ] = candidate[
            "end_frame"
        ]

        release[
            "v4_apex_frame"
        ] = candidate[
            "apex_frame"
        ]

        release[
            "v4_y_r2"
        ] = candidate[
            "y_r2"
        ]

        release[
            "v4_rise_px"
        ] = candidate[
            "rise_px"
        ]

        release[
            "v4_fall_px"
        ] = candidate[
            "fall_px"
        ]

        release[
            "v4_structural_score"
        ] = candidate[
            "structural_score"
        ]

        raw_releases.append(
            release
        )

        print(
            f"      V4 Candidate "
            f"{candidate['candidate_id']}: "
            f"release="
            f"{release['release_frame']} "
            f"({release['release_time_sec']:.2f}s) "
            f"| score="
            f"{release['release_score']:.3f}"
        )

    print()
    print(
        f"      Raw release estimates: "
        f"{len(raw_releases)}"
    )

    # --------------------------------------------------------
    # Deduplicate
    # --------------------------------------------------------

    releases = deduplicate_releases(
        raw_releases
    )

    print(
        f"      Distinct release events: "
        f"{len(releases)}"
    )

    # --------------------------------------------------------
    # Save CSV
    # --------------------------------------------------------

    print()
    print(
        "[6/6] Saving outputs..."
    )

    fields = [

        "release_candidate_id",

        "v4_candidate_id",

        "release_frame",
        "release_time_sec",

        "release_x",
        "release_y",

        "player_distance_before",
        "player_distance_after",

        "distance_increase",

        "total_upward",
        "upward_steps",
        "upward_fraction",

        "association_score",
        "upward_score",
        "sustained_score",
        "separation_support",

        "ball_quality",
        "release_score",

        "v4_start_frame",
        "v4_end_frame",
        "v4_apex_frame",

        "v4_y_r2",
        "v4_rise_px",
        "v4_fall_px",
        "v4_structural_score"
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

        for n, release in enumerate(
            releases,
            start=1
        ):

            row = {

                field:
                    release.get(
                        field
                    )

                for field in fields

                if field
                != "release_candidate_id"
            }

            row[
                "release_candidate_id"
            ] = n

            writer.writerow(
                row
            )

    # --------------------------------------------------------
    # Save JSON
    # --------------------------------------------------------

    json_data = {

        "stage":
            "SHOT_RELEASE_ENGINE_V4",

        "video":
            VIDEO_PATH,

        "v4_candidates":
            len(candidates),

        "raw_release_estimates":
            len(raw_releases),

        "distinct_release_events":
            len(releases),

        "deduplication_window_frames":
            RELEASE_DEDUP_FRAMES,

        "evidence_contract": {

            "validated_ball_observations":
                True,

            "real_video_frames":
                True,

            "person_detection":
                True,

            "synthetic_points":
                False,

            "interpolation":
                False,

            "prediction":
                False,

            "kalman_filter":
                False,

            "player_identity":
                False,

            "court_geometry":
                False,

            "make_miss":
                False
        },

        "release_events":
            releases
    }

    with open(
        OUTPUT_JSON,
        "w"
    ) as file:

        json.dump(
            json_data,
            file,
            indent=2
        )

    # --------------------------------------------------------
    # Save report
    # --------------------------------------------------------

    with open(
        OUTPUT_REPORT,
        "w"
    ) as file:

        file.write(
            "COURTVISION — SHOT RELEASE ENGINE V4\n"
        )

        file.write(
            "=" * 70
            + "\n\n"
        )

        file.write(
            f"V4 flight candidates: "
            f"{len(candidates)}\n"
        )

        file.write(
            f"Raw release estimates: "
            f"{len(raw_releases)}\n"
        )

        file.write(
            f"Distinct release events: "
            f"{len(releases)}\n"
        )

        file.write(
            f"Deduplication window: "
            f"{RELEASE_DEDUP_FRAMES} frames\n\n"
        )

        file.write(
            "DISTINCT RELEASE EVENTS\n"
        )

        file.write(
            "-" * 70
            + "\n"
        )

        for n, release in enumerate(
            releases,
            start=1
        ):

            file.write(
                f"\nRelease {n}\n"
            )

            file.write(
                f"  V4 candidate: "
                f"{release['v4_candidate_id']}\n"
            )

            file.write(
                f"  Release frame: "
                f"{release['release_frame']}\n"
            )

            file.write(
                f"  Release time: "
                f"{release['release_time_sec']:.3f}s\n"
            )

            file.write(
                f"  Player distance before: "
                f"{release['player_distance_before']:.2f}\n"
            )

            file.write(
                f"  Player distance after: "
                f"{release['player_distance_after']:.2f}\n"
            )

            file.write(
                f"  Distance increase: "
                f"{release['distance_increase']:.2f}\n"
            )

            file.write(
                f"  Total upward movement: "
                f"{release['total_upward']:.2f}\n"
            )

            file.write(
                f"  Upward steps: "
                f"{release['upward_steps']}\n"
            )

            file.write(
                f"  Release score: "
                f"{release['release_score']:.3f}\n"
            )

    # --------------------------------------------------------
    # Previews
    # --------------------------------------------------------

    create_previews(
        releases,
        fps,
        total_frames
    )

    # --------------------------------------------------------
    # Final
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print(
        "SHOT RELEASE ENGINE V4 COMPLETE"
    )
    print("=" * 70)
    print()

    print(
        f"V4 flight candidates: "
        f"{len(candidates)}"
    )

    print(
        f"Raw release estimates: "
        f"{len(raw_releases)}"
    )

    print(
        f"DISTINCT RELEASE EVENTS: "
        f"{len(releases)}"
    )

    print()

    if releases:

        print(
            "DISTINCT RELEASE EVENTS"
        )

        print(
            "-" * 70
        )

        for n, release in enumerate(
            releases,
            start=1
        ):

            print(
                f"Release {n}: "
                f"frame="
                f"{release['release_frame']} | "
                f"time="
                f"{release['release_time_sec']:.2f}s | "
                f"V4="
                f"{release['v4_candidate_id']} | "
                f"score="
                f"{release['release_score']:.3f}"
            )

    else:

        print(
            "NO RELEASE EVENTS FOUND."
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

    print(
        f"  {PREVIEW_DIR}/"
    )

    print()


if __name__ == "__main__":
    main()