# ============================================================
# COURTVISION PART B — DETECTION V2
# YOLO-FIRST BROADCAST BALL DETECTION
#
# V2 PRINCIPLE:
#   YOLO acquires the basketball.
#   Orange / shape only VERIFY YOLO candidates.
#   Motion does NOT create detections.
#   No trajectory is created here.
#   No interpolation.
#   No Kalman.
#   No synthetic points.
#
# Based on the proven CourtVision YOLO architecture:
#   BALL_CLASS = 32
#   YOLO_IMGSZ = 960
#   YOLO_CONF = 0.005
#   YOLO_ACQUIRE_CONF = 0.06
# ============================================================

import csv
import math
import os
from pathlib import Path

import cv2
import numpy as np

try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

VIDEO_PATH = BASE_DIR / "basketball_partB.mp4"
MODEL_PATH = BASE_DIR / "yolo11n.pt"

OUTPUT_CSV = BASE_DIR / "detection_partB_v2.csv"
OUTPUT_VIDEO = BASE_DIR / "detection_partB_v2.mp4"
OUTPUT_REPORT = BASE_DIR / "detection_partB_v2_report.txt"


# ============================================================
# PROVEN YOLO SETTINGS
# ============================================================

PERSON_CLASS = 0
BALL_CLASS = 32

YOLO_IMGSZ = 960

# Proven low threshold for finding small basketballs.
YOLO_CONF = 0.005

# Stricter threshold for first acquisition.
YOLO_ACQUIRE_CONF = 0.06


# ============================================================
# BALL GEOMETRY
# ============================================================

MIN_RADIUS = 3.0
MAX_RADIUS = 130.0

MIN_ASPECT = 0.20


# ============================================================
# VISUAL VERIFICATION
# ============================================================

ORANGE_LOW_1 = np.array([3, 55, 55])
ORANGE_HIGH_1 = np.array([28, 255, 255])

ORANGE_LOW_2 = np.array([0, 40, 40])
ORANGE_HIGH_2 = np.array([35, 255, 255])


# ============================================================
# CANDIDATE LIMIT
# ============================================================

# Unlike V1, this is NOT a hard "always return 5".
# We only retain candidates that pass YOLO + verification.
MAX_OUTPUT_CANDIDATES = 4


# ============================================================
# SAFE FLOAT
# ============================================================

def safe_float(value, default=0.0):
    try:
        return float(value)
    except Exception:
        return default


# ============================================================
# ORANGE SUPPORT
# ============================================================

def orange_support(frame, x1, y1, x2, y2):
    """
    Orange is ONLY supporting evidence.

    It can never create a ball candidate by itself.
    """

    h, w = frame.shape[:2]

    x1 = max(0, min(w - 1, int(round(x1))))
    y1 = max(0, min(h - 1, int(round(y1))))
    x2 = max(x1 + 1, min(w, int(round(x2))))
    y2 = max(y1 + 1, min(h, int(round(y2))))

    crop = frame[y1:y2, x1:x2]

    if crop.size == 0:
        return 0.0

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)

    mask1 = cv2.inRange(
        hsv,
        ORANGE_LOW_1,
        ORANGE_HIGH_1
    )

    mask2 = cv2.inRange(
        hsv,
        ORANGE_LOW_2,
        ORANGE_HIGH_2
    )

    mask = cv2.bitwise_or(mask1, mask2)

    ratio = float(
        np.count_nonzero(mask)
        /
        max(1, mask.size)
    )

    return min(1.0, ratio * 3.0)


# ============================================================
# SHAPE SUPPORT
# ============================================================

def shape_support(frame, x1, y1, x2, y2):
    """
    Measures whether the YOLO box contains a reasonably
    circular orange/ball-like region.

    This is verification only.
    """

    h, w = frame.shape[:2]

    x1 = max(0, min(w - 1, int(round(x1))))
    y1 = max(0, min(h - 1, int(round(y1))))
    x2 = max(x1 + 1, min(w, int(round(x2))))
    y2 = max(y1 + 1, min(h, int(round(y2))))

    crop = frame[y1:y2, x1:x2]

    if crop.size == 0:
        return 0.0

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)

    mask1 = cv2.inRange(
        hsv,
        ORANGE_LOW_1,
        ORANGE_HIGH_1
    )

    mask2 = cv2.inRange(
        hsv,
        ORANGE_LOW_2,
        ORANGE_HIGH_2
    )

    mask = cv2.bitwise_or(mask1, mask2)

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if not contours:
        return 0.0

    best = 0.0

    for contour in contours:

        area = cv2.contourArea(contour)

        if area < 2:
            continue

        perimeter = cv2.arcLength(
            contour,
            True
        )

        if perimeter <= 1e-6:
            continue

        circularity = (
            4.0
            * math.pi
            * area
            /
            (perimeter * perimeter)
        )

        circularity = max(
            0.0,
            min(1.0, circularity)
        )

        best = max(
            best,
            circularity
        )

    return float(best)


# ============================================================
# PERSON OVERLAP
# ============================================================

def person_overlap(
    ball_box,
    people
):
    """
    Returns overlap ratio between ball box and nearby people.

    This is a penalty, NOT an absolute rejection.
    The ball can legitimately overlap a player's body/hands.
    """

    bx1, by1, bx2, by2 = ball_box

    bw = max(1.0, bx2 - bx1)
    bh = max(1.0, by2 - by1)

    ball_area = bw * bh

    if ball_area <= 0:
        return 0.0

    best = 0.0

    for p in people:

        px1 = p["x1"]
        py1 = p["y1"]
        px2 = p["x2"]
        py2 = p["y2"]

        ix1 = max(bx1, px1)
        iy1 = max(by1, py1)
        ix2 = min(bx2, px2)
        iy2 = min(by2, py2)

        iw = max(0.0, ix2 - ix1)
        ih = max(0.0, iy2 - iy1)

        intersection = iw * ih

        ratio = intersection / ball_area

        best = max(best, ratio)

    return min(1.0, best)


# ============================================================
# YOLO DETECTION
# ============================================================

def run_yolo(model, frame):
    """
    Returns:
        ball_candidates,
        people
    """

    balls = []
    people = []

    results = model.predict(
        source=frame,
        imgsz=YOLO_IMGSZ,
        conf=YOLO_CONF,
        classes=[
            PERSON_CLASS,
            BALL_CLASS
        ],
        verbose=False
    )

    for result in results:

        if result.boxes is None:
            continue

        for box in result.boxes:

            try:
                xyxy = (
                    box.xyxy[0]
                    .detach()
                    .cpu()
                    .numpy()
                )

                confidence = safe_float(
                    box.conf[0]
                    .detach()
                    .cpu()
                    .numpy()
                )

                cls = int(
                    box.cls[0]
                    .detach()
                    .cpu()
                    .numpy()
                )

            except Exception:
                continue

            if len(xyxy) != 4:
                continue

            x1, y1, x2, y2 = map(
                float,
                xyxy
            )

            # ------------------------------------------------
            # PERSON
            # ------------------------------------------------

            if cls == PERSON_CLASS:

                people.append({
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2,
                    "confidence": confidence
                })

                continue

            # ------------------------------------------------
            # BALL ONLY
            # ------------------------------------------------

            if cls != BALL_CLASS:
                continue

            width = max(
                1.0,
                x2 - x1
            )

            height = max(
                1.0,
                y2 - y1
            )

            radius = (
                max(width, height)
                /
                2.0
            )

            if radius < MIN_RADIUS:
                continue

            if radius > MAX_RADIUS:
                continue

            aspect = (
                min(width, height)
                /
                max(width, height)
            )

            if aspect < MIN_ASPECT:
                continue

            balls.append({
                "x": (x1 + x2) / 2.0,
                "y": (y1 + y2) / 2.0,
                "r": radius,

                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,

                "yolo": confidence,
                "source": "YOLO"
            })

    return balls, people


# ============================================================
# SCORE YOLO CANDIDATE
# ============================================================

def score_candidate(
    frame,
    candidate,
    people
):
    """
    Score ONLY YOLO-produced candidates.

    No motion detector is allowed here.
    """

    yolo = safe_float(
        candidate.get("yolo", 0.0)
    )

    x1 = candidate["x1"]
    y1 = candidate["y1"]
    x2 = candidate["x2"]
    y2 = candidate["y2"]

    orange = orange_support(
        frame,
        x1,
        y1,
        x2,
        y2
    )

    shape = shape_support(
        frame,
        x1,
        y1,
        x2,
        y2
    )

    player = person_overlap(
        (
            x1,
            y1,
            x2,
            y2
        ),
        people
    )

    # Normalize YOLO confidence.
    # 0.06 is meaningful acquisition confidence.
    yolo_score = min(
        1.0,
        yolo / 0.50
    )

    # Stronger visual support helps.
    independent = max(
        orange,
        shape
    )

    # Player overlap is a penalty,
    # but NOT an automatic rejection.
    player_penalty = min(
        1.0,
        player
    )

    score = (
        0.55 * yolo_score
        +
        0.20 * orange
        +
        0.15 * shape
        +
        0.10 * independent
        -
        0.20 * player_penalty
    )

    score = max(
        0.0,
        min(1.0, score)
    )

    candidate["score"] = float(score)
    candidate["orange"] = float(orange)
    candidate["shape"] = float(shape)
    candidate["player_penalty"] = float(
        player_penalty
    )

    return candidate


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 90)
    print("COURTVISION PART B — DETECTION V2")
    print("YOLO-FIRST BROADCAST BALL DETECTION")
    print("=" * 90)

    # --------------------------------------------------------
    # Check dependencies
    # --------------------------------------------------------

    if YOLO is None:
        print()
        print("ERROR: ultralytics is not installed.")
        print()
        print("Run:")
        print("pip install ultralytics")
        return

    # --------------------------------------------------------
    # Check files
    # --------------------------------------------------------

    if not VIDEO_PATH.exists():
        print(
            "ERROR: video not found:",
            VIDEO_PATH
        )
        return

    if not MODEL_PATH.exists():
        print(
            "ERROR: YOLO model not found:",
            MODEL_PATH
        )
        print()
        print(
            "Expected:",
            MODEL_PATH
        )
        return

    print()
    print("Input video:")
    print(VIDEO_PATH)

    print()
    print("YOLO model:")
    print(MODEL_PATH)

    # --------------------------------------------------------
    # Load YOLO
    # --------------------------------------------------------

    print()
    print("Loading YOLO...")

    try:
        model = YOLO(
            str(MODEL_PATH)
        )
    except Exception as e:
        print(
            "ERROR loading YOLO:",
            e
        )
        return

    print("YOLO loaded.")

    # --------------------------------------------------------
    # Open video
    # --------------------------------------------------------

    cap = cv2.VideoCapture(
        str(VIDEO_PATH)
    )

    if not cap.isOpened():
        print(
            "ERROR: Could not open video."
        )
        return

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

    total_frames = int(
        cap.get(
            cv2.CAP_PROP_FRAME_COUNT
        )
    )

    print()
    print(
        f"FPS       : {fps:.3f}"
    )
    print(
        f"Resolution: {width} x {height}"
    )
    print(
        f"Frames    : {total_frames}"
    )

    # --------------------------------------------------------
    # Video writer
    # --------------------------------------------------------

    fourcc = cv2.VideoWriter_fourcc(
        *"mp4v"
    )

    writer = cv2.VideoWriter(
        str(OUTPUT_VIDEO),
        fourcc,
        fps,
        (width, height)
    )

    if not writer.isOpened():
        print(
            "ERROR: Could not create output video."
        )
        cap.release()
        return

    # --------------------------------------------------------
    # CSV
    # --------------------------------------------------------

    csv_file = open(
        OUTPUT_CSV,
        "w",
        newline="",
        encoding="utf-8"
    )

    csv_writer = csv.writer(
        csv_file
    )

    csv_writer.writerow([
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
    ])

    # --------------------------------------------------------
    # Stats
    # --------------------------------------------------------

    frames_processed = 0

    frames_with_yolo = 0
    frames_with_verified = 0

    raw_yolo_candidates = 0
    verified_candidates = 0

    acquisition_candidates = 0

    best_score = 0.0
    best_yolo = 0.0

    # --------------------------------------------------------
    # Process
    # --------------------------------------------------------

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        frame_number = frames_processed

        time_sec = (
            frame_number
            /
            fps
        )

        # ----------------------------------------------------
        # YOLO
        # ----------------------------------------------------

        try:
            yolo_candidates, people = run_yolo(
                model,
                frame
            )
        except Exception as e:

            print(
                f"WARNING frame {frame_number}:",
                e
            )

            yolo_candidates = []
            people = []

        if yolo_candidates:
            frames_with_yolo += 1

        raw_yolo_candidates += len(
            yolo_candidates
        )

        # ----------------------------------------------------
        # VERIFY YOLO CANDIDATES
        # ----------------------------------------------------

        verified = []

        for candidate in yolo_candidates:

            confidence = safe_float(
                candidate.get(
                    "yolo",
                    0.0
                )
            )

            # ------------------------------------------------
            # FIRST ACQUISITION GATE
            #
            # This is intentionally stricter than the
            # raw YOLO confidence threshold.
            # ------------------------------------------------

            if confidence < YOLO_ACQUIRE_CONF:
                continue

            acquisition_candidates += 1

            candidate = score_candidate(
                frame,
                candidate,
                people
            )

            # ------------------------------------------------
            # Require some independent visual support.
            #
            # This mirrors the successful CourtVision
            # architecture: YOLO acquires, visual evidence
            # verifies.
            # ------------------------------------------------

            independent = max(
                candidate["orange"],
                candidate["shape"]
            )

            # Conservative verification gate.
            if independent < 0.05:
                continue

            # Candidate score gate.
            if candidate["score"] < 0.22:
                continue

            verified.append(
                candidate
            )

        # Highest-quality candidates first.
        verified.sort(
            key=lambda c: c["score"],
            reverse=True
        )

        verified = verified[
            :MAX_OUTPUT_CANDIDATES
        ]

        if verified:
            frames_with_verified += 1

        verified_candidates += len(
            verified
        )

        for c in verified:

            best_score = max(
                best_score,
                c["score"]
            )

            best_yolo = max(
                best_yolo,
                c["yolo"]
            )

            csv_writer.writerow([
                frame_number,
                f"{time_sec:.6f}",
                f"{c['x']:.3f}",
                f"{c['y']:.3f}",
                f"{c['r']:.3f}",
                f"{c['yolo']:.6f}",
                f"{c['score']:.6f}",
                f"{c['orange']:.6f}",
                f"{c['shape']:.6f}",
                f"{c['player_penalty']:.6f}",
                "YOLO"
            ])

        # ----------------------------------------------------
        # VISUALIZATION
        # ----------------------------------------------------

        display = frame.copy()

        # Draw ONLY verified YOLO candidates.
        for idx, c in enumerate(
            verified
        ):

            x = int(
                round(c["x"])
            )

            y = int(
                round(c["y"])
            )

            r = int(
                round(c["r"])
            )

            cv2.circle(
                display,
                (x, y),
                max(2, r),
                (0, 255, 0),
                2
            )

            cv2.circle(
                display,
                (x, y),
                2,
                (0, 255, 0),
                -1
            )

            label = (
                f"BALL "
                f"YOLO={c['yolo']:.3f} "
                f"S={c['score']:.3f}"
            )

            cv2.putText(
                display,
                label,
                (
                    max(5, x + 8),
                    max(20, y - 8)
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (0, 255, 0),
                1,
                cv2.LINE_AA
            )

        cv2.putText(
            display,
            "COURTVISION PART B - YOLO V2",
            (20, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
            cv2.LINE_AA
        )

        cv2.putText(
            display,
            (
                f"Frame {frame_number} | "
                f"YOLO {len(yolo_candidates)} | "
                f"Verified {len(verified)}"
            ),
            (20, 58),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (255, 255, 255),
            1,
            cv2.LINE_AA
        )

        writer.write(
            display
        )

        frames_processed += 1

        if frames_processed % 100 == 0:

            pct = (
                100.0
                *
                frames_processed
                /
                max(1, total_frames)
            )

            print(
                f"Processed "
                f"{frames_processed}/"
                f"{total_frames} "
                f"({pct:.1f}%)"
            )

    # --------------------------------------------------------
    # Cleanup
    # --------------------------------------------------------

    cap.release()
    writer.release()
    csv_file.close()

    # --------------------------------------------------------
    # Statistics
    # --------------------------------------------------------

    yolo_frame_rate = (
        frames_with_yolo
        /
        max(1, frames_processed)
    )

    verified_frame_rate = (
        frames_with_verified
        /
        max(1, frames_processed)
    )

    avg_yolo = (
        raw_yolo_candidates
        /
        max(1, frames_processed)
    )

    avg_verified = (
        verified_candidates
        /
        max(1, frames_processed)
    )

    # --------------------------------------------------------
    # REPORT
    # --------------------------------------------------------

    report = f"""
==========================================================================================
COURTVISION PART B — DETECTION V2
YOLO-FIRST BROADCAST BALL DETECTION
==========================================================================================

INPUT
------------------------------------------------------------------------------------------
Video                    : {VIDEO_PATH}
YOLO model               : {MODEL_PATH}
FPS                      : {fps:.3f}
Resolution               : {width} x {height}
Frames processed         : {frames_processed}

YOLO CONFIGURATION
------------------------------------------------------------------------------------------
Ball class               : {BALL_CLASS}
YOLO image size          : {YOLO_IMGSZ}
YOLO raw confidence      : {YOLO_CONF}
YOLO acquisition conf    : {YOLO_ACQUIRE_CONF}

RAW YOLO
------------------------------------------------------------------------------------------
Frames with YOLO balls   : {frames_with_yolo}
YOLO frame rate          : {yolo_frame_rate:.6f}
Raw YOLO candidates      : {raw_yolo_candidates}
Average YOLO/frame       : {avg_yolo:.6f}
Best YOLO confidence     : {best_yolo:.6f}

VERIFIED YOLO
------------------------------------------------------------------------------------------
Frames with verified     : {frames_with_verified}
Verified frame rate      : {verified_frame_rate:.6f}
Verified candidates      : {verified_candidates}
Average verified/frame   : {avg_verified:.6f}
Best verification score  : {best_score:.6f}

ACQUISITION
------------------------------------------------------------------------------------------
Candidates above 0.06    : {acquisition_candidates}

EVIDENCE CONTRACT
------------------------------------------------------------------------------------------
YOLO creates candidates  : TRUE
Orange creates ball      : FALSE
Motion creates ball      : FALSE
Interpolation            : FALSE
Prediction               : FALSE
Kalman                   : FALSE
Synthetic points         : FALSE
Trajectory created       : FALSE
Shot decision             : FALSE
Make/miss decision       : FALSE

INTERPRETATION
------------------------------------------------------------------------------------------
V2 uses YOLO as the ball-acquisition mechanism.

Orange and shape are supporting verification signals only.
They cannot create a candidate without YOLO.

This file contains RAW VERIFIED YOLO OBSERVATIONS ONLY.
It is NOT yet a trajectory.

NEXT STAGE
------------------------------------------------------------------------------------------
If detection quality is acceptable:
    detection_partB_v2.csv
                |
                v
        temporal ball identity
                |
                v
        authenticated track
                |
                v
            trajectory

OUTPUT FILES
------------------------------------------------------------------------------------------
CSV                      : {OUTPUT_CSV}
VIDEO                    : {OUTPUT_VIDEO}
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