# ============================================================
# COURTVISION V53
#
# V53 = V52 + HARD YOLO-ONLY TRACK POSITION
#
# CORE RULE:
#   YOLO is the ONLY source allowed to create/update the
#   visible ball position.
#
#   MOTION:
#       - NEVER creates the first track
#       - NEVER moves the tracked ball
#       - NEVER reacquires the ball
#       - NEVER appears as a trajectory measurement
#
#   If YOLO misses:
#       DETECTED -> PREDICTED -> SEARCHING
#
#   During an invisible gap:
#       - no green circle
#       - no trail
#       - no predicted circle
#       - no fake motion ball
#
#   When YOLO sees the ball again:
#       YOLO reacquires it.
#
# V53 keeps the V52 architecture:
#   YOLO        = detection / reacquisition
#   ORANGE      = visual verification
#   HOUGH       = geometric verification
#   KALMAN      = internal temporal tracking only
#   PLAYER      = held-ball context
#   SHOT STATE  = HELD -> RELEASE -> FLIGHT -> IMPACT
#
# ============================================================

import argparse
import csv
import math
from collections import deque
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

DEFAULT_VIDEO = BASE_DIR / "basketball.mp4"
DEFAULT_MODEL = BASE_DIR / "yolo11n.pt"

DEFAULT_OUTPUT = BASE_DIR / "courtvision_v53.mp4"
DEFAULT_CSV = BASE_DIR / "courtvision_v53.csv"


# ============================================================
# YOLO
# ============================================================

PERSON_CLASS = 0
BALL_CLASS = 32

YOLO_IMGSZ = 960

# Keep V52's low YOLO threshold so small balls are not missed.
YOLO_CONF = 0.005

# Minimum confidence for first acquisition.
YOLO_ACQUIRE_CONF = 0.06


# ============================================================
# BALL SIZE
# ============================================================

MIN_RADIUS = 5.0
MAX_RADIUS = 100.0

MAX_YOLO_RADIUS = 130.0


# ============================================================
# TRACKING
# ============================================================

MAX_MISSES = 18
MAX_PREDICT_FRAMES = 14

TRAIL_LENGTH = 120


# ============================================================
# REACQUISITION
# ============================================================
#
# IMPORTANT V53:
#
# Motion is NOT used for reacquisition.
#
# These gates are only for YOLO reacquisition.
#

NORMAL_GATE_MIN = 75.0
NORMAL_GATE_MAX = 220.0

REACQUIRE_GATE_MIN = 90.0
REACQUIRE_GATE_MAX = 210.0


# ============================================================
# SHOT STATE
# ============================================================

HELD_SPEED_MAX = 3.5

HELD_PLAYER_DISTANCE_FACTOR = 0.28
HELD_MAX_ABSOLUTE_DISTANCE = 95.0

RELEASE_SPEED_MIN = 7.0
FLIGHT_SPEED_MIN = 5.0

FREEFALL_MIN_DVY = -10.0
FREEFALL_MAX_DVY = 12.0

IMPACT_PREV_VY_MIN = 3.0
IMPACT_CURRENT_VY_MAX = -1.5
IMPACT_REVERSAL_MIN = 8.0

SHOT_HISTORY_LENGTH = 8


# ============================================================
# MOTION
#
# V53 still computes motion candidates for diagnostics,
# BUT THEY ARE NEVER ACCEPTED AS BALL TRACK DATA.
# ============================================================

MOTION_THRESHOLD = 18
MOTION_MIN_AREA = 20
MOTION_MAX_AREA = 20000


# ============================================================
# ORANGE
# ============================================================

ORANGE_LOW = np.array(
    [0, 40, 35],
    dtype=np.uint8
)

ORANGE_HIGH = np.array(
    [35, 255, 255],
    dtype=np.uint8
)


# ============================================================
# DISPLAY
# ============================================================

SHOW_CANDIDATES = False
SHOW_PERSON_BOXES = False
SHOW_MOTION = False


# ============================================================
# HELPERS
# ============================================================

def clamp(value, low, high):
    return max(low, min(high, value))


def distance(a, b):
    return math.hypot(
        float(a[0]) - float(b[0]),
        float(a[1]) - float(b[1])
    )


def safe_float(value, default=0.0):
    try:
        return float(value)
    except Exception:
        return default


def radius_size_score(radius):

    if radius < MIN_RADIUS or radius > MAX_RADIUS:
        return 0.0

    preferred = 12.0

    return clamp(
        1.0 -
        abs(
            math.log(
                max(radius, 1.0) / preferred
            )
        ) / 1.15,
        0.0,
        1.0
    )


def contour_shape_score(
    circularity,
    aspect,
    fill
):

    return clamp(
        0.45 * circularity
        +
        0.30 * aspect
        +
        0.25 * clamp(
            fill / 0.62,
            0,
            1
        ),
        0,
        1
    )


# ============================================================
# APPEARANCE
# ============================================================

def appearance_features(
    frame,
    x,
    y,
    radius
):

    h, w = frame.shape[:2]

    search = int(
        clamp(
            radius * 1.55,
            18,
            150
        )
    )

    x1 = max(0, int(x - search))
    y1 = max(0, int(y - search))
    x2 = min(w, int(x + search))
    y2 = min(h, int(y + search))

    if x2 <= x1 or y2 <= y1:
        return {
            "orange": 0.0,
            "contrast": 0.0,
            "saturation": 0.0,
            "shape": 0.0,
            "edge": 0.0
        }

    roi = frame[y1:y2, x1:x2]

    hsv = cv2.cvtColor(
        roi,
        cv2.COLOR_BGR2HSV
    )

    mask = cv2.inRange(
        hsv,
        ORANGE_LOW,
        ORANGE_HIGH
    )

    rh, rw = mask.shape

    cx = float(x - x1)
    cy = float(y - y1)

    yy, xx = np.ogrid[:rh, :rw]

    dist2 = (
        (xx - cx) ** 2
        +
        (yy - cy) ** 2
    )

    inner = dist2 <= radius ** 2

    ring = (
        dist2 <= (radius * 1.65) ** 2
    ) & (~inner)

    inner_total = max(
        1,
        int(np.count_nonzero(inner))
    )

    ring_total = max(
        1,
        int(np.count_nonzero(ring))
    )

    orange_ratio = (
        np.count_nonzero(mask[inner])
        /
        inner_total
    )

    ring_ratio = (
        np.count_nonzero(mask[ring])
        /
        ring_total
    )

    contrast = clamp(
        orange_ratio - ring_ratio,
        0,
        1
    )

    saturation_values = hsv[:, :, 1]

    if np.count_nonzero(inner) > 0:
        saturation = (
            float(
                np.mean(
                    saturation_values[inner]
                )
            ) / 255.0
        )
    else:
        saturation = 0.0

    # --------------------------------------------------------
    # Orange contour shape
    # --------------------------------------------------------

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    best_shape = 0.0

    for contour in contours:

        area = cv2.contourArea(contour)

        perimeter = cv2.arcLength(
            contour,
            True
        )

        if area < 3 or perimeter <= 0:
            continue

        circularity = (
            4.0 * math.pi * area
            /
            (perimeter * perimeter)
        )

        bx, by, bw, bh = cv2.boundingRect(
            contour
        )

        if bw <= 0 or bh <= 0:
            continue

        aspect = (
            min(bw, bh)
            /
            max(bw, bh)
        )

        fill = (
            area
            /
            max(1, bw * bh)
        )

        shape = contour_shape_score(
            clamp(circularity, 0, 1),
            clamp(aspect, 0, 1),
            fill
        )

        best_shape = max(
            best_shape,
            shape
        )

    # --------------------------------------------------------
    # Edge
    # --------------------------------------------------------

    gray = cv2.cvtColor(
        roi,
        cv2.COLOR_BGR2GRAY
    )

    edges = cv2.Canny(
        gray,
        60,
        140
    )

    if np.count_nonzero(inner) > 0:
        edge_ratio = (
            np.count_nonzero(edges[inner])
            /
            inner_total
        )
    else:
        edge_ratio = 0.0

    edge_score = clamp(
        edge_ratio * 2.0,
        0,
        1
    )

    return {
        "orange": clamp(
            orange_ratio * 1.8,
            0,
            1
        ),
        "contrast": contrast,
        "saturation": clamp(
            saturation,
            0,
            1
        ),
        "shape": best_shape,
        "edge": edge_score
    }


# ============================================================
# KALMAN
# ============================================================

class BallKalman:

    def __init__(self):

        self.kf = cv2.KalmanFilter(
            4,
            2
        )

        self.kf.transitionMatrix = np.array(
            [
                [1, 0, 1, 0],
                [0, 1, 0, 1],
                [0, 0, 1, 0],
                [0, 0, 0, 1]
            ],
            dtype=np.float32
        )

        self.kf.measurementMatrix = np.array(
            [
                [1, 0, 0, 0],
                [0, 1, 0, 0]
            ],
            dtype=np.float32
        )

        self.kf.processNoiseCov = (
            np.eye(
                4,
                dtype=np.float32
            ) * 0.08
        )

        self.kf.measurementNoiseCov = (
            np.eye(
                2,
                dtype=np.float32
            ) * 0.15
        )

        self.kf.errorCovPost = (
            np.eye(
                4,
                dtype=np.float32
            )
        )

        self.initialized = False


    def reset(self, x, y):

        x = float(
            np.asarray(x).reshape(-1)[0]
        )

        y = float(
            np.asarray(y).reshape(-1)[0]
        )

        self.kf.statePost = np.array(
            [
                [x],
                [y],
                [0.0],
                [0.0]
            ],
            dtype=np.float32
        )

        self.kf.errorCovPost = (
            np.eye(
                4,
                dtype=np.float32
            )
        )

        self.initialized = True


    def predict(self):

        if not self.initialized:
            return None

        state = self.kf.predict()

        state = np.asarray(
            state,
            dtype=np.float32
        ).reshape(-1)

        if state.size < 4:
            return None

        return (
            float(state[0]),
            float(state[1])
        )


    def correct(self, x, y=None):

        if y is None:

            arr = np.asarray(
                x,
                dtype=np.float32
            ).reshape(-1)

            if arr.size < 2:
                raise ValueError(
                    "correct() requires x and y"
                )

            x = arr[0]
            y = arr[1]

        x = float(
            np.asarray(x).reshape(-1)[0]
        )

        y = float(
            np.asarray(y).reshape(-1)[0]
        )

        if not self.initialized:

            self.reset(x, y)

            return x, y

        measurement = np.array(
            [
                [x],
                [y]
            ],
            dtype=np.float32
        )

        state = self.kf.correct(
            measurement
        )

        state = np.asarray(
            state,
            dtype=np.float32
        ).reshape(-1)

        if state.size < 2:
            return x, y

        return (
            float(state[0]),
            float(state[1])
        )


    def velocity(self):

        if not self.initialized:
            return 0.0, 0.0

        state = np.asarray(
            self.kf.statePost,
            dtype=np.float32
        ).reshape(-1)

        if state.size < 4:
            return 0.0, 0.0

        return (
            float(state[2]),
            float(state[3])
        )


# ============================================================
# TRACKER
# ============================================================

class BallTracker:

    def __init__(self):

        self.kalman = BallKalman()

        self.position = None
        self.radius = None

        self.misses = 0

        self.trail = deque(
            maxlen=TRAIL_LENGTH
        )

        self.last_score = 0.0
        self.last_source = "NONE"

        # Visibility state
        self.last_state = "SEARCHING"

        # Physical shot state
        self.shot_state = "UNCERTAIN"
        self.previous_shot_state = "UNCERTAIN"

        self.has_confirmed_ball = False

        self.vx_history = deque(
            maxlen=SHOT_HISTORY_LENGTH
        )

        self.vy_history = deque(
            maxlen=SHOT_HISTORY_LENGTH
        )

        self.speed_history = deque(
            maxlen=SHOT_HISTORY_LENGTH
        )

        self.release_frame = None
        self.impact_frame = None

        self.last_player_distance = None
        self.last_near_player = False


    def speed(self):

        vx, vy = self.kalman.velocity()

        return math.hypot(
            vx,
            vy
        )


    def gate(self):

        if self.position is None:
            return 240.0

        speed = self.speed()

        # ----------------------------------------------------
        # V53:
        #
        # After a YOLO miss, only YOLO can reacquire.
        # Keep the gate bounded.
        # ----------------------------------------------------

        if self.misses > 0:

            return clamp(
                REACQUIRE_GATE_MIN
                +
                speed * 1.0,
                REACQUIRE_GATE_MIN,
                REACQUIRE_GATE_MAX
            )

        return clamp(
            NORMAL_GATE_MIN
            +
            speed * 1.7,
            NORMAL_GATE_MIN,
            NORMAL_GATE_MAX
        )


    def predict(self):

        if not self.kalman.initialized:
            return None

        return self.kalman.predict()


    def _nearest_player_distance(
        self,
        x,
        y,
        people
    ):

        best = float("inf")

        for person in people or []:

            confidence = safe_float(
                person.get(
                    "confidence",
                    0.0
                )
            )

            if confidence < 0.15:
                continue

            x1 = safe_float(
                person.get("x1", 0)
            )

            y1 = safe_float(
                person.get("y1", 0)
            )

            x2 = safe_float(
                person.get("x2", 0)
            )

            y2 = safe_float(
                person.get("y2", 0)
            )

            dx = max(
                x1 - x,
                0.0,
                x - x2
            )

            dy = max(
                y1 - y,
                0.0,
                y - y2
            )

            best = min(
                best,
                math.hypot(dx, dy)
            )

        return best


    def _is_near_player(
        self,
        x,
        y,
        radius,
        people
    ):

        best_distance = (
            self._nearest_player_distance(
                x,
                y,
                people
            )
        )

        self.last_player_distance = (
            None
            if math.isinf(best_distance)
            else best_distance
        )

        if math.isinf(best_distance):
            return False

        for person in people or []:

            confidence = safe_float(
                person.get(
                    "confidence",
                    0.0
                )
            )

            if confidence < 0.15:
                continue

            x1 = safe_float(
                person.get("x1", 0)
            )

            y1 = safe_float(
                person.get("y1", 0)
            )

            x2 = safe_float(
                person.get("x2", 0)
            )

            y2 = safe_float(
                person.get("y2", 0)
            )

            pw = max(
                1.0,
                x2 - x1
            )

            ph = max(
                1.0,
                y2 - y1
            )

            local_threshold = min(
                HELD_MAX_ABSOLUTE_DISTANCE,
                max(
                    radius * 2.5,
                    ph * HELD_PLAYER_DISTANCE_FACTOR,
                    pw * 0.10
                )
            )

            if best_distance <= local_threshold:
                return True

        return False


    def _freefall_consistent(self):

        if len(self.vy_history) < 2:
            return True

        previous = self.vy_history[-2]
        current = self.vy_history[-1]

        dvy = current - previous

        return (
            FREEFALL_MIN_DVY
            <=
            dvy
            <=
            FREEFALL_MAX_DVY
        )


    def _reversal_detected(self):

        if len(self.vy_history) < 2:
            return False

        previous = self.vy_history[-2]
        current = self.vy_history[-1]

        if not (
            previous >= IMPACT_PREV_VY_MIN
            and
            current <= IMPACT_CURRENT_VY_MAX
        ):
            return False

        return (
            previous - current
            >= IMPACT_REVERSAL_MIN
        )


    def classify_shot_state(
        self,
        people,
        frame_number
    ):

        vx, vy = self.kalman.velocity()

        speed = math.hypot(
            vx,
            vy
        )

        self.vx_history.append(vx)
        self.vy_history.append(vy)
        self.speed_history.append(speed)

        near_player = (
            self._is_near_player(
                self.position[0],
                self.position[1],
                self.radius or 10.0,
                people
            )
        )

        self.last_near_player = near_player

        previous = self.shot_state

        new_state = "UNCERTAIN"

        if previous == "IMPACT":

            new_state = "UNCERTAIN"

        elif (
            previous in (
                "HELD",
                "UNCERTAIN"
            )
            and
            speed <= HELD_SPEED_MAX
            and
            near_player
        ):

            new_state = "HELD"

        elif (
            previous == "HELD"
            and
            speed >= RELEASE_SPEED_MIN
        ):

            new_state = "RELEASE"

            if self.release_frame is None:
                self.release_frame = frame_number

        elif previous in (
            "RELEASE",
            "FLIGHT"
        ):

            if self._reversal_detected():

                new_state = "IMPACT"

                if self.impact_frame is None:
                    self.impact_frame = frame_number

            elif (
                speed >= FLIGHT_SPEED_MIN
                and
                not near_player
                and
                self._freefall_consistent()
            ):

                new_state = "FLIGHT"

            elif (
                speed >= FLIGHT_SPEED_MIN
                and
                not near_player
            ):

                new_state = "UNCERTAIN"

        elif (
            speed >= FLIGHT_SPEED_MIN
            and
            not near_player
            and
            self._freefall_consistent()
        ):

            new_state = "FLIGHT"

        self.previous_shot_state = previous
        self.shot_state = new_state

        return new_state


    def accept(
        self,
        candidate,
        people,
        frame_number
    ):

        # ====================================================
        # V53 HARD RULE
        #
        # Only YOLO candidates can ever reach this function.
        # ====================================================

        if candidate.get(
            "source"
        ) != "YOLO":

            return False

        x = safe_float(
            candidate.get("x", 0)
        )

        y = safe_float(
            candidate.get("y", 0)
        )

        radius = safe_float(
            candidate.get("r", 0)
        )

        if (
            radius < MIN_RADIUS
            or
            radius > MAX_RADIUS
        ):

            return False

        # ----------------------------------------------------
        # Position gate
        # ----------------------------------------------------

        if self.position is not None:

            d = distance(
                self.position,
                (x, y)
            )

            if d > self.gate():

                return False

        # ----------------------------------------------------
        # Kalman correction
        # ----------------------------------------------------

        if not self.kalman.initialized:

            self.kalman.reset(
                x,
                y
            )

            filtered = (
                x,
                y
            )

        else:

            filtered = (
                self.kalman.correct(
                    x,
                    y
                )
            )

        self.position = filtered

        # ----------------------------------------------------
        # Radius smoothing
        # ----------------------------------------------------

        if self.radius is None:

            self.radius = radius

        else:

            # Do not allow a single giant YOLO box to instantly
            # inflate the displayed ball.
            radius_ratio = (
                max(radius, 1.0)
                /
                max(self.radius, 1.0)
            )

            inverse_ratio = (
                max(self.radius, 1.0)
                /
                max(radius, 1.0)
            )

            if (
                radius_ratio > 2.2
                or
                inverse_ratio > 2.2
            ):

                # Confidence penalty:
                # keep the old physical scale instead of allowing
                # contamination to explode the radius.
                self.radius = (
                    0.90 * self.radius
                    +
                    0.10 * radius
                )

            else:

                self.radius = (
                    0.75 * self.radius
                    +
                    0.25 * radius
                )

        # ----------------------------------------------------
        # REAL DETECTION TRAIL
        # ----------------------------------------------------

        point = (
            int(round(filtered[0])),
            int(round(filtered[1]))
        )

        # If there was an invisible gap, start a new trail.
        if self.misses > 0:
            self.trail.clear()

        self.trail.append(point)

        self.misses = 0

        self.last_score = safe_float(
            candidate.get(
                "score",
                0.0
            )
        )

        self.last_source = "YOLO"

        self.last_state = "DETECTED"

        self.has_confirmed_ball = True

        self.classify_shot_state(
            people,
            frame_number
        )

        return True


    def miss(self):

        self.misses += 1

        # ====================================================
        # V53:
        #
        # The internal Kalman prediction may exist,
        # BUT it is NEVER exposed as the ball position.
        # ====================================================

        if (
            self.position is not None
            and
            self.misses <= MAX_PREDICT_FRAMES
        ):

            self.last_state = "PREDICTED"

        else:

            self.last_state = "SEARCHING"

        # Absolutely no visible trail across a gap.
        self.trail.clear()

        if self.misses > MAX_MISSES:

            self.position = None
            self.radius = None

            self.kalman = BallKalman()

            self.trail.clear()

            self.shot_state = "UNCERTAIN"
            self.previous_shot_state = "UNCERTAIN"

            self.vx_history.clear()
            self.vy_history.clear()
            self.speed_history.clear()

            self.release_frame = None
            self.impact_frame = None


# ============================================================
# YOLO DETECTOR
# ============================================================

class YOLODetector:

    def __init__(
        self,
        model_path
    ):

        self.model = None
        self.available = False

        if YOLO is None:

            print(
                "ERROR: ultralytics is not installed."
            )

            return

        if not model_path.exists():

            print(
                f"ERROR: model not found: {model_path}"
            )

            return

        try:

            print(
                "Loading YOLO..."
            )

            self.model = YOLO(
                str(model_path)
            )

            self.available = True

            print(
                "YOLO loaded."
            )

        except Exception as e:

            print(
                "ERROR loading YOLO:",
                e
            )


    def detect(self, frame):

        balls = []
        people = []

        if not self.available:
            return balls, people

        try:

            results = self.model.predict(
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

                    xyxy = (
                        box.xyxy[0]
                        .detach()
                        .cpu()
                        .numpy()
                    )

                    if len(xyxy) != 4:
                        continue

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

                    x1, y1, x2, y2 = map(
                        float,
                        xyxy
                    )

                    # ------------------------------------------------
                    # PERSON
                    # ------------------------------------------------

                    if cls == PERSON_CLASS:

                        people.append(
                            {
                                "x1": x1,
                                "y1": y1,
                                "x2": x2,
                                "y2": y2,
                                "confidence": confidence
                            }
                        )

                        continue

                    # ------------------------------------------------
                    # BALL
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
                        max(
                            width,
                            height
                        )
                        /
                        2.0
                    )

                    if radius < MIN_RADIUS:
                        continue

                    if radius > MAX_YOLO_RADIUS:
                        continue

                    aspect = (
                        min(width, height)
                        /
                        max(width, height)
                    )

                    if aspect < 0.20:
                        continue

                    balls.append(
                        {
                            "x": (x1 + x2) / 2.0,
                            "y": (y1 + y2) / 2.0,
                            "r": radius,
                            "yolo": confidence,
                            "x1": x1,
                            "y1": y1,
                            "x2": x2,
                            "y2": y2,
                            "source": "YOLO"
                        }
                    )

        except Exception as e:

            print(
                "\nYOLO frame error:",
                e
            )

        return balls, people


# ============================================================
# PLAYER PENALTY
# ============================================================

def player_penalty(
    x,
    y,
    people
):

    best = 0.0

    for person in people:

        confidence = safe_float(
            person.get(
                "confidence",
                0.0
            )
        )

        if confidence < 0.15:
            continue

        x1 = person["x1"]
        y1 = person["y1"]
        x2 = person["x2"]
        y2 = person["y2"]

        if not (
            x1 <= x <= x2
            and
            y1 <= y <= y2
        ):
            continue

        pw = x2 - x1
        ph = y2 - y1

        if pw <= 0 or ph <= 0:
            continue

        rx = (x - x1) / pw
        ry = (y - y1) / ph

        if ry < 0.18:
            penalty = 0.30
        elif ry < 0.45:
            penalty = 0.45
        elif ry < 0.80:
            penalty = 0.35
        else:
            penalty = 0.15

        if (
            ry < 0.20
            and
            0.10 < rx < 0.90
        ):
            penalty *= 0.60

        best = max(
            best,
            penalty * clamp(
                confidence,
                0,
                1
            )
        )

    return clamp(
        best,
        0,
        0.60
    )


# ============================================================
# HOUGH
# ============================================================

def hough_score(
    frame,
    x,
    y,
    radius
):

    h, w = frame.shape[:2]

    search = int(
        clamp(
            radius * 2.8,
            30,
            120
        )
    )

    x1 = max(
        0,
        int(x - search)
    )

    y1 = max(
        0,
        int(y - search)
    )

    x2 = min(
        w,
        int(x + search)
    )

    y2 = min(
        h,
        int(y + search)
    )

    if x2 <= x1 or y2 <= y1:
        return 0.0

    gray = cv2.cvtColor(
        frame[y1:y2, x1:x2],
        cv2.COLOR_BGR2GRAY
    )

    gray = cv2.GaussianBlur(
        gray,
        (5, 5),
        1.3
    )

    min_radius = max(
        4,
        int(radius * 0.55)
    )

    max_radius = min(
        int(MAX_RADIUS),
        max(
            min_radius + 3,
            int(radius * 1.7)
        )
    )

    try:

        circles = cv2.HoughCircles(
            gray,
            cv2.HOUGH_GRADIENT,
            dp=1.2,
            minDist=10,
            param1=90,
            param2=18,
            minRadius=min_radius,
            maxRadius=max_radius
        )

    except cv2.error:

        return 0.0

    if circles is None:
        return 0.0

    best = 0.0

    for circle in np.asarray(
        circles[0]
    ):

        cx = (
            x1
            +
            float(circle[0])
        )

        cy = (
            y1
            +
            float(circle[1])
        )

        cr = float(
            circle[2]
        )

        d = distance(
            (cx, cy),
            (x, y)
        )

        if d > radius * 1.5:
            continue

        position_score = clamp(
            1.0
            -
            d /
            max(radius * 1.5, 1),
            0,
            1
        )

        radius_score = clamp(
            1.0
            -
            abs(cr - radius)
            /
            max(radius, 1),
            0,
            1
        )

        best = max(
            best,
            0.70 * position_score
            +
            0.30 * radius_score
        )

    return clamp(
        best,
        0,
        1
    )


# ============================================================
# REFINE YOLO
# ============================================================

def refine_yolo_candidate(
    frame,
    candidate
):

    x1 = int(candidate["x1"])
    y1 = int(candidate["y1"])
    x2 = int(candidate["x2"])
    y2 = int(candidate["y2"])

    h, w = frame.shape[:2]

    x1 = int(
        clamp(
            x1,
            0,
            w - 1
        )
    )

    y1 = int(
        clamp(
            y1,
            0,
            h - 1
        )
    )

    x2 = int(
        clamp(
            x2,
            1,
            w
        )
    )

    y2 = int(
        clamp(
            y2,
            1,
            h
        )
    )

    if x2 <= x1 or y2 <= y1:
        return candidate

    roi = frame[
        y1:y2,
        x1:x2
    ]

    hsv = cv2.cvtColor(
        roi,
        cv2.COLOR_BGR2HSV
    )

    mask = cv2.inRange(
        hsv,
        ORANGE_LOW,
        ORANGE_HIGH
    )

    kernel = np.ones(
        (3, 3),
        np.uint8
    )

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        kernel
    )

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        kernel
    )

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if not contours:
        return candidate

    original_x = candidate["x"]
    original_y = candidate["y"]

    best = None
    best_score = -1.0

    for contour in contours:

        area = cv2.contourArea(
            contour
        )

        if area < 8:
            continue

        bx, by, bw, bh = cv2.boundingRect(
            contour
        )

        if bw < 3 or bh < 3:
            continue

        aspect = (
            min(bw, bh)
            /
            max(bw, bh)
        )

        if aspect < 0.25:
            continue

        perimeter = cv2.arcLength(
            contour,
            True
        )

        if perimeter <= 0:
            continue

        circularity = (
            4 *
            math.pi *
            area
            /
            (
                perimeter
                *
                perimeter
            )
        )

        fill = (
            area
            /
            max(
                1,
                bw * bh
            )
        )

        shape = contour_shape_score(
            clamp(circularity, 0, 1),
            clamp(aspect, 0, 1),
            fill
        )

        cx = (
            bx
            +
            bw / 2.0
        )

        cy = (
            by
            +
            bh / 2.0
        )

        full_x = x1 + cx
        full_y = y1 + cy

        contour_radius = (
            max(bw, bh)
            /
            2.0
        )

        proximity = clamp(
            1.0
            -
            distance(
                (full_x, full_y),
                (original_x, original_y)
            )
            /
            max(
                candidate["r"] * 1.5,
                1
            ),
            0,
            1
        )

        score = (
            0.50 * shape
            +
            0.30 * proximity
            +
            0.20 *
            radius_size_score(
                contour_radius
            )
        )

        if score > best_score:

            best_score = score

            best = (
                full_x,
                full_y,
                contour_radius
            )

    if best is None:
        return candidate

    if best_score < 0.22:
        return candidate

    refined = dict(candidate)

    refined["x"] = best[0]
    refined["y"] = best[1]

    refined["r"] = clamp(
        best[2],
        MIN_RADIUS,
        MAX_RADIUS
    )

    refined["refined"] = True
    refined["refine_score"] = best_score

    return refined


# ============================================================
# MOTION DETECTOR
#
# V53:
#
# This remains ONLY for diagnostics.
# It is NEVER allowed to update BallTracker.
# ============================================================

class MotionDetector:

    def __init__(self):
        self.previous = None


    def detect(self, frame):

        gray = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )

        gray = cv2.GaussianBlur(
            gray,
            (5, 5),
            0
        )

        if self.previous is None:

            self.previous = gray

            return []

        difference = cv2.absdiff(
            gray,
            self.previous
        )

        self.previous = gray

        _, threshold = cv2.threshold(
            difference,
            MOTION_THRESHOLD,
            255,
            cv2.THRESH_BINARY
        )

        kernel = np.ones(
            (3, 3),
            np.uint8
        )

        threshold = cv2.morphologyEx(
            threshold,
            cv2.MORPH_OPEN,
            kernel
        )

        threshold = cv2.dilate(
            threshold,
            kernel,
            iterations=1
        )

        contours, _ = cv2.findContours(
            threshold,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        candidates = []

        for contour in contours:

            area = cv2.contourArea(
                contour
            )

            if (
                area < MOTION_MIN_AREA
                or
                area > MOTION_MAX_AREA
            ):
                continue

            x, y, w, h = cv2.boundingRect(
                contour
            )

            if w < 3 or h < 3:
                continue

            aspect = (
                min(w, h)
                /
                max(w, h)
            )

            if aspect < 0.18:
                continue

            moments = cv2.moments(
                contour
            )

            if moments["m00"] == 0:
                continue

            cx = (
                moments["m10"]
                /
                moments["m00"]
            )

            cy = (
                moments["m01"]
                /
                moments["m00"]
            )

            radius = (
                max(w, h)
                /
                2.0
            )

            if (
                radius < MIN_RADIUS
                or
                radius > MAX_RADIUS
            ):
                continue

            perimeter = cv2.arcLength(
                contour,
                True
            )

            if perimeter <= 0:
                continue

            circularity = (
                4 *
                math.pi *
                area
                /
                (
                    perimeter
                    *
                    perimeter
                )
            )

            candidates.append(
                {
                    "x": cx,
                    "y": cy,
                    "r": radius,
                    "area": area,
                    "aspect": aspect,
                    "circularity": clamp(
                        circularity,
                        0,
                        1
                    ),
                    "source": "MOTION"
                }
            )

        return candidates


# ============================================================
# SCORE YOLO
# ============================================================

def score_yolo_candidate(
    frame,
    candidate,
    tracker,
    people
):

    x = candidate["x"]
    y = candidate["y"]
    radius = candidate["r"]

    yolo_conf = safe_float(
        candidate.get(
            "yolo",
            0
        )
    )

    appearance = appearance_features(
        frame,
        x,
        y,
        min(radius, MAX_RADIUS)
    )

    orange = appearance["orange"]
    shape = appearance["shape"]
    contrast = appearance["contrast"]

    hough = hough_score(
        frame,
        x,
        y,
        min(radius, MAX_RADIUS)
    )

    player = player_penalty(
        x,
        y,
        people
    )

    size = radius_size_score(
        min(radius, MAX_RADIUS)
    )

    # --------------------------------------------------------
    # Position
    # --------------------------------------------------------

    if tracker.position is None:

        position = 0.35

    else:

        d = distance(
            tracker.position,
            (x, y)
        )

        gate = tracker.gate()

        if d > gate:
            return None

        position = clamp(
            1.0
            -
            d / max(gate, 1),
            0,
            1
        )

    yolo_score = clamp(
        yolo_conf / 0.20,
        0,
        1
    )

    score = (
        0.34 * yolo_score
        +
        0.20 * orange
        +
        0.11 * shape
        +
        0.10 * hough
        +
        0.10 * position
        +
        0.08 * contrast
        +
        0.07 * size
    )

    score *= (
        1.0
        -
        0.55 * player
    )

    candidate["score"] = score
    candidate["orange"] = orange
    candidate["shape"] = shape
    candidate["contrast"] = contrast
    candidate["hough"] = hough
    candidate["position"] = position
    candidate["size"] = size
    candidate["player_penalty"] = player

    return score


# ============================================================
# CHOOSE YOLO CANDIDATE
#
# V53:
#   ONLY YOLO candidates can be returned.
# ============================================================

def choose_candidate(
    frame,
    yolo_candidates,
    tracker,
    people
):

    scored = []

    # ========================================================
    # YOLO ONLY
    # ========================================================

    for candidate in yolo_candidates:

        confidence = safe_float(
            candidate.get(
                "yolo",
                0
            )
        )

        # ----------------------------------------------------
        # Initial acquisition
        # ----------------------------------------------------

        if (
            not tracker.has_confirmed_ball
            and
            confidence < YOLO_ACQUIRE_CONF
        ):
            continue

        # ----------------------------------------------------
        # Refine oversized YOLO box
        # ----------------------------------------------------

        refined = refine_yolo_candidate(
            frame,
            candidate
        )

        score = score_yolo_candidate(
            frame,
            refined,
            tracker,
            people
        )

        if score is None:
            continue

        scored.append(
            refined
        )

    # ========================================================
    # NO YOLO
    # ========================================================

    if not scored:
        return None

    scored.sort(
        key=lambda item:
            item.get(
                "score",
                0.0
            ),
        reverse=True
    )

    best = scored[0]

    # ========================================================
    # INITIAL ACQUISITION
    # ========================================================

    if not tracker.has_confirmed_ball:

        confidence = safe_float(
            best.get(
                "yolo",
                0
            )
        )

        if confidence < YOLO_ACQUIRE_CONF:
            return None

        independent = max(
            best.get("orange", 0),
            best.get("shape", 0),
            best.get("hough", 0)
        )

        if independent < 0.10:
            return None

        if best.get(
            "score",
            0
        ) < 0.24:

            return None

        if (
            best.get(
                "player_penalty",
                0
            ) > 0.45
            and
            best.get(
                "orange",
                0
            ) < 0.22
        ):

            return None

        return best

    # ========================================================
    # EXISTING TRACK / YOLO REACQUISITION
    # ========================================================

    threshold = (
        0.18
        if tracker.misses > 0
        else 0.20
    )

    if best.get(
        "score",
        0
    ) < threshold:

        return None

    # --------------------------------------------------------
    # Player lock protection
    # --------------------------------------------------------

    if (
        best.get(
            "player_penalty",
            0
        ) > 0.50
        and
        best.get(
            "orange",
            0
        ) < 0.25
    ):

        return None

    # --------------------------------------------------------
    # During reacquisition, demand stronger evidence.
    #
    # This prevents a random YOLO object after a long gap
    # from immediately becoming the ball.
    # --------------------------------------------------------

    if tracker.misses > 0:

        visual_evidence = max(
            best.get("orange", 0),
            best.get("shape", 0),
            best.get("hough", 0)
        )

        if visual_evidence < 0.14:
            return None

        if best.get(
            "score",
            0
        ) < 0.22:

            return None

    return best


# ============================================================
# DRAW TRAIL
# ============================================================

def draw_trail(
    frame,
    trail
):

    points = list(trail)

    if len(points) < 2:
        return

    for i in range(
        1,
        len(points)
    ):

        p1 = points[i - 1]
        p2 = points[i]

        if distance(
            p1,
            p2
        ) > 250:

            continue

        alpha = (
            i
            /
            max(
                len(points),
                1
            )
        )

        thickness = int(
            clamp(
                1 + alpha * 3,
                1,
                4
            )
        )

        cv2.line(
            frame,
            p1,
            p2,
            (255, 220, 40),
            thickness,
            cv2.LINE_AA
        )


# ============================================================
# DRAW BALL
# ============================================================

def draw_ball(
    frame,
    tracker
):

    # ========================================================
    # V53 HARD RULE:
    #
    # Green circle ONLY when the current frame has an actual
    # YOLO detection accepted by the tracker.
    # ========================================================

    if tracker.last_state != "DETECTED":
        return

    if tracker.last_source != "YOLO":
        return

    if tracker.position is None:
        return

    x = int(
        round(
            tracker.position[0]
        )
    )

    y = int(
        round(
            tracker.position[1]
        )
    )

    radius = int(
        max(
            6,
            tracker.radius
            if tracker.radius is not None
            else 10
        )
    )

    cv2.circle(
        frame,
        (x, y),
        radius,
        (0, 255, 0),
        3,
        cv2.LINE_AA
    )

    cv2.circle(
        frame,
        (x, y),
        3,
        (0, 0, 255),
        -1,
        cv2.LINE_AA
    )


# ============================================================
# DRAW CANDIDATES
# ============================================================

def draw_candidates(
    frame,
    yolo_candidates,
    motion_candidates
):

    if not SHOW_CANDIDATES:
        return

    # --------------------------------------------------------
    # YOLO candidates = MAGENTA
    # --------------------------------------------------------

    for candidate in yolo_candidates:

        x = int(candidate["x"])
        y = int(candidate["y"])

        r = int(
            max(
                4,
                candidate["r"]
            )
        )

        cv2.circle(
            frame,
            (x, y),
            r,
            (255, 0, 255),
            1
        )

        cv2.putText(
            frame,
            (
                f'YOLO '
                f'{candidate.get("yolo", 0):.2f}'
            ),
            (x + r, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            (255, 0, 255),
            1,
            cv2.LINE_AA
        )

    # --------------------------------------------------------
    # Motion = ORANGE
    #
    # Diagnostic ONLY.
    # --------------------------------------------------------

    if SHOW_MOTION:

        for candidate in motion_candidates:

            x = int(candidate["x"])
            y = int(candidate["y"])

            r = int(
                max(
                    4,
                    candidate["r"]
                )
            )

            cv2.circle(
                frame,
                (x, y),
                r,
                (0, 165, 255),
                1
            )


# ============================================================
# DRAW PEOPLE
# ============================================================

def draw_people(
    frame,
    people
):

    if not SHOW_PERSON_BOXES:
        return

    for person in people:

        cv2.rectangle(
            frame,
            (
                int(person["x1"]),
                int(person["y1"])
            ),
            (
                int(person["x2"]),
                int(person["y2"])
            ),
            (255, 100, 0),
            1
        )


# ============================================================
# STATUS
# ============================================================

def draw_status(
    frame,
    tracker
):

    tracker_state = tracker.last_state
    shot_state = tracker.shot_state

    if tracker_state == "SEARCHING":

        color = (0, 165, 255)

        text = (
            "BALL SEARCHING | "
            "WAITING FOR YOLO"
        )

    elif tracker_state == "PREDICTED":

        color = (0, 255, 255)

        text = (
            f"BALL INVISIBLE | "
            f"gap={tracker.misses} | "
            f"NO MOTION TRACK"
        )

    else:

        color = (0, 255, 0)

        text = (
            f"BALL YOLO | "
            f"{tracker.last_score:.2f} | "
            f"SHOT={shot_state}"
        )

    cv2.rectangle(
        frame,
        (10, 10),
        (760, 90),
        (10, 10, 10),
        -1
    )

    cv2.putText(
        frame,
        "COURTVISION V53",
        (20, 37),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA
    )

    cv2.putText(
        frame,
        text,
        (20, 67),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.43,
        color,
        1,
        cv2.LINE_AA
    )


# ============================================================
# CSV
# ============================================================

def write_csv_row(
    writer,
    frame_number,
    time_seconds,
    tracker,
    candidate
):

    # --------------------------------------------------------
    # ONLY DETECTED YOLO rows have x/y/radius.
    # --------------------------------------------------------

    if (
        tracker.last_state == "DETECTED"
        and
        tracker.last_source == "YOLO"
        and
        tracker.position is not None
    ):

        x = f"{tracker.position[0]:.3f}"
        y = f"{tracker.position[1]:.3f}"

        radius = (
            f"{tracker.radius:.3f}"
            if tracker.radius is not None
            else ""
        )

    else:

        x = ""
        y = ""
        radius = ""

    # --------------------------------------------------------
    # Candidate metadata
    # --------------------------------------------------------

    if (
        candidate is None
        or
        tracker.last_state != "DETECTED"
        or
        tracker.last_source != "YOLO"
    ):

        source = ""
        score = ""
        yolo = ""
        orange = ""
        hough = ""

    else:

        source = "YOLO"

        score = (
            f'{candidate.get("score", 0):.5f}'
        )

        yolo = (
            f'{candidate.get("yolo", 0):.5f}'
        )

        orange = (
            f'{candidate.get("orange", 0):.5f}'
        )

        hough = (
            f'{candidate.get("hough", 0):.5f}'
        )

    vx, vy = tracker.kalman.velocity()

    speed = math.hypot(
        vx,
        vy
    )

    player_distance = (
        ""
        if tracker.last_player_distance is None
        else
        f"{tracker.last_player_distance:.3f}"
    )

    writer.writerow(
        [
            frame_number,
            f"{time_seconds:.4f}",

            tracker.last_state,

            tracker.shot_state,

            x,
            y,
            radius,

            source,

            score,
            yolo,
            orange,
            hough,

            (
                f"{vx:.4f}"
                if tracker.last_state == "DETECTED"
                else ""
            ),

            (
                f"{vy:.4f}"
                if tracker.last_state == "DETECTED"
                else ""
            ),

            (
                f"{speed:.4f}"
                if tracker.last_state == "DETECTED"
                else ""
            ),

            player_distance,

            int(
                tracker.last_near_player
            ),

            tracker.misses
        ]
    )


# ============================================================
# MAIN
# ============================================================

def main():

    global SHOW_CANDIDATES
    global SHOW_PERSON_BOXES
    global SHOW_MOTION

    parser = argparse.ArgumentParser(
        description="CourtVision V53"
    )

    parser.add_argument(
        "--video",
        default=str(
            DEFAULT_VIDEO
        )
    )

    parser.add_argument(
        "--model",
        default=str(
            DEFAULT_MODEL
        )
    )

    parser.add_argument(
        "--output",
        default=str(
            DEFAULT_OUTPUT
        )
    )

    parser.add_argument(
        "--csv",
        default=str(
            DEFAULT_CSV
        )
    )

    parser.add_argument(
        "--no-display",
        action="store_true"
    )

    parser.add_argument(
        "--debug",
        action="store_true"
    )

    args = parser.parse_args()

    if args.debug:

        SHOW_CANDIDATES = True
        SHOW_PERSON_BOXES = True
        SHOW_MOTION = True

    video_path = Path(
        args.video
    ).expanduser().resolve()

    model_path = Path(
        args.model
    ).expanduser().resolve()

    output_path = Path(
        args.output
    ).expanduser().resolve()

    csv_path = Path(
        args.csv
    ).expanduser().resolve()

    # ========================================================
    # HEADER
    # ========================================================

    print("=" * 75)

    print(
        "COURTVISION V53"
    )

    print("=" * 75)

    print(
        "V53 = V52 + HARD YOLO-ONLY TRACK POSITION"
    )

    print(
        "YOLO = INITIAL ACQUISITION + REACQUISITION"
    )

    print(
        "MOTION = DIAGNOSTIC ONLY"
    )

    print(
        "MOTION CAN NEVER MOVE THE BALL"
    )

    print(
        "ORANGE = VERIFICATION"
    )

    print(
        "HOUGH = VERIFICATION"
    )

    print(
        "KALMAN = INTERNAL ONLY"
    )

    print(
        "NO GREEN CIRCLE DURING INVISIBLE GAPS"
    )

    print(
        "NO TRAIL ACROSS INVISIBLE GAPS"
    )

    print("=" * 75)

    # ========================================================
    # VIDEO
    # ========================================================

    if not video_path.exists():

        print(
            f"ERROR: Video not found:\n"
            f"{video_path}"
        )

        return

    cap = cv2.VideoCapture(
        str(video_path)
    )

    if not cap.isOpened():

        print(
            "ERROR: Could not open video."
        )

        return

    fps = safe_float(
        cap.get(
            cv2.CAP_PROP_FPS
        ),
        25.0
    )

    if fps <= 0 or math.isnan(fps):
        fps = 25.0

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

    total = int(
        cap.get(
            cv2.CAP_PROP_FRAME_COUNT
        )
    )

    duration = (
        total / fps
        if fps > 0
        else 0
    )

    print(
        f"Video      : {video_path.name}"
    )

    print(
        f"Resolution : {width} x {height}"
    )

    print(
        f"FPS        : {fps:.3f}"
    )

    print(
        f"Frames     : {total}"
    )

    print(
        f"Duration   : {duration:.2f} seconds"
    )

    # ========================================================
    # YOLO
    # ========================================================

    detector = YOLODetector(
        model_path
    )

    if not detector.available:

        cap.release()

        return

    # ========================================================
    # MOTION
    #
    # Kept only so debug mode can show what motion sees.
    # It is NEVER fed into tracker.accept().
    # ========================================================

    motion_detector = MotionDetector()

    # ========================================================
    # OUTPUT
    # ========================================================

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    csv_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    fourcc = cv2.VideoWriter_fourcc(
        *"mp4v"
    )

    writer = cv2.VideoWriter(
        str(output_path),
        fourcc,
        fps,
        (width, height)
    )

    if not writer.isOpened():

        print(
            "ERROR: Could not create output."
        )

        cap.release()

        return

    # ========================================================
    # CSV
    # ========================================================

    csv_file = open(
        csv_path,
        "w",
        newline="",
        encoding="utf-8"
    )

    csv_writer = csv.writer(
        csv_file
    )

    csv_writer.writerow(
        [
            "frame",
            "time_seconds",
            "state",
            "shot_state",
            "x",
            "y",
            "radius",
            "source",
            "score",
            "yolo_conf",
            "orange",
            "hough",
            "vx",
            "vy",
            "speed",
            "player_distance",
            "near_player",
            "misses"
        ]
    )

    # ========================================================
    # TRACKER
    # ========================================================

    tracker = BallTracker()

    # ========================================================
    # COUNTERS
    # ========================================================

    frame_number = 0

    detected_frames = 0
    predicted_frames = 0
    searching_frames = 0

    yolo_accepts = 0

    # THIS SHOULD BE ZERO IN V53.
    motion_accepts = 0

    motion_candidates_seen = 0

    held_frames = 0
    release_frames = 0
    flight_frames = 0
    impact_frames = 0
    uncertain_frames = 0

    first_acquisition_frame = None

    # ========================================================
    # PROCESS
    # ========================================================

    while True:

        ok, frame = cap.read()

        if not ok:
            break

        frame_number += 1

        time_seconds = (
            frame_number - 1
        ) / fps

        # ----------------------------------------------------
        # INTERNAL KALMAN PREDICTION
        #
        # NEVER drawn.
        # ----------------------------------------------------

        tracker.predict()

        # ----------------------------------------------------
        # YOLO
        # ----------------------------------------------------

        yolo_candidates, people = (
            detector.detect(
                frame
            )
        )

        # ----------------------------------------------------
        # MOTION
        #
        # Diagnostic only.
        # ----------------------------------------------------

        motion_candidates = (
            motion_detector.detect(
                frame
            )
        )

        motion_candidates_seen += len(
            motion_candidates
        )

        # ----------------------------------------------------
        # CHOOSE
        #
        # V53 ONLY passes YOLO candidates.
        # ----------------------------------------------------

        chosen = choose_candidate(
            frame,
            yolo_candidates,
            tracker,
            people
        )

        # ----------------------------------------------------
        # ACCEPT
        # ----------------------------------------------------

        accepted = False

        if chosen is not None:

            previous_confirmed = (
                tracker.has_confirmed_ball
            )

            accepted = tracker.accept(
                chosen,
                people,
                frame_number
            )

            if accepted:

                yolo_accepts += 1

                if not previous_confirmed:

                    first_acquisition_frame = (
                        frame_number
                    )

        # ----------------------------------------------------
        # MISS
        # ----------------------------------------------------

        if not accepted:

            tracker.miss()

        # ----------------------------------------------------
        # COUNTERS
        # ----------------------------------------------------

        if tracker.last_state == "DETECTED":

            detected_frames += 1

        elif tracker.last_state == "PREDICTED":

            predicted_frames += 1

        else:

            searching_frames += 1

        # ----------------------------------------------------
        # SHOT COUNTERS
        # ----------------------------------------------------

        if tracker.last_state == "DETECTED":

            if tracker.shot_state == "HELD":

                held_frames += 1

            elif tracker.shot_state == "RELEASE":

                release_frames += 1

            elif tracker.shot_state == "FLIGHT":

                flight_frames += 1

            elif tracker.shot_state == "IMPACT":

                impact_frames += 1

            else:

                uncertain_frames += 1

        # ----------------------------------------------------
        # DRAW PEOPLE
        # ----------------------------------------------------

        draw_people(
            frame,
            people
        )

        # ----------------------------------------------------
        # DRAW CANDIDATES
        #
        # Motion circles only appear in --debug.
        # They are NOT the tracked ball.
        # ----------------------------------------------------

        draw_candidates(
            frame,
            yolo_candidates,
            motion_candidates
        )

        # ----------------------------------------------------
        # TRAIL
        #
        # Empty during invisible gaps.
        # ----------------------------------------------------

        draw_trail(
            frame,
            tracker.trail
        )

        # ----------------------------------------------------
        # GREEN BALL
        #
        # YOLO DETECTION ONLY.
        # ----------------------------------------------------

        draw_ball(
            frame,
            tracker
        )

        # ----------------------------------------------------
        # STATUS
        # ----------------------------------------------------

        draw_status(
            frame,
            tracker
        )

        # ----------------------------------------------------
        # WRITE VIDEO
        # ----------------------------------------------------

        writer.write(
            frame
        )

        # ----------------------------------------------------
        # WRITE CSV
        # ----------------------------------------------------

        write_csv_row(
            csv_writer,
            frame_number,
            time_seconds,
            tracker,
            chosen
        )

        # ----------------------------------------------------
        # DISPLAY
        # ----------------------------------------------------

        if not args.no_display:

            cv2.imshow(
                "CourtVision V53",
                frame
            )

            key = (
                cv2.waitKey(1)
                &
                0xFF
            )

            if key == ord("q") or key == 27:

                break

            elif key == ord("d"):

                SHOW_CANDIDATES = (
                    not SHOW_CANDIDATES
                )

            elif key == ord("p"):

                SHOW_PERSON_BOXES = (
                    not SHOW_PERSON_BOXES
                )

            elif key == ord("m"):

                SHOW_MOTION = (
                    not SHOW_MOTION
                )

        # ----------------------------------------------------
        # PROGRESS
        # ----------------------------------------------------

        if frame_number % 10 == 0:

            percent = (
                100.0
                *
                frame_number
                /
                max(total, 1)
            )

            print(
                f"\r"
                f"{percent:6.2f}% | "
                f"{frame_number}/{total} | "
                f"det={detected_frames} | "
                f"pred={predicted_frames} | "
                f"search={searching_frames}",
                end="",
                flush=True
            )

    print()

    # ========================================================
    # CLEANUP
    # ========================================================

    cap.release()

    writer.release()

    csv_file.close()

    cv2.destroyAllWindows()

    # ========================================================
    # REPORT
    # ========================================================

    print()
    print("=" * 75)

    print(
        "COURTVISION V53 COMPLETE"
    )

    print("=" * 75)

    print(
        f"Input duration    : "
        f"{duration:.2f}s"
    )

    print(
        f"Output duration   : "
        f"{frame_number / fps:.2f}s"
    )

    print(
        f"Detected frames   : "
        f"{detected_frames}"
    )

    print(
        f"Predicted frames  : "
        f"{predicted_frames}"
    )

    print(
        f"Searching frames  : "
        f"{searching_frames}"
    )

    print(
        f"YOLO accepts      : "
        f"{yolo_accepts}"
    )

    print(
        f"Motion accepts    : "
        f"{motion_accepts}"
    )

    print(
        f"Motion candidates : "
        f"{motion_candidates_seen}"
    )

    print()

    print(
        f"HELD rows         : "
        f"{held_frames}"
    )

    print(
        f"RELEASE rows      : "
        f"{release_frames}"
    )

    print(
        f"FLIGHT rows       : "
        f"{flight_frames}"
    )

    print(
        f"IMPACT rows       : "
        f"{impact_frames}"
    )

    print(
        f"UNCERTAIN rows    : "
        f"{uncertain_frames}"
    )

    print()

    if first_acquisition_frame is not None:

        print(
            f"First acquisition : "
            f"frame {first_acquisition_frame}"
        )

        print(
            f"Acquisition time  : "
            f"{(first_acquisition_frame - 1) / fps:.3f}s"
        )

    else:

        print(
            "First acquisition : NONE"
        )

    if tracker.release_frame is not None:

        print(
            f"Release frame     : "
            f"{tracker.release_frame}"
        )

        print(
            f"Release time      : "
            f"{(tracker.release_frame - 1) / fps:.3f}s"
        )

    else:

        print(
            "Release frame     : NONE"
        )

    if tracker.impact_frame is not None:

        print(
            f"Impact frame      : "
            f"{tracker.impact_frame}"
        )

        print(
            f"Impact time       : "
            f"{(tracker.impact_frame - 1) / fps:.3f}s"
        )

    else:

        print(
            "Impact frame      : NONE"
        )

    if frame_number > 0:

        print(
            f"Detection rate    : "
            f"{100.0 * detected_frames / frame_number:.1f}%"
        )

    print()

    print(
        f"Video output      : "
        f"{output_path}"
    )

    print(
        f"CSV output        : "
        f"{csv_path}"
    )

    print("=" * 75)


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":
    main()