
from ultralytics import YOLO
import cv2
import math
import os


# ============================================================
# 1. CONFIGURATION
# ============================================================

VIDEO_PATH = "../basketball_partB.mp4"
MODEL_PATH = "runs/detect/train-2/weights/best.pt"
OUTPUT_PATH = "hoop_detection_final.mp4"

# YOLO inference
CONFIDENCE = 0.20
IMAGE_SIZE = 960
IOU_THRESHOLD = 0.65
MAX_DETECTIONS = 30

# Model classes
BACKBOARD_CLASS = 0
HOOP_CLASS = 2

# Hoop/backboard geometric relationship
MAX_HORIZONTAL_OFFSET = 1.20
MIN_VERTICAL_OFFSET = 0.35
MAX_VERTICAL_OFFSET = 1.55

# Tracking
MAX_TRACK_DISTANCE = 0.12
MAX_CAMERA_CUT_DISTANCE = 0.25
PENDING_MATCH_DISTANCE = 0.08

CAMERA_CUT_CONFIRM_FRAMES = 3
MAX_MISSED_FRAMES = 12

SMOOTHING_ALPHA = 0.35

# Camera cut detection
CAMERA_CUT_HISTOGRAM_THRESHOLD = 0.25


# ============================================================
# 2. LOAD MODEL
# ============================================================

print("\nLoading CourtVision model...")

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

model = YOLO(MODEL_PATH)

print("Model classes:", model.names)

if model.names.get(BACKBOARD_CLASS) != "backboard":
    raise ValueError("Incorrect backboard class ID.")

if model.names.get(HOOP_CLASS) != "hoop":
    raise ValueError("Incorrect hoop class ID.")


# ============================================================
# 3. OPEN VIDEO
# ============================================================

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    raise RuntimeError(f"Cannot open video: {VIDEO_PATH}")

fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

if fps <= 0:
    fps = 30.0

if width <= 0 or height <= 0:
    cap.release()
    raise RuntimeError("Invalid video dimensions.")

diagonal = math.hypot(width, height)

writer = cv2.VideoWriter(
    OUTPUT_PATH,
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (width, height)
)

if not writer.isOpened():
    cap.release()
    raise RuntimeError("Could not create output video.")


# ============================================================
# 4. GEOMETRY HELPERS
# ============================================================

def center(box):
    x1, y1, x2, y2 = box
    return (
        (x1 + x2) / 2,
        (y1 + y2) / 2
    )


def normalized_distance(a, b):
    return math.hypot(
        a[0] - b[0],
        a[1] - b[1]
    ) / diagonal


# ============================================================
# 5. CAMERA CUT DETECTION
# ============================================================

previous_histogram = None


def detect_camera_cut(frame):
    global previous_histogram

    small = cv2.resize(frame, (320, 180))
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

    histogram = cv2.calcHist(
        [gray],
        [0],
        None,
        [64],
        [0, 256]
    )

    cv2.normalize(histogram, histogram)

    is_cut = False

    if previous_histogram is not None:
        similarity = cv2.compareHist(
            previous_histogram,
            histogram,
            cv2.HISTCMP_CORREL
        )

        is_cut = (
            similarity < CAMERA_CUT_HISTOGRAM_THRESHOLD
        )

    previous_histogram = histogram

    return is_cut


# ============================================================
# 6. DETECTION PAIRING
# ============================================================

def find_valid_pairs(backboards, hoops):

    pairs = []

    for board in backboards:

        bx1, by1, bx2, by2 = board["box"]

        bw = bx2 - bx1
        bh = by2 - by1

        if bw < 35 or bh < 25:
            continue

        board_cx = (bx1 + bx2) / 2

        for hoop in hoops:

            hx1, hy1, hx2, hy2 = hoop["box"]

            hw = hx2 - hx1
            hh = hy2 - hy1

            if hw < 12 or hh < 5 :
                continue

            hoop_cx, hoop_cy = center(hoop["box"])

            # Horizontal alignment
            dx = abs(board_cx - hoop_cx) / bw

            # Vertical relationship
            dy = (hoop_cy - by1) / bh

            if dx > MAX_HORIZONTAL_OFFSET:
                continue

            if not MIN_VERTICAL_OFFSET <= dy <= MAX_VERTICAL_OFFSET:
                continue

            # Hoop width relative to backboard width
            width_ratio = hw / bw

            if not 0.20 <= width_ratio <= 1.50:
                continue

            # Combined detection confidence
            confidence = (
                board["confidence"] + hoop["confidence"]
            ) / 2

            # Geometry score: lower is better
            alignment_score = dx
            vertical_score = abs(dy - 0.80)
            size_score = abs(math.log(width_ratio / 0.65))

            geometry_score = (
                0.45 * alignment_score
                + 0.30 * vertical_score
                + 0.15 * size_score
            )

            final_score = geometry_score - 0.25 * confidence

            pairs.append({
                "board": board,
                "hoop": hoop,
                "center": (hoop_cx, hoop_cy),
                "score": final_score,
                "confidence": confidence,
                "dx": dx,
                "dy": dy
            })

    return pairs


# ============================================================
# 7. TEMPORAL HOOP TRACKER
# ============================================================

class HoopTracker:

    def __init__(self):

        self.current_center = None
        self.current_box = None
        self.current_board = None

        self.missed_frames = 0

        self.pending_center = None
        self.pending_count = 0

        self.confirmed_updates = 0
        self.camera_resets = 0
        self.rejected_candidates = 0

        self.status = "SEARCHING"

    # --------------------------------------------------------
    # Reset tracking state
    # --------------------------------------------------------

    def clear(self):

        self.current_center = None
        self.current_box = None
        self.current_board = None

        self.missed_frames = 0

        self.pending_center = None
        self.pending_count = 0

        self.status = "SEARCHING"

    # --------------------------------------------------------
    # Accept a candidate
    # --------------------------------------------------------

    def accept(self, candidate, smooth=True):

        new_center = candidate["center"]

        if smooth and self.current_center is not None:

            alpha = SMOOTHING_ALPHA

            old_x, old_y = self.current_center
            new_x, new_y = new_center

            self.current_center = (
                alpha * new_x + (1 - alpha) * old_x,
                alpha * new_y + (1 - alpha) * old_y
            )

        else:
            self.current_center = new_center

        self.current_box = candidate["hoop"]["box"]
        self.current_board = candidate["board"]["box"]

        self.missed_frames = 0
        self.pending_center = None
        self.pending_count = 0

        self.confirmed_updates += 1
        self.status = "TRACKED"

    # --------------------------------------------------------
    # Select the best candidate
    # --------------------------------------------------------

    def select_candidate(self, pairs):

        if not pairs:
            return None

        # Initial acquisition
        if self.current_center is None:

            return min(
                pairs,
                key=lambda p: p["score"]
            )

        # Rank candidates by detection quality and distance
        # from the currently tracked hoop.
        ranked = []

        for pair in pairs:

            distance = normalized_distance(
                pair["center"],
                self.current_center
            )

            combined_score = pair["score"] + 2.0 * distance

            ranked.append(
                (combined_score, distance, pair)
            )

        ranked.sort(key=lambda item: item[0])

        best_score, best_distance, best_pair = ranked[0]

        # Normal tracking
        if best_distance <= MAX_TRACK_DISTANCE:
            return best_pair

        # Candidate is far from the current location.
        # Pass it to update(), which requires repeated
        # detections before accepting a new location.
        self.rejected_candidates += 1

        return best_pair

    # --------------------------------------------------------
    # Update tracker state
    # --------------------------------------------------------

    def update(self, candidate, camera_cut=False):

        # CAMERA CUT
        if camera_cut:

            self.clear()
            self.status = "CAMERA CUT"

            if candidate is not None:
                self.pending_center = candidate["center"]
                self.pending_count = 1

            return False

        # NO CANDIDATE
        if candidate is None:

            self.missed_frames += 1

            self.pending_center = None
            self.pending_count = 0

            if self.missed_frames <= MAX_MISSED_FRAMES:
                self.status = "OCCLUDED"

            else:
                self.clear()

            return False

        # INITIAL ACQUISITION
        if self.current_center is None:

            if self.pending_center is None:

                self.pending_center = candidate["center"]
                self.pending_count = 1

                self.status = "CONFIRMING"

                return False

            distance = normalized_distance(
                candidate["center"],
                self.pending_center
            )

            if distance <= PENDING_MATCH_DISTANCE:

                self.pending_count += 1
                self.pending_center = candidate["center"]

            else:

                self.pending_center = candidate["center"]
                self.pending_count = 1

            if self.pending_count >= CAMERA_CUT_CONFIRM_FRAMES:

                self.accept(candidate, smooth=False)

                return True

            self.status = "CONFIRMING"

            return False

        # NORMAL TRACKING
        distance = normalized_distance(
            candidate["center"],
            self.current_center
        )

        if distance <= MAX_TRACK_DISTANCE:

            self.accept(candidate, smooth=True)

            return True

        # POSSIBLE CAMERA LOCATION CHANGE
        if distance > MAX_CAMERA_CUT_DISTANCE:
            self.rejected_candidates += 1

        # Require repeated detections at the new location.
        if self.pending_center is not None:

            pending_distance = normalized_distance(
                candidate["center"],
                self.pending_center
            )

            if pending_distance <= PENDING_MATCH_DISTANCE:

                self.pending_count += 1
                self.pending_center = candidate["center"]

            else:

                self.pending_center = candidate["center"]
                self.pending_count = 1

        else:

            self.pending_center = candidate["center"]
            self.pending_count = 1

        if self.pending_count >= CAMERA_CUT_CONFIRM_FRAMES:

            self.accept(candidate, smooth=False)
            self.camera_resets += 1

            return True

        self.status = "CONFIRMING NEW LOCATION"

        return False


# ============================================================
# 8. DRAWING FUNCTIONS
# ============================================================

def draw_box(frame, box, label, color):

    if box is None:
        return

    x1, y1, x2, y2 = map(int, box)

    cv2.rectangle(
        frame,
        (x1, y1),
        (x2, y2),
        color,
        2
    )

    cv2.putText(
        frame,
        label,
        (x1, max(20, y1 - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        color,
        2
    )


def draw_status(frame, tracker, frame_number):

    lines = [
        f"Frame: {frame_number}/{total_frames}",
        f"Status: {tracker.status}",
        f"Missed: {tracker.missed_frames}",
        f"Pending: {tracker.pending_count}"
    ]

    for i, line in enumerate(lines):

        cv2.putText(
            frame,
            line,
            (20, 35 + i * 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2
        )


# ============================================================
# 9. MAIN PROCESSING
# ============================================================

tracker = HoopTracker()

frame_number = 0

raw_hoop_count = 0
raw_board_count = 0

valid_pair_frames = 0
tracked_frames = 0
occluded_frames = 0
camera_cut_count = 0

print("\nStarting CourtVision final hoop detection...\n")

try:

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        frame_number += 1

        # Camera cut detection
        camera_cut = detect_camera_cut(frame)

        if camera_cut:
            camera_cut_count += 1

        # ----------------------------------------------------
        # YOLO INFERENCE
        # ----------------------------------------------------

        results = model.predict(
            frame,
            imgsz=IMAGE_SIZE,
            conf=CONFIDENCE,
            iou=IOU_THRESHOLD,
            classes=[BACKBOARD_CLASS, HOOP_CLASS],
            max_det=MAX_DETECTIONS,
            verbose=False
        )

        backboards = []
        hoops = []

        for box in results[0].boxes:

            class_id = int(box.cls[0])
            confidence = float(box.conf[0])

            coords = tuple(
                map(int, box.xyxy[0].tolist())
            )

            detection = {
                "box": coords,
                "confidence": confidence
            }

            if class_id == BACKBOARD_CLASS:

                backboards.append(detection)
                raw_board_count += 1

            elif class_id == HOOP_CLASS:

                hoops.append(detection)
                raw_hoop_count += 1

        # ----------------------------------------------------
        # PAIRING
        # ----------------------------------------------------

        pairs = find_valid_pairs(
            backboards,
            hoops
        )

        if pairs:
            valid_pair_frames += 1

        candidate = tracker.select_candidate(pairs)
        if 2320 <= frame_number <= 2400:
            print(
            f"Frame {frame_number}: "
            f"Pairs={len(pairs)}, "
            f"Candidate={'YES' if candidate else 'NO'}, "
            f"Pending={tracker.pending_count}, "
            f"Missed={tracker.missed_frames}"
        )

        # ----------------------------------------------------
        # TRACKING
        # ----------------------------------------------------

        accepted = tracker.update(
            candidate,
            camera_cut=camera_cut
        )

        if accepted:
            tracked_frames += 1

        if tracker.status == "OCCLUDED":
            occluded_frames += 1

        # ----------------------------------------------------
        # ANNOTATION
        # ----------------------------------------------------

        annotated = frame.copy()

        if tracker.current_box is not None:

            if tracker.status == "TRACKED":

                draw_box(
                    annotated,
                    tracker.current_board,
                    "TRACKED BACKBOARD",
                    (255, 0, 0)
                )

                draw_box(
                    annotated,
                    tracker.current_box,
                    "TRACKED HOOP",
                    (0, 255, 0)
                )

            elif tracker.status == "OCCLUDED":

                draw_box(
                    annotated,
                    tracker.current_box,
                    "LAST KNOWN HOOP",
                    (0, 165, 255)
                )

        draw_status(
            annotated,
            tracker,
            frame_number
        )

        writer.write(annotated)

        # Progress report
        if frame_number % 500 == 0:

            print(
                f"Processed {frame_number}/{total_frames} "
                f"| Hoops: {raw_hoop_count} "
                f"| Boards: {raw_board_count} "
                f"| Pairs: {valid_pair_frames} "
                f"| Tracked: {tracked_frames}"
            )

finally:

    cap.release()
    writer.release()


# ============================================================
# 10. FINAL REPORT
# ============================================================

print("\n" + "=" * 55)
print("COURTVISION FINAL HOOP TRACKING REPORT")
print("=" * 55)

print(f"Frames processed: {frame_number}")

print(f"Raw hoop detections: {raw_hoop_count}")
print(f"Raw backboard detections: {raw_board_count}")

print(f"Frames with valid pairs: {valid_pair_frames}")
print(f"Confirmed tracking frames: {tracked_frames}")

print(f"Occlusion frames: {occluded_frames}")
print(f"Camera cuts detected: {camera_cut_count}")

print(f"Rejected candidates: {tracker.rejected_candidates}")
print(f"Camera location resets: {tracker.camera_resets}")

print(f"\nOutput saved to: {OUTPUT_PATH}")

print("=" * 55)
print("PROCESSING COMPLETE")
print("=" * 55)



