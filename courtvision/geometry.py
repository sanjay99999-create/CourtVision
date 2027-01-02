"""Small geometric helpers shared by trackers and analysis code."""

from __future__ import annotations

import math

import numpy as np


def box_center(box) -> tuple[float, float]:
    x1, y1, x2, y2 = box[:4]
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0


def box_foot(box) -> tuple[float, float]:
    x1, _, x2, y2 = box[:4]
    return (x1 + x2) / 2.0, float(y2)


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise IoU between (N,4) and (M,4) xyxy arrays."""
    a = np.asarray(a, dtype=float).reshape(-1, 4)
    b = np.asarray(b, dtype=float).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0)


def point_box_distance(px: float, py: float, box) -> float:
    """Distance from a point to an xyxy box (0 when inside)."""
    x1, y1, x2, y2 = box[:4]
    dx = max(x1 - px, 0.0, px - x2)
    dy = max(y1 - py, 0.0, py - y2)
    return math.hypot(dx, dy)


def behind_visible_point(px: float, py: float, boxes: np.ndarray, ball_r: float | None = None) -> np.ndarray:
    """Boolean mask of person boxes standing behind a body that covers ``(px, py)``.

    Players are drawn front to back by depth (feet lower in the image = closer).
    A *visible* ball over the torso of the front-most covering player cannot be
    held by someone further back: that player's hands would be hidden behind
    the front body. Ball positions above the head or beside the torso are not
    covered and do not penalise anyone. With ``ball_r``, a body only covers the
    ball if the ball is not much smaller than it would look at that player's
    depth (a held ball's radius is ~6% of the holder's height); a smaller ball
    is further away, so the box overlap is just the box being wider than the body.
    """
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
    if len(boxes) == 0:
        return np.zeros(0, dtype=bool)
    w = boxes[:, 2] - boxes[:, 0]
    h = np.maximum(boxes[:, 3] - boxes[:, 1], 1.0)
    cx = (boxes[:, 0] + boxes[:, 2]) / 2.0
    covers = (np.abs(px - cx) <= 0.35 * w) & (py >= boxes[:, 1] + 0.1 * h) & (py <= boxes[:, 1] + 0.75 * h)
    if ball_r is not None and ball_r > 0:
        covers &= ball_r >= 0.042 * h
    if not covers.any():
        return np.zeros(len(boxes), dtype=bool)
    k = int(np.argmax(np.where(covers, boxes[:, 3], -np.inf)))
    return boxes[:, 3] < boxes[k, 3] - 0.03 * h[k]


def torso_occlusion(boxes: np.ndarray) -> np.ndarray:
    """Fraction of each box's torso (jersey) region covered by a box in front of it.

    "In front" means feet lower in the image. Uses the same torso region as the
    jersey colour descriptor; the largest single overlap is reported.
    """
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
    n = len(boxes)
    out = np.zeros(n)
    if n < 2:
        return out
    w = boxes[:, 2] - boxes[:, 0]
    h = np.maximum(boxes[:, 3] - boxes[:, 1], 1.0)
    tx1, tx2 = boxes[:, 0] + 0.28 * w, boxes[:, 2] - 0.28 * w
    ty1, ty2 = boxes[:, 1] + 0.18 * h, boxes[:, 1] + 0.52 * h
    area = np.maximum((tx2 - tx1) * (ty2 - ty1), 1e-6)
    ix = np.clip(np.minimum(tx2[:, None], boxes[None, :, 2]) - np.maximum(tx1[:, None], boxes[None, :, 0]), 0, None)
    iy = np.clip(np.minimum(ty2[:, None], boxes[None, :, 3]) - np.maximum(ty1[:, None], boxes[None, :, 1]), 0, None)
    front = boxes[None, :, 3] > boxes[:, None, 3] + 0.02 * h[:, None]
    cover = np.where(front, ix * iy / area[:, None], 0.0)
    return cover.max(axis=1)


def apply_homography(H: np.ndarray, pts) -> np.ndarray:
    """Apply a 3x3 homography to (N,2) points."""
    pts = np.asarray(pts, dtype=float).reshape(-1, 2)
    if len(pts) == 0:
        return pts
    homo = np.hstack([pts, np.ones((len(pts), 1))]) @ np.asarray(H, dtype=float).T
    w = homo[:, 2:3]
    w = np.where(np.abs(w) < 1e-12, 1e-12, w)
    return homo[:, :2] / w


def transform_box(H: np.ndarray, box) -> np.ndarray:
    """Map an axis-aligned box through H and return the bounding box of its corners."""
    x1, y1, x2, y2 = box[:4]
    corners = apply_homography(H, [[x1, y1], [x2, y1], [x2, y2], [x1, y2]])
    return np.array([corners[:, 0].min(), corners[:, 1].min(), corners[:, 0].max(), corners[:, 1].max()])


def polygon_overlap(H_a_to_ref: np.ndarray, H_b_to_ref: np.ndarray, width: int, height: int) -> float:
    """Fraction of frame A's footprint (in reference space) covered by frame B's footprint."""
    import cv2

    corners = np.array([[0, 0], [width, 0], [width, height], [0, height]], dtype=float)
    pa = apply_homography(H_a_to_ref, corners).astype(np.float32)
    pb = apply_homography(H_b_to_ref, corners).astype(np.float32)
    area_a = abs(cv2.contourArea(pa))
    if area_a <= 1e-6:
        return 0.0
    try:
        inter, _ = cv2.intersectConvexConvex(pa, pb)
    except cv2.error:
        return 0.0
    return float(max(0.0, inter) / area_a)


def homography_is_sane(H: np.ndarray, max_scale_change: float = 1.5) -> bool:
    if H is None or not np.all(np.isfinite(H)):
        return False
    H = H / H[2, 2] if abs(H[2, 2]) > 1e-12 else H
    a = H[:2, :2]
    det = np.linalg.det(a)
    if det <= 0:
        return False
    scale = math.sqrt(det)
    if not (1.0 / max_scale_change <= scale <= max_scale_change):
        return False
    return abs(H[2, 0]) < 2e-3 and abs(H[2, 1]) < 2e-3


def interpolate_homography(Ha: np.ndarray, Hb: np.ndarray, t: float) -> np.ndarray:
    H = (1.0 - t) * (Ha / Ha[2, 2]) + t * (Hb / Hb[2, 2])
    return H / H[2, 2]
