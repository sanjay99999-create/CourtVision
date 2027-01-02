"""Camera-compensated motion candidates for a ball in flight.

General-purpose detectors (e.g. the COCO "sports ball" class) rarely fire on
a small, motion-blurred basketball in flight in broadcast or gym footage,
which is exactly the part of the trajectory that shot analysis needs. With
camera registration the gym is static once the neighbouring frames are
warped onto the current one, so a small compact blob that differs from both
the previous and the next frame, and is not on a player, is a candidate
flying object.

Candidates are stored as ``ball`` detections with source ``motion`` and the
same orange/shape/size evidence as detector candidates. They never become
ball positions on their own: the tracker's single-ball path (motion
continuity, size prior, static-clutter suppression) decides which, if any,
form the ball's trajectory.
"""

from __future__ import annotations

import logging
import math
import time
from collections import deque

import cv2
import numpy as np
import pandas as pd

from courtvision.detection.store import DET_COLUMNS
from courtvision.detection.verification import orange_support, shape_support, size_support
from courtvision.entities import VideoInfo
from courtvision.frames import FrameIndex
from courtvision.video import FrameReader

log = logging.getLogger(__name__)


def motion_candidates(cur: np.ndarray, prev: np.ndarray, nxt: np.ndarray, A_prev: np.ndarray, A_next: np.ndarray,
                      persons: np.ndarray | None, overlay: np.ndarray | None, threshold: float = 28.0,
                      edge_gain: float = 0.15, min_excess: float = 5.0, r_min: float = 1.5, r_max: float = 14.0,
                      max_candidates: int = 12) -> list[tuple]:
    """(x1, y1, x2, y2, conf) of compact blobs moving against the registered background.

    ``A_prev`` / ``A_next`` map the previous / next frame's pixels onto ``cur``.
    Residual misregistration makes static edges (court lines, banners) differ
    by about gradient x misalignment, so the threshold rises with the edge
    strength of the background (the warped neighbours); a ball over smooth
    floor or wall is unaffected.
    """
    h, w = cur.shape[:2]
    size = (w, h)
    valid = np.zeros((h, w), np.uint8)
    corners = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float64)
    blurred = cv2.GaussianBlur(cur, (3, 3), 0)
    diffs, edges = [], []
    for k, (img, A) in enumerate(((prev, A_prev), (nxt, A_next))):
        warped = cv2.GaussianBlur(cv2.warpPerspective(img, A, size, flags=cv2.INTER_LINEAR), (3, 3), 0)
        diffs.append(cv2.absdiff(blurred, warped).max(axis=2).astype(np.float32))
        gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
        gx, gy = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        edges.append(cv2.magnitude(gx, gy))
        poly = cv2.perspectiveTransform(corners.reshape(-1, 1, 2), A).reshape(-1, 2)
        m = np.zeros((h, w), np.uint8)
        cv2.fillConvexPoly(m, np.round(poly).astype(np.int32), 255)
        valid = m if k == 0 else cv2.bitwise_and(valid, m)
    # Present now but somewhere else before *and* after: no ghost at the old position.
    motion = np.minimum(diffs[0], diffs[1])
    tau = threshold + edge_gain * cv2.dilate(np.maximum(edges[0], edges[1]), np.ones((3, 3), np.uint8))
    motion[cv2.erode(valid, np.ones((7, 7), np.uint8)) == 0] = 0
    if overlay is not None:
        motion[overlay == 0] = 0
    mask = (motion > tau).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    mask = cv2.dilate(mask, np.ones((3, 3), np.uint8))
    n, labels, stats, cents = cv2.connectedComponentsWithStats(mask, connectivity=8)
    out = []
    a_min, a_max = math.pi * r_min ** 2, 1.5 * math.pi * (r_max + 1) ** 2
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if not (a_min <= area <= a_max) or max(bw, bh) > 3.5 * min(bw, bh) or area < 0.35 * bw * bh:
            continue
        cx, cy = cents[i]
        if persons is not None and len(persons):
            pw = persons[:, 2] - persons[:, 0]
            ph = persons[:, 3] - persons[:, 1]
            on_body = ((cx >= persons[:, 0] - 0.05 * pw) & (cx <= persons[:, 2] + 0.05 * pw)
                       & (cy >= persons[:, 1] - 0.02 * ph) & (cy <= persons[:, 3]))
            if on_body.any():
                continue
        sl = (slice(y, y + bh), slice(x, x + bw))
        sel = labels[sl] == i
        contrast = float((motion[sl][sel] - tau[sl][sel]).mean())
        if contrast < min_excess:
            continue
        fill = area / float(bw * bh)
        conf = float(np.clip(0.2 + 0.4 * min(1.0, max(0.0, contrast) / 50.0) + 0.3 * fill, 0.0, 0.9))
        r = 0.5 * max(bw, bh)
        out.append((cx - r, cy - r, cx + r, cy + r, conf))
    out.sort(key=lambda c: -c[4])
    return out[:max_candidates]


def run_motion_pass(info: VideoInfo, fi: FrameIndex, persons: dict[int, np.ndarray], overlay: np.ndarray | None,
                    stride: int, gap_s: float = 0.05, max_width: int = 960, progress=None) -> pd.DataFrame:
    """Motion candidates for every ``stride``-th frame (registered frames only)."""
    k = max(1, int(round(gap_s * info.fps)))
    buf: deque = deque(maxlen=2 * k + 1)
    rows = []
    s = min(1.0, max_width / float(info.width))
    S, S_inv = np.diag([s, s, 1.0]), np.diag([1.0 / s, 1.0 / s, 1.0])
    pw, ph = int(round(info.width * s)), int(round(info.height * s))
    r_max = max(4.0, 0.03 * ph)
    if overlay is not None and overlay.shape[:2] != (ph, pw):
        overlay = cv2.resize(overlay, (pw, ph), interpolation=cv2.INTER_NEAREST)
    total = (info.end_frame or info.frame_count) - info.start_frame
    t0 = time.time()
    for idx, frame in FrameReader(info):
        buf.append((idx, cv2.resize(frame, (pw, ph), interpolation=cv2.INTER_AREA) if s < 1 else frame))
        if len(buf) < buf.maxlen:
            continue
        t_idx, cur = buf[k]
        if (t_idx - info.start_frame) % stride:
            continue
        (p_idx, prev), (n_idx, nxt) = buf[0], buf[-1]
        A_prev, A_next = fi.image_motion(p_idx, t_idx), fi.image_motion(n_idx, t_idx)
        if A_prev is None or A_next is None or fi.scene_of(p_idx) != fi.scene_of(n_idx):
            continue
        boxes = persons.get(t_idx)
        heights = (boxes[:, 3] - boxes[:, 1]) if boxes is not None and len(boxes) else None
        cands = motion_candidates(cur, prev, nxt, S @ A_prev @ S_inv, S @ A_next @ S_inv,
                                  boxes * s if boxes is not None else None, overlay, r_max=r_max)
        for x1, y1, x2, y2, conf in cands:
            box = (x1, y1, x2, y2)
            rows.append((t_idx, "ball", x1 / s, y1 / s, x2 / s, y2 / s, conf, "motion", orange_support(cur, box),
                         shape_support(cur, box), size_support(0.5 * (x2 - x1) / s, heights)))
        if progress is not None and (t_idx - info.start_frame) % (stride * 200) == 0:
            done = t_idx - info.start_frame + 1
            progress(done, total, f"{done / max(1e-6, time.time() - t0):.0f} video-fps")
    return pd.DataFrame(rows, columns=DET_COLUMNS)
