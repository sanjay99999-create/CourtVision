"""ByteTrack-style multi-player tracking with camera-motion compensation.

* Kalman filter on (cx, cy, aspect, height) with constant velocity.
* Before association, predicted boxes are warped by the inter-frame camera
  motion from the registration stage, so panning does not break tracks.
* Stage 1 matches high-confidence detections to all live tracks by IoU,
  stage 2 recovers low-confidence detections for still-unmatched tracks.
* Only frames where a detection was matched are emitted (no invented boxes).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from courtvision.config import PlayerTrackConfig
from courtvision.entities import PERSON, VideoInfo
from courtvision.frames import FrameIndex
from courtvision.geometry import apply_homography, iou_matrix

log = logging.getLogger(__name__)

PLAYER_TRACK_COLUMNS = ["frame", "time", "track_id", "x1", "y1", "x2", "y2", "conf", "det_row", "scene"]


class KalmanXYAH:
    pos_w = 1.0 / 20
    vel_w = 1.0 / 160

    def __init__(self):
        self.F = np.eye(8)
        for i in range(4):
            self.F[i, i + 4] = 1.0
        self.Hm = np.eye(4, 8)

    def initiate(self, z):
        mean = np.r_[z, np.zeros(4)]
        h = z[3]
        std = [2 * self.pos_w * h, 2 * self.pos_w * h, 1e-2, 2 * self.pos_w * h,
               10 * self.vel_w * h, 10 * self.vel_w * h, 1e-5, 10 * self.vel_w * h]
        return mean, np.diag(np.square(std))

    def predict(self, mean, cov):
        h = mean[3]
        std = [self.pos_w * h, self.pos_w * h, 1e-2, self.pos_w * h, self.vel_w * h, self.vel_w * h, 1e-5, self.vel_w * h]
        mean = self.F @ mean
        cov = self.F @ cov @ self.F.T + np.diag(np.square(std))
        return mean, cov

    def update(self, mean, cov, z):
        h = mean[3]
        R = np.diag(np.square([self.pos_w * h, self.pos_w * h, 1e-1, self.pos_w * h]))
        S = self.Hm @ cov @ self.Hm.T + R
        K = cov @ self.Hm.T @ np.linalg.inv(S)
        mean = mean + K @ (z - self.Hm @ mean)
        cov = (np.eye(8) - K @ self.Hm) @ cov
        return mean, cov


def xyxy_to_xyah(b):
    w, h = b[2] - b[0], b[3] - b[1]
    return np.array([b[0] + w / 2, b[1] + h / 2, w / max(h, 1e-6), h])


def xyah_to_xyxy(m):
    x, y, a, h = m[:4]
    w = a * h
    return np.array([x - w / 2, y - h / 2, x + w / 2, y + h / 2])


@dataclass
class _Track:
    tid: int
    mean: np.ndarray
    cov: np.ndarray
    hits: int = 1
    confirmed: bool = False
    last_frame: int = 0
    history: list = field(default_factory=list)

    def box(self) -> np.ndarray:
        return xyah_to_xyxy(self.mean)


class PlayerTracker:
    def __init__(self, cfg: PlayerTrackConfig, info: VideoInfo, frames: FrameIndex):
        self.cfg = cfg
        self.info = info
        self.fi = frames
        self.kf = KalmanXYAH()
        self.buffer = max(1, int(round(cfg.track_buffer_s * info.fps)))

    def _compensate(self, tracks: list[_Track], prev_frame: int, frame: int) -> None:
        A = self.fi.image_motion(prev_frame, frame)
        if A is None:
            return
        lin = A[:2, :2] / A[2, 2]
        s = float(np.sqrt(abs(np.linalg.det(lin))))
        for t in tracks:
            cx, cy = apply_homography(A, [[t.mean[0], t.mean[1]]])[0]
            t.mean[0], t.mean[1] = cx, cy
            t.mean[3] *= s
            t.mean[4:6] = lin @ t.mean[4:6]
            t.mean[7] *= s

    def _associate(self, tracks, boxes, thresh_iou):
        if not tracks or len(boxes) == 0:
            return [], list(range(len(tracks))), list(range(len(boxes)))
        tb = np.array([t.box() for t in tracks])
        iou = iou_matrix(tb, boxes)
        cost = 1.0 - iou
        rows, cols = linear_sum_assignment(cost)
        matches, used_t, used_d = [], set(), set()
        for r, c in zip(rows, cols):
            if iou[r, c] >= thresh_iou:
                matches.append((r, c))
                used_t.add(r)
                used_d.add(c)
        return matches, [i for i in range(len(tracks)) if i not in used_t], [j for j in range(len(boxes)) if j not in used_d]

    def track(self, detections: pd.DataFrame, run_frames: list[int]) -> pd.DataFrame:
        c = self.cfg
        persons = detections[detections["label"] == PERSON]
        by_frame = {int(f): g for f, g in persons.groupby("frame")}
        next_id = 1
        finished: list[_Track] = []
        tracks: list[_Track] = []
        prev_frame = None
        prev_scene = None
        for f in run_frames:
            scene = self.fi.scene_of(f)
            if scene != prev_scene:
                finished.extend(t for t in tracks if t.confirmed)
                tracks = []
                prev_frame = None
            prev_scene = scene
            for t in tracks:
                t.mean, t.cov = self.kf.predict(t.mean, t.cov)
            if prev_frame is not None:
                self._compensate(tracks, prev_frame, f)
            g = by_frame.get(f)
            if g is None or g.empty:
                boxes = np.zeros((0, 4))
                confs = np.zeros(0)
                rows = np.zeros(0, dtype=int)
            else:
                boxes = g[["x1", "y1", "x2", "y2"]].to_numpy(dtype=float)
                confs = g["conf"].to_numpy(dtype=float)
                rows = g.index.to_numpy()
            high = np.nonzero(confs >= c.high_thresh)[0]
            low = np.nonzero((confs >= c.low_thresh) & (confs < c.high_thresh))[0]

            m1, un_t, un_d = self._associate(tracks, boxes[high], c.match_iou)
            matched_tracks = []
            for ti, dj in m1:
                matched_tracks.append((tracks[ti], high[dj]))
            remaining = [tracks[i] for i in un_t if tracks[i].last_frame == prev_frame or prev_frame is None]
            lost_unmatched = [tracks[i] for i in un_t if not (tracks[i].last_frame == prev_frame or prev_frame is None)]
            m2, un_t2, _ = self._associate(remaining, boxes[low], c.second_match_iou)
            for ti, dj in m2:
                matched_tracks.append((remaining[ti], low[dj]))
            unmatched_tracks = [remaining[i] for i in un_t2] + lost_unmatched

            for t, d in matched_tracks:
                t.mean, t.cov = self.kf.update(t.mean, t.cov, xyxy_to_xyah(boxes[d]))
                t.hits += 1
                t.last_frame = f
                if t.hits >= c.min_hits:
                    t.confirmed = True
                t.history.append((f, *boxes[d], confs[d], int(rows[d])))

            survivors = [t for t, _ in matched_tracks]
            for t in unmatched_tracks:
                if not t.confirmed:
                    continue  # tentative tracks die on their first miss
                if f - t.last_frame <= self.buffer:
                    survivors.append(t)
                else:
                    finished.append(t)
            for dj in un_d:
                d = high[dj]
                if confs[d] < c.new_track_thresh:
                    continue
                mean, cov = self.kf.initiate(xyxy_to_xyah(boxes[d]))
                t = _Track(next_id, mean, cov, last_frame=f, confirmed=c.min_hits <= 1)
                t.history.append((f, *boxes[d], confs[d], int(rows[d])))
                next_id += 1
                survivors.append(t)
            tracks = survivors
            prev_frame = f
        finished.extend(t for t in tracks if t.confirmed)

        min_len = max(1, int(round(c.min_track_s * self.info.fps)))
        out = []
        for t in finished:
            if not t.history or t.history[-1][0] - t.history[0][0] + 1 < min_len:
                continue
            scene = self.fi.scene_of(t.history[0][0])
            for f, x1, y1, x2, y2, conf, row in t.history:
                out.append((f, t.tid, x1, y1, x2, y2, conf, row, scene))
        df = pd.DataFrame(out, columns=["frame", "track_id", "x1", "y1", "x2", "y2", "conf", "det_row", "scene"])
        df = df.sort_values(["frame", "track_id"]).reset_index(drop=True)
        df.insert(1, "time", df["frame"] / self.info.fps)
        return df[PLAYER_TRACK_COLUMNS]
