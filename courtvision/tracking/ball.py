"""Offline single-ball tracking.

1. Score every detector candidate: confidence normalised per video and per
   source (detector vs. camera-compensated motion candidates for the ball in
   flight, see ``detection/motion.py``), the orange/shape verification
   evidence (from detection_partB.py) and a scale prior (a ball is ~6% of a
   nearby player's height).
2. Suppress static clutter: a reference-space location that holds a candidate
   in a large share of the frames where it is visible, for seconds, without a
   player touching it (orange logos, crowd colours).
3. Per scene, solve for the single best ball path with a Viterbi pass over all
   candidates. Edges join candidates up to ``max_gap_s`` apart if the motion is
   plausible under a constant-velocity prediction (velocity carried along the
   best path, camera motion compensated through the registration
   reference). Restart edges with a penalty allow re-acquisition after a loss.
   Each point contributes ``score - chain_min_score``, so weak candidates are
   only kept when they continue a strong path.
4. Fill short gaps inside continuous segments (quadratic flight fit when it
   explains the neighbouring points, otherwise linear). Filled points are
   flagged ``interpolated`` and never presented as detections.
"""

from __future__ import annotations

import logging
import math
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import pandas as pd

from courtvision.config import BallTrackConfig
from courtvision.entities import BALL, DETECTED, INTERPOLATED, PERSON, VideoInfo
from courtvision.frames import FrameIndex

log = logging.getLogger(__name__)

BALL_TRACK_COLUMNS = ["frame", "time", "x", "y", "r", "xr", "yr", "ref_id", "status", "score", "segment", "scene"]


@dataclass
class Cand:
    row: int
    frame: int
    x: float
    y: float
    r: float
    score: float
    ref: int | None
    xr: float
    yr: float
    scale: float


def score_candidates(balls: pd.DataFrame) -> np.ndarray:
    conf = balls["conf"].to_numpy(dtype=float)
    if len(conf) == 0:
        return conf
    # Confidence is normalised per video and per source (a detector and the
    # motion pass have unrelated confidence scales).
    sources = balls["source"].astype(str).to_numpy() if "source" in balls.columns else np.full(len(conf), "")
    c = np.zeros(len(conf))
    for src in np.unique(sources):
        sel = sources == src
        norm = float(np.clip(np.quantile(conf[sel], 0.9), 0.1, 0.6))
        c[sel] = np.clip(conf[sel] / norm, 0.0, 1.0)
    orange = balls["orange"].to_numpy(dtype=float)
    shape = balls["shape"].to_numpy(dtype=float)
    has_visual = np.isfinite(orange) & np.isfinite(shape)
    visual = np.where(has_visual, 0.6 * np.nan_to_num(orange) + 0.4 * np.nan_to_num(shape), 0.5)
    score = np.where(has_visual, 0.65 * c + 0.35 * visual, c)
    size = balls["size"].to_numpy(dtype=float) if "size" in balls.columns else np.full(len(conf), np.nan)
    return np.where(np.isfinite(size), score * (0.35 + 0.65 * np.nan_to_num(size)), score)


class BallTracker:
    RESTART_PENALTY = 1.0
    START_PENALTY = 0.3

    def __init__(self, cfg: BallTrackConfig, info: VideoInfo, frames: FrameIndex):
        self.cfg = cfg
        self.info = info
        self.fi = frames
        self.fps = info.fps
        self.vmax = cfg.max_speed_fw_per_s * info.width / info.fps  # px per frame
        self.n_static = 0

    # --------------------------------------------------------- candidates
    def _visible_counts(self, ref: int, centers: np.ndarray) -> np.ndarray:
        """Number of frames of camera ``ref`` in which each reference point is in view."""
        frames = [f for f, r in self.fi.ref.items() if r == ref]
        if not frames:
            return np.zeros(len(centers))
        Hinv = np.stack([self.fi.H_inv(f) for f in frames])
        homo = np.hstack([centers, np.ones((len(centers), 1))])
        p = np.einsum("nij,kj->nki", Hinv, homo)
        w = np.where(np.abs(p[..., 2]) < 1e-9, 1e-9, p[..., 2])
        u, v = p[..., 0] / w, p[..., 1] / w
        inside = (u >= 0) & (u < self.info.width) & (v >= 0) & (v < self.info.height)
        return inside.sum(axis=0)

    def static_flags(self, cands: list[Cand], persons: dict[int, np.ndarray]) -> np.ndarray:
        """Flag clutter: a location holding a candidate in >=30% of the frames in
        which it is visible, over >= static_suppress_s, while no player touches it."""
        min_span = max(2, int(round(self.cfg.static_suppress_s * self.fps)))
        cell = max(2.0, 3.0 * self.cfg.static_radius_px)
        cells: dict[tuple, list[int]] = defaultdict(list)
        for i, c in enumerate(cands):
            key = (c.ref if c.ref is not None else -1,
                   int(round(c.xr / (cell * c.scale))), int(round(c.yr / (cell * c.scale))))
            cells[key].append(i)
        flags = np.zeros(len(cands), dtype=bool)
        by_ref: dict[int, list[tuple]] = defaultdict(list)
        for key, idxs in cells.items():
            frames = sorted({cands[i].frame for i in idxs})
            if len(frames) < 0.3 * min_span or frames[-1] - frames[0] < min_span:
                continue
            by_ref[key[0]].append((key, idxs, frames))
        for ref, items in by_ref.items():
            if ref >= 0:
                centers = np.array([[np.mean([cands[i].xr for i in idxs]), np.mean([cands[i].yr for i in idxs])]
                                    for _, idxs, _ in items])
                visible = self._visible_counts(ref, centers)
            else:
                visible = np.array([fr[-1] - fr[0] + 1 for _, _, fr in items])
            for (_, idxs, frames), vis in zip(items, visible):
                if len(frames) < 0.3 * max(vis, 1):
                    continue
                for i in idxs:
                    c = cands[i]
                    boxes = persons.get(c.frame)
                    touched = boxes is not None and len(boxes) and np.any(
                        (boxes[:, 0] <= c.x) & (c.x <= boxes[:, 2]) & (boxes[:, 1] <= c.y) & (c.y <= boxes[:, 3]))
                    if not touched:
                        flags[i] = True
        return flags

    def stationary_flags(self, cands: list[Cand], persons: dict[int, np.ndarray]) -> np.ndarray:
        """Flag candidates that sit still (camera-compensated) for >= stationary_s
        without a player touching them. A live ball is never motionless and
        untouched for that long; a rim edge, logo or light reflection is."""
        min_frames = max(3, int(round(self.cfg.stationary_s * self.fps)))
        order = sorted(range(len(cands)), key=lambda i: cands[i].frame)
        clusters: list[dict] = []
        active: list[dict] = []
        for i in order:
            c = cands[i]
            radius = 2.0 * self.cfg.static_radius_px * c.scale
            best = None
            for cl in active:
                if cl["ref"] == c.ref and c.frame - cl["last"] <= 2 and c.frame != cl["last"]:
                    if math.hypot(c.xr - cl["x"], c.yr - cl["y"]) <= radius:
                        best = cl
                        break
            if best is None:
                best = {"ref": c.ref, "x": c.xr, "y": c.yr, "first": c.frame, "last": c.frame, "members": []}
                clusters.append(best)
                active.append(best)
            best["members"].append(i)
            best["last"] = c.frame
            active = [cl for cl in active if c.frame - cl["last"] <= 2]
        flags = np.zeros(len(cands), dtype=bool)
        for cl in clusters:
            if cl["last"] - cl["first"] + 1 < min_frames:
                continue
            touched = 0
            for i in cl["members"]:
                c = cands[i]
                boxes = persons.get(c.frame)
                if boxes is not None and len(boxes):
                    w = boxes[:, 2] - boxes[:, 0]
                    h = boxes[:, 3] - boxes[:, 1]
                    if np.any((boxes[:, 0] - 0.15 * w <= c.x) & (c.x <= boxes[:, 2] + 0.15 * w)
                              & (boxes[:, 1] - 0.25 * h <= c.y) & (c.y <= boxes[:, 3])):
                        touched += 1
            if touched < 0.5 * len(cl["members"]):
                flags[cl["members"]] = True
        return flags

    def build_candidates(self, detections: pd.DataFrame) -> list[Cand]:
        balls = detections[detections["label"] == BALL].copy()
        if balls.empty:
            return []
        balls["score"] = score_candidates(balls)
        cx = ((balls["x1"] + balls["x2"]) / 2).to_numpy()
        cy = ((balls["y1"] + balls["y2"]) / 2).to_numpy()
        rr = (np.maximum(balls["x2"] - balls["x1"], balls["y2"] - balls["y1"]) / 2).to_numpy()
        cands = []
        for row, f, x, y, r, s in zip(balls.index.to_numpy(), balls["frame"].to_numpy(), cx, cy, rr, balls["score"].to_numpy()):
            f = int(f)
            ref = self.fi.ref_of(f)
            if ref is not None:
                xr, yr = self.fi.to_ref(f, [[x, y]])[0]
                scale = self.fi.scale(f)
            else:
                xr, yr, scale = x, y, 1.0
            cands.append(Cand(int(row), f, float(x), float(y), float(r), float(s), ref, float(xr), float(yr), scale))
        persons = {}
        for f, grp in detections[detections["label"] == PERSON].groupby("frame"):
            persons[int(f)] = grp[["x1", "y1", "x2", "y2"]].to_numpy(dtype=float)
        static = self.static_flags(cands, persons) | self.stationary_flags(cands, persons)
        self.n_static = int(static.sum())
        if static.any():
            log.info("Ball: suppressed %d static clutter candidates", self.n_static)
        return [c for c, s in zip(cands, static) if not s]

    # -------------------------------------------------------------- viterbi
    def best_path(self, cands: list[Cand]) -> list[tuple[Cand, bool]]:
        """Best ball path through one scene's candidates.

        Returns [(candidate, continues_previous)] in frame order, where the
        flag is False at path starts and restart edges.
        """
        if not cands:
            return []
        cands = sorted(cands, key=lambda c: c.frame)
        n = len(cands)
        fr = np.array([c.frame for c in cands])
        img = np.array([[c.x, c.y] for c in cands])
        refp = np.array([[c.xr, c.yr] for c in cands])
        ref = np.array([c.ref if c.ref is not None else -1 for c in cands])
        scale = np.array([max(c.scale, 1e-6) for c in cands])
        rad = np.array([c.r for c in cands])
        gain = np.array([c.score for c in cands]) - self.cfg.chain_min_score
        max_gap = max(1, int(round(self.cfg.max_gap_s * self.fps)))
        width = self.info.width

        best = np.full(n, -np.inf)
        pred = np.full(n, -1)
        cont = np.zeros(n, dtype=bool)
        v_img = np.zeros((n, 2))
        v_ref = np.zeros((n, 2))
        v_ref_ok = np.zeros(n, dtype=bool)
        prefix_val, prefix_arg = -np.inf, -1

        i = 0
        while i < n:
            j = i
            while j < n and fr[j] == fr[i]:
                j += 1
            t = fr[i]
            lo = np.searchsorted(fr, t - max_gap, side="left")
            cur = np.arange(i, j)
            prev = np.arange(lo, i)
            prev = prev[np.isfinite(best[prev])] if len(prev) else prev
            cont_val = np.full(len(cur), -np.inf)
            cont_arg = np.full(len(cur), -1)
            if len(prev):
                gap = (t - fr[prev]).astype(float)                                   # (m,)
                pred_img = img[prev] + v_img[prev] * gap[:, None]
                pred_ref = refp[prev] + v_ref[prev] * gap[:, None]
                same = (ref[cur][:, None] == ref[prev][None, :]) & (ref[cur][:, None] >= 0)
                d_img = np.linalg.norm(img[cur][:, None, :] - pred_img[None, :, :], axis=2)
                d_ref = np.linalg.norm(refp[cur][:, None, :] - pred_ref[None, :, :], axis=2) / scale[cur][:, None]
                use_ref = same & v_ref_ok[prev][None, :] | same & (np.linalg.norm(v_img[prev], axis=1) == 0)[None, :]
                d = np.where(use_ref, d_ref, d_img)
                raw_ref = np.linalg.norm(refp[cur][:, None, :] - refp[prev][None, :, :], axis=2) / scale[cur][:, None]
                raw_img = np.linalg.norm(img[cur][:, None, :] - img[prev][None, :, :], axis=2)
                raw = np.where(same, raw_ref, raw_img) / gap[None, :]
                speed = np.linalg.norm(v_img[prev], axis=1)
                allowed = 6.0 + 2.0 * rad[prev] + (0.6 * speed + 0.012 * width) * gap        # (m,)
                ok = (d <= allowed[None, :]) & (raw <= 1.5 * self.vmax)
                val = best[prev][None, :] - 0.3 * d / allowed[None, :] - 0.05 * (gap[None, :] - 1)
                val = np.where(ok, val, -np.inf)
                k = np.argmax(val, axis=1)
                cont_val = val[np.arange(len(cur)), k]
                cont_arg = prev[k]
            restart_val = prefix_val - self.RESTART_PENALTY
            for a, ci in enumerate(cur):
                options = (-self.START_PENALTY, cont_val[a], restart_val)
                choice = int(np.argmax(options))
                best[ci] = gain[ci] + options[choice]
                if choice == 1:
                    p = cont_arg[a]
                    pred[ci], cont[ci] = p, True
                    g = float(fr[ci] - fr[p])
                    v_img[ci] = (img[ci] - img[p]) / g
                    if ref[ci] >= 0 and ref[ci] == ref[p]:
                        v_ref[ci] = (refp[ci] - refp[p]) / g
                        v_ref_ok[ci] = True
                elif choice == 2:
                    pred[ci] = prefix_arg
            # prefix covers candidates of frames strictly before the next frame
            k = cur[np.argmax(best[cur])]
            if best[k] > prefix_val:
                prefix_val, prefix_arg = best[k], k
            i = j
        end = int(np.argmax(best))
        if best[end] <= 0:
            return []
        path = []
        while end >= 0:
            path.append((cands[end], bool(cont[end])))
            end = int(pred[end])
        path.reverse()
        return path

    # ------------------------------------------------------------ filling
    def _fill_gap(self, before: list[Cand], after: list[Cand]) -> list[tuple]:
        """Fill frames between before[-1] and after[0].

        Uses a quadratic-in-time fit (ballistic flight) over up to 4 points on
        each side when it explains them well; otherwise linear interpolation.
        Works in reference coordinates when all points share a camera
        reference, so camera motion during the gap is handled.
        """
        a, b = before[-1], after[0]
        pts = before + after
        same_ref = a.ref is not None and all(p.ref == a.ref for p in pts)
        t = np.array([p.frame for p in pts], dtype=float)
        X = np.array([p.xr if same_ref else p.x for p in pts])
        Y = np.array([p.yr if same_ref else p.y for p in pts])
        fit = None
        if len(before) >= 2 and len(after) >= 2 and len(pts) >= 5:
            t0 = t.mean()
            cx = np.polyfit(t - t0, X, 1)
            cy = np.polyfit(t - t0, Y, 2)
            res = np.hypot(np.polyval(cx, t - t0) - X, np.polyval(cy, t - t0) - Y)
            tol = max(1.5, 0.6 * a.r) * (a.scale if same_ref else 1.0)
            if np.sqrt(np.mean(res ** 2)) <= tol:
                fit = (t0, cx, cy)
        rows = []
        gap = b.frame - a.frame
        for f in range(a.frame + 1, b.frame):
            s = (f - a.frame) / gap
            r = a.r + (b.r - a.r) * s
            if fit is not None:
                t0, cx, cy = fit
                u, v = float(np.polyval(cx, f - t0)), float(np.polyval(cy, f - t0))
            else:
                ua, va = (a.xr, a.yr) if same_ref else (a.x, a.y)
                ub, vb = (b.xr, b.yr) if same_ref else (b.x, b.y)
                u, v = ua + (ub - ua) * s, va + (vb - va) * s
            if same_ref and self.fi.ref_of(f) == a.ref:
                x, y = self.fi.to_image(f, [[u, v]])[0]
                xr, yr, ref = u, v, a.ref
            elif same_ref:
                continue
            else:
                x, y, xr, yr, ref = u, v, np.nan, np.nan, None
            score = min(a.score, b.score) * (0.6 if fit is not None else 0.4)
            rows.append((f, x, y, r, xr, yr, ref, INTERPOLATED, score))
        return rows

    # ---------------------------------------------------------------- main
    def track(self, detections: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
        cands = self.build_candidates(detections)
        interp_gap = max(1, int(round(self.cfg.interp_max_gap_s * self.fps)))
        by_scene: dict[int, list[Cand]] = defaultdict(list)
        for c in cands:
            by_scene[self.fi.scene_of(c.frame)].append(c)
        out_rows = []
        n_segments = 0
        for scene_id, _f0, _f1 in self.fi.scenes():
            path = self.best_path(by_scene.get(scene_id, []))
            segments: list[list[Cand]] = []
            for c, linked in path:
                if linked and segments:
                    segments[-1].append(c)
                else:
                    segments.append([c])
            for seg in segments:
                if len(seg) < self.cfg.min_tracklet_points:
                    continue
                sid = n_segments
                n_segments += 1
                for i, p in enumerate(seg):
                    if i > 0 and 1 < p.frame - seg[i - 1].frame <= interp_gap:
                        for row in self._fill_gap(seg[max(0, i - 4):i], seg[i:i + 4]):
                            out_rows.append((*row, sid, scene_id))
                    out_rows.append((p.frame, p.x, p.y, p.r, p.xr if p.ref is not None else np.nan,
                                     p.yr if p.ref is not None else np.nan, p.ref, DETECTED, p.score, sid, scene_id))
        df = pd.DataFrame(out_rows, columns=["frame", "x", "y", "r", "xr", "yr", "ref_id", "status", "score", "segment", "scene"])
        df = df.sort_values(["frame", "status"], kind="stable").drop_duplicates("frame", keep="first").reset_index(drop=True)
        df.insert(1, "time", df["frame"] / self.fps)
        n_frames = len(self.fi.frames)
        detected = int((df["status"] == DETECTED).sum()) if len(df) else 0
        quality = {
            "candidates": len(cands),
            "static_suppressed": self.n_static,
            "segments": n_segments,
            "frames": n_frames,
            "detected_frames": detected,
            "interpolated_frames": int((df["status"] == INTERPOLATED).sum()) if len(df) else 0,
            "detected_coverage": round(detected / max(1, n_frames), 4),
        }
        return df[BALL_TRACK_COLUMNS], quality
