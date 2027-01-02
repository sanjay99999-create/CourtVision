"""Hoop localisation over time.

With camera registration, hoops are static in each camera's reference image:
all hoop detections are mapped into reference coordinates, clustered, and
every cluster supported by enough detections is projected back into each
frame. This makes a sparse or intermittent hoop detector usable for every
frame. Frames without registration fall back to a confirmed per-frame
tracker that bridges short gaps (flagged).

Manual seeds (one hoop box in one frame, for footage without a hoop model)
are found again across the video by matching sampled frames directly against
the seed frame (``match_seed_views``). Each frame then takes the hoop from
the nearest such observation through the short-range registration between
the two frames. This stays accurate when the camera pans so far that a
single reference image becomes ill-conditioned (a court seen from mid-court,
basket to basket), where long registration chains drift.

Backboard/hoop pairing (ported from full_video_analyzer/hoop_detection.py)
adds weight to hoop detections that sit below a detected backboard.
"""

from __future__ import annotations

import logging
import math

import numpy as np
import pandas as pd

from courtvision.config import HoopConfig
from courtvision.entities import BACKBOARD, HOOP, VideoInfo
from courtvision.frames import FrameIndex
from courtvision.geometry import apply_homography

log = logging.getLogger(__name__)

HOOP_TRACK_COLUMNS = ["frame", "hoop_id", "x1", "y1", "x2", "y2", "rim_x", "rim_y", "rim_w",
                      "rim_xr", "rim_yr", "rim_wr", "ref_id", "status", "conf"]


def rim_geometry(box) -> tuple[float, float, float]:
    """(rim centre x, rim plane y, rim width) for a hoop box (rim or rim+net).

    The rim is an ellipse whose half-height is at most ~0.15 x its width for
    elevated cameras (less when seen edge-on), so the rim plane lies that far
    below the top of the box.
    """
    x1, y1, x2, y2 = box[:4]
    w, h = x2 - x1, y2 - y1
    return (x1 + x2) / 2.0, y1 + min(0.5 * h, 0.15 * w), w


def paired_with_backboard(hoop_box, boards: np.ndarray) -> bool:
    if boards is None or len(boards) == 0:
        return False
    hx1, hy1, hx2, hy2 = hoop_box
    hcx, hcy = (hx1 + hx2) / 2, (hy1 + hy2) / 2
    hw = hx2 - hx1
    for bx1, by1, bx2, by2 in boards:
        bw, bh = bx2 - bx1, by2 - by1
        if bw <= 0 or bh <= 0:
            continue
        dx = abs((bx1 + bx2) / 2 - hcx) / bw
        dy = (hcy - by1) / bh
        ratio = hw / bw
        if dx <= 1.2 and 0.35 <= dy <= 1.6 and 0.15 <= ratio <= 1.5:
            return True
    return False


SEED_MATCH_COLUMNS = ["frame", "seed", "hoop", "x1", "y1", "x2", "y2", "rim_x", "rim_y", "rim_w", "inliers"]


def _hoop_points(box) -> np.ndarray:
    """Rim centre, rim ends and box corners: mapped as points, never as a box."""
    x1, y1, x2, y2 = map(float, box[:4])
    rx, ry, rw = rim_geometry((x1, y1, x2, y2))
    return np.array([[rx, ry], [rx - rw / 2, ry], [rx + rw / 2, ry], [x1, y1], [x2, y1], [x2, y2], [x1, y2]])


def _from_points(p: np.ndarray) -> tuple[float, ...]:
    c = p[3:]
    return (float(c[:, 0].min()), float(c[:, 1].min()), float(c[:, 0].max()), float(c[:, 1].max()),
            float(p[0, 0]), float(p[0, 1]), float(np.linalg.norm(p[2] - p[1])))


def match_seed_views(info: VideoInfo, seeds: list[dict], person_boxes: dict[int, np.ndarray], cam_cfg,
                     overlay: np.ndarray | None, step: int, min_inliers: int, min_width: float,
                     progress=None) -> pd.DataFrame:
    """Find each manual hoop seed again in frames sampled every ``step`` frames.

    Every sampled frame is matched directly against each seed frame (one
    local homography for two views of the same part of the gym), so the
    result does not depend on long registration chains, which drift when
    the camera pans far from its reference view. Seeds that turn up at the
    same place in a frame are the same hoop and are merged.
    """
    from courtvision.analysis.camera import CameraRegistrar
    from courtvision.video import FrameReader, read_frames

    reg = CameraRegistrar(cam_cfg, info.width, info.height, overlay)
    seed_frames = [int(s["frame"]) for s in seeds]
    images = read_frames(info.path, seed_frames)
    seed_feats, base, rows = [], [], []
    for i, s in enumerate(seeds):
        img = images.get(seed_frames[i])
        seed_feats.append(reg._features(img, person_boxes.get(seed_frames[i], [])) if img is not None else None)
        base.append(_hoop_points(s["box"]))
        rows.append((seed_frames[i], i, *_from_points(base[i]), 10 ** 6))
    W, H = info.width, info.height
    total = (info.end_frame or info.frame_count) - info.start_frame
    for idx, frame in FrameReader(info):
        rel = idx - info.start_frame
        if rel % step and idx not in seed_frames:
            continue
        feats = reg._features(frame, person_boxes.get(idx, []))
        if feats is None:
            continue
        for i, sf in enumerate(seed_feats):
            if sf is None or idx == seed_frames[i]:
                continue
            Hm, n_in, _, inl = reg.match_inliers(*sf, *feats, max_scale=cam_cfg.link_max_scale)
            # A view match must rest on a real part of the scene, not one repeated
            # pattern (gyms repeat logos and banners at both ends), and the hoop
            # must lie near the matched structure, not be extrapolated far from it.
            if Hm is None or n_in < min_inliers or not reg.spread_ok(inl):
                continue
            vals = _from_points(apply_homography(reg._to_full(Hm), base[i]))
            rx, ry, rw = vals[4:]
            lo, hi = inl.min(axis=0) / reg.scale, inl.max(axis=0) / reg.scale
            margin = 0.2 * W
            near = lo[0] - margin <= rx <= hi[0] + margin and lo[1] - margin <= ry <= hi[1] + margin
            if near and rw >= min_width and -0.05 * W <= rx <= 1.05 * W and -0.05 * H <= ry <= 1.05 * H:
                rows.append((idx, i, *vals, n_in))
        if progress is not None and rel % (step * 40) == 0:
            progress(rel + 1, total, "matching hoop seeds")
    df = pd.DataFrame(rows, columns=[c for c in SEED_MATCH_COLUMNS if c != "hoop"])
    parent = list(range(len(seeds)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for _, g in df.groupby("frame"):
        if g["seed"].nunique() < 2:
            continue
        recs = g.to_dict("records")
        for a in range(len(recs)):
            for b in range(a + 1, len(recs)):
                ra, rb = recs[a], recs[b]
                if math.hypot(ra["rim_x"] - rb["rim_x"], ra["rim_y"] - rb["rim_y"]) <= max(ra["rim_w"], rb["rim_w"]):
                    parent[root(int(ra["seed"]))] = root(int(rb["seed"]))
    df.insert(2, "hoop", df["seed"].map(lambda s: root(int(s))))
    return df


class HoopTracker:
    def __init__(self, cfg: HoopConfig, info: VideoInfo, frames: FrameIndex):
        self.cfg = cfg
        self.info = info
        self.fi = frames

    def _observations(self, detections: pd.DataFrame) -> pd.DataFrame:
        hoops = detections[detections["label"] == HOOP]
        boards = {int(f): g[["x1", "y1", "x2", "y2"]].to_numpy(float)
                  for f, g in detections[detections["label"] == BACKBOARD].groupby("frame")}
        rows = []
        for f, x1, y1, x2, y2, conf in hoops[["frame", "x1", "y1", "x2", "y2", "conf"]].itertuples(index=False):
            f = int(f)
            box = (x1, y1, x2, y2)
            if x2 - x1 < self.cfg.min_hoop_width_px:
                continue
            paired = paired_with_backboard(box, boards.get(f))
            rows.append((f, x1, y1, x2, y2, float(conf), paired, 1.5 if paired else 1.0))
        for seed in self.cfg.seeds:
            x1, y1, x2, y2 = map(float, seed["box"])
            rows.append((int(seed["frame"]), x1, y1, x2, y2, 1.0, True, 25.0))
        return pd.DataFrame(rows, columns=["frame", "x1", "y1", "x2", "y2", "conf", "paired", "weight"])

    # --------------------------------------------------------- registered
    def _clusters(self, obs: pd.DataFrame) -> dict[int, list[dict]]:
        per_ref: dict[int, list] = {}
        for o in obs.itertuples(index=False):
            ref = self.fi.ref_of(o.frame)
            if ref is None:
                continue
            H = self.fi.H[o.frame]
            box = (o.x1, o.y1, o.x2, o.y2)
            rx, ry, rw = rim_geometry(box)
            # Map rim centre, rim ends and box corners as points (no bounding-box inflation).
            pts = apply_homography(H, [[rx, ry], [rx - rw / 2, ry], [rx + rw / 2, ry],
                                       [o.x1, o.y1], [o.x2, o.y1], [o.x2, o.y2], [o.x1, o.y2]])
            per_ref.setdefault(ref, []).append({"frame": o.frame, "pts": pts, "x": pts[0, 0], "y": pts[0, 1],
                                                "w": float(np.linalg.norm(pts[2] - pts[1])),
                                                "conf": o.conf, "weight": o.weight})
        result: dict[int, list[dict]] = {}
        for ref, items in per_ref.items():
            items.sort(key=lambda d: -d["weight"] * d["conf"])
            clusters: list[dict] = []
            for it in items:
                best, best_d = None, math.inf
                for c in clusters:
                    d = math.hypot(it["x"] - c["x"], it["y"] - c["y"])
                    if d <= self.cfg.cluster_radius_rim * max(c["w"], it["w"]) and d < best_d:
                        best, best_d = c, d
                if best is None:
                    clusters.append({"x": it["x"], "y": it["y"], "w": it["w"], "members": [it]})
                else:
                    best["members"].append(it)
                    ms = best["members"]
                    best["x"] = float(np.median([m["x"] for m in ms]))
                    best["y"] = float(np.median([m["y"] for m in ms]))
                    best["w"] = float(np.median([m["w"] for m in ms]))
            kept = []
            for c in clusters:
                frames = {m["frame"] for m in c["members"]}
                seeded = any(m["weight"] >= 25 for m in c["members"])
                support = sum(m["weight"] * m["conf"] for m in c["members"])
                if len(frames) >= self.cfg.min_cluster_detections or seeded:
                    members = [m for m in c["members"] if m["weight"] >= 25] if seeded else c["members"]
                    c["pts"] = np.median(np.stack([m["pts"] for m in members]), axis=0)
                    c["support"] = support
                    c["n_frames"] = len(frames)
                    c["seeded"] = seeded
                    kept.append(c)
            kept.sort(key=lambda c: -c["support"])
            final: list[dict] = []
            for c in kept:
                if all(math.hypot(c["x"] - k["x"], c["y"] - k["y"]) > 6 * max(c["w"], k["w"]) for k in final):
                    final.append(c)
                if len(final) >= self.cfg.max_hoops:
                    break
            result[ref] = final
        return result

    def track(self, detections: pd.DataFrame, seed_matches: pd.DataFrame | None = None) -> tuple[pd.DataFrame, dict]:
        if seed_matches is not None and len(seed_matches):
            rows = self._seeded(seed_matches)
            df = pd.DataFrame(rows, columns=HOOP_TRACK_COLUMNS).sort_values(["frame", "hoop_id"]).reset_index(drop=True)
            on = df[df["status"] != "offscreen"] if len(df) else df
            summary = {
                "mode": "manual seeds found by image matching (model hoop detections not used)",
                "seed_views_matched": int(len(seed_matches)),
                "hoops": {int(h): {"frames_matched": int(len(g)), "seeds": sorted(int(s) for s in g["seed"].unique())}
                          for h, g in seed_matches.groupby("hoop")},
                "frames_with_hoop": int(on["frame"].nunique()) if len(on) else 0,
                "frames_total": int(len(self.fi.frames)),
            }
            return df, summary
        obs = self._observations(detections)
        clusters = self._clusters(obs) if len(obs) else {}
        obs_by_frame = {int(f): g for f, g in obs.groupby("frame")} if len(obs) else {}
        rows = []
        hoop_ids: dict[tuple[int, int], int] = {}
        for ref, cs in sorted(clusters.items()):
            for k, _ in enumerate(cs):
                hoop_ids[(ref, k)] = len(hoop_ids)
        W, Hh = self.info.width, self.info.height
        for f in self.fi.frames:
            f = int(f)
            ref = self.fi.ref_of(f)
            if ref is None or ref not in clusters:
                continue
            Hinv = self.fi.H_inv(f)
            fobs = obs_by_frame.get(f)
            for k, c in enumerate(clusters[ref]):
                p = apply_homography(Hinv, c["pts"])
                rx, ry = p[0]
                rw = float(np.linalg.norm(p[2] - p[1]))
                corners = p[3:]
                box = np.array([corners[:, 0].min(), corners[:, 1].min(), corners[:, 0].max(), corners[:, 1].max()])
                if not (-0.6 * W <= rx <= 1.6 * W and -0.6 * Hh <= ry <= 1.6 * Hh):
                    continue
                onscreen = -0.02 * W <= rx <= 1.02 * W and -0.02 * Hh <= ry <= 1.02 * Hh
                status, conf = ("projected" if onscreen else "offscreen"), min(1.0, 0.5 + 0.05 * c["n_frames"])
                if fobs is not None:
                    d = np.hypot((fobs["x1"] + fobs["x2"]) / 2 - (box[0] + box[2]) / 2,
                                 (fobs["y1"] + fobs["y2"]) / 2 - (box[1] + box[3]) / 2)
                    j = int(np.argmin(d.to_numpy()))
                    if d.iloc[j] <= 0.6 * max(rw, 1.0):
                        status, conf = "detected", float(fobs.iloc[j].conf)
                rows.append((f, hoop_ids[(ref, k)], *box, rx, ry, rw, c["x"], c["y"], c["w"], ref, status, conf))
        covered = {r[0] for r in rows}
        rows += self._temporal(obs, covered)
        df = pd.DataFrame(rows, columns=HOOP_TRACK_COLUMNS).sort_values(["frame", "hoop_id"]).reset_index(drop=True)
        summary = {
            "observations": int(len(obs)),
            "hoops_in_reference_space": {int(r): [{"rim_x": round(c["x"], 1), "rim_y": round(c["y"], 1),
                                                   "rim_w": round(c["w"], 1), "frames": c["n_frames"],
                                                   "seeded": c["seeded"]} for c in cs]
                                         for r, cs in clusters.items()},
            "frames_with_hoop": int(df.loc[df["status"] != "offscreen", "frame"].nunique()) if len(df) else 0,
            "frames_total": int(len(self.fi.frames)),
        }
        return df, summary

    # ------------------------------------------------------------ seeded
    def _seeded(self, matches: pd.DataFrame) -> list[tuple]:
        """Hoops from seed-view matches: each frame takes the nearest
        observation in time and maps it with the short-range registration
        between the two frames (drift-free over a few seconds)."""
        fps = self.info.fps
        max_gap = max(1, int(round(self.cfg.seed_max_gap_s * fps)))
        W, Hh = self.info.width, self.info.height
        frames = np.array(sorted(int(f) for f in self.fi.frames))
        best = matches.sort_values(["frame", "inliers"], ascending=[True, False]).drop_duplicates(["frame", "hoop"])
        rows = []
        for hid, g in best.groupby("hoop"):
            of = g["frame"].to_numpy(int)
            pts = [np.array([[r.rim_x, r.rim_y], [r.rim_x - r.rim_w / 2, r.rim_y], [r.rim_x + r.rim_w / 2, r.rim_y],
                             [r.x1, r.y1], [r.x2, r.y1], [r.x2, r.y2], [r.x1, r.y2]], dtype=float)
                   for r in g.itertuples(index=False)]
            keep = self._consistent(of, pts, g["inliers"].to_numpy(), max_gap)
            of, pts = of[keep], [p for p, k in zip(pts, keep) if k]
            for f in frames:
                k = int(np.searchsorted(of, f))
                cands = sorted((j for j in (k - 1, k) if 0 <= j < len(of) and abs(int(of[j]) - f) <= max_gap
                                and self.fi.scene_of(int(of[j])) == self.fi.scene_of(int(f))),
                               key=lambda j: abs(int(of[j]) - f))
                p, status = None, "projected"
                for j in cands:
                    if int(of[j]) == f:
                        p, status = pts[j], "matched"
                        break
                    A = self.fi.image_motion(int(of[j]), int(f))
                    if A is not None:
                        p = apply_homography(A, pts[j])
                        break
                if p is None and len(cands) == 2:
                    a, b = sorted(cands, key=lambda j: int(of[j]))
                    t = (f - of[a]) / max(1, of[b] - of[a])
                    p, status = pts[a] + (pts[b] - pts[a]) * t, "interpolated"
                if p is None:
                    continue
                x1, y1, x2, y2, rx, ry, rw = _from_points(p)
                if not (-0.6 * W <= rx <= 1.6 * W and -0.6 * Hh <= ry <= 1.6 * Hh):
                    continue
                if not (-0.02 * W <= rx <= 1.02 * W and -0.02 * Hh <= ry <= 1.02 * Hh):
                    status = "offscreen"
                conf = {"matched": 1.0, "projected": 0.8}.get(status, 0.6)
                ref = self.fi.ref_of(int(f))
                rows.append((int(f), int(hid), x1, y1, x2, y2, rx, ry, rw, np.nan, np.nan, np.nan,
                             -1 if ref is None else int(ref), status, conf))
        return rows

    def _consistent(self, of: np.ndarray, pts: list[np.ndarray], inliers: np.ndarray, max_gap: int) -> np.ndarray:
        """Drop a seed-view match that both neighbouring matches contradict (> 2 rim widths)."""
        keep = np.ones(len(of), dtype=bool)
        for j in range(len(of)):
            if inliers[j] >= 10 ** 6:           # the seed itself
                continue
            votes = bad = 0
            for n in (j - 1, j + 1):
                if not (0 <= n < len(of)) or abs(int(of[n]) - int(of[j])) > max_gap:
                    continue
                A = self.fi.image_motion(int(of[n]), int(of[j]))
                if A is None:
                    continue
                q = apply_homography(A, pts[n][:3])
                votes += 1
                tol = 2.0 * max(float(np.linalg.norm(pts[j][2] - pts[j][1])), float(np.linalg.norm(q[2] - q[1])), 1.0)
                if math.hypot(q[0, 0] - pts[j][0, 0], q[0, 1] - pts[j][0, 1]) > tol:
                    bad += 1
            if votes == 2 and bad == 2:
                keep[j] = False
        return keep

    # ------------------------------------------------------- unregistered
    def _temporal(self, obs: pd.DataFrame, covered: set[int]) -> list[tuple]:
        """Confirmed per-frame hoop track for frames without registration."""
        if obs is None or len(obs) == 0:
            return []
        max_gap = max(1, int(round(self.cfg.max_missed_s * self.info.fps)))
        cand = obs[~obs["frame"].isin(covered) & obs["frame"].isin(set(int(f) for f in self.fi.frames))]
        if cand.empty:
            return []
        best = cand.sort_values(["frame", "weight", "conf"], ascending=[True, False, False]).drop_duplicates("frame")
        rows = []
        hid = 1000
        run: list = []

        def flush(run_items):
            nonlocal hid
            if len(run_items) < self.cfg.confirm_frames:
                return
            for a, b in zip(run_items, run_items[1:] + [None]):
                rows.append(self._row(a.frame, hid, (a.x1, a.y1, a.x2, a.y2), "detected", a.conf))
                if b is None:
                    continue
                for f in range(a.frame + 1, b.frame):
                    if f in covered or self.fi.scene_of(f) != self.fi.scene_of(a.frame):
                        continue
                    s = (f - a.frame) / (b.frame - a.frame)
                    box = [a.x1 + (b.x1 - a.x1) * s, a.y1 + (b.y1 - a.y1) * s, a.x2 + (b.x2 - a.x2) * s, a.y2 + (b.y2 - a.y2) * s]
                    rows.append(self._row(f, hid, box, "interpolated", min(a.conf, b.conf)))
            hid += 1

        for o in best.itertuples(index=False):
            if run:
                p = run[-1]
                w = max(p.x2 - p.x1, 1.0)
                same = (o.frame - p.frame <= max_gap and self.fi.scene_of(o.frame) == self.fi.scene_of(p.frame)
                        and math.hypot((o.x1 + o.x2 - p.x1 - p.x2) / 2, (o.y1 + o.y2 - p.y1 - p.y2) / 2) <= 1.5 * w
                        + 0.01 * self.info.width * (o.frame - p.frame))
                if not same:
                    flush(run)
                    run = []
            run.append(o)
        flush(run)
        return rows

    def _row(self, f, hid, box, status, conf):
        rx, ry, rw = rim_geometry(box)
        return (int(f), hid, *map(float, box), rx, ry, rw, np.nan, np.nan, np.nan, -1, status, float(conf))
