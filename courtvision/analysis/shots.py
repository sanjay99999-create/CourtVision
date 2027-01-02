"""Shot attempts, release/shooter attribution and make/miss classification.

All shot geometry is computed in *rim-relative* coordinates: for every frame
the ball position is expressed relative to that frame's rim centre and
divided by the rim width,

    u = (ball_x - rim_x) / rim_w      (horizontal, rim widths)
    v = (ball_y - rim_y) / rim_w      (vertical, rim widths, positive = below)

Camera pan and zoom therefore cancel out without needing a court model.

A shot attempt requires the ball to come close to a rim after an arc whose
apex is above the rim. The release is the last frame before the apex where
the ball was in a player's reach (adapted from the legacy release engine).
Rim bounces of one shot are merged; a new player touch starts a new attempt.

Make/miss (adapted from make_miss_partB_v2's rim-cylinder logic) needs
positive evidence: the ball passing down through the rim cylinder (made) or
bouncing up/out or dropping outside it (missed). Otherwise the outcome is
``unknown``: a scene cut right after the rim approach, or a rim bounce
followed by a drop near the rim's centre line (a roll-in and a bounce out in
front of the rim look the same from one camera).
"""

from __future__ import annotations

import logging
import math
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import pandas as pd

from courtvision.analysis.court import CourtMapper, CourtStandard, classify_zone, zone_value
from courtvision.config import Config
from courtvision.entities import (
    CALIBRATED, CANDIDATE, CONFIRMED, DETECTED, ESTIMATED, INFERRED, MADE, MISSED, OBSERVED, PROBABLE,
    TEAM_A, TEAM_B, UNAVAILABLE, UNKNOWN, Shot, ShotLocation, VideoInfo,
)
from courtvision.frames import FrameIndex
from courtvision.geometry import behind_visible_point

log = logging.getLogger(__name__)


def _drop_rim_locked(pts: list[tuple], fps: float, tol: float = 0.08, min_span_s: float = 0.25,
                     min_run: int = 3) -> list[tuple]:
    """Remove points that stay fixed relative to the rim for ``min_span_s`` or longer.

    Something locked to the rim in rim-relative coordinates is part of the hoop
    (e.g. an orange rim edge detected as a ball) or other static clutter. A free
    ball cannot do that: even at the top of a rim bounce gravity moves it more
    than ``tol`` rim widths within a quarter of a second, so short slow
    stretches (the bounce apex, which is the key miss evidence) are kept.
    """
    if len(pts) < min_run:
        return pts
    span = max(2, int(round(min_span_s * fps)))
    locked = [False] * len(pts)
    i = 0
    while i < len(pts):
        j = i + 1
        while j < len(pts) and abs(pts[j][1] - pts[i][1]) <= tol and abs(pts[j][2] - pts[i][2]) <= tol:
            j += 1
        if j - i >= min_run and pts[j - 1][0] - pts[i][0] >= span:
            for k in range(i, j):
                locked[k] = True
        i = j
    return [p for p, bad in zip(pts, locked) if not bad]


@dataclass
class _Approach:
    hoop_id: int
    frame: int
    d_min: float
    first: int
    last: int


class ShotAnalyzer:
    def __init__(self, cfg: Config, info: VideoInfo, fi: FrameIndex, std: CourtStandard, mapper: CourtMapper | None):
        self.cfg = cfg
        self.sc = cfg.shots
        self.info = info
        self.fi = fi
        self.std = std
        self.mapper = mapper if mapper is not None and mapper.available else None

    # ------------------------------------------------------------- lookups
    def _prepare(self, ball: pd.DataFrame, hoops: pd.DataFrame, tracks: pd.DataFrame):
        self.ball = {int(r.frame): r for r in ball.itertuples(index=False)}
        self.ball_frames = np.array(sorted(self.ball))
        self.hoop_rows: dict[int, dict[int, tuple]] = defaultdict(dict)
        for r in hoops.itertuples(index=False):
            self.hoop_rows[int(r.hoop_id)][int(r.frame)] = (float(r.rim_x), float(r.rim_y), float(r.rim_w), r.status)
        self.hoop_frames = {h: np.array(sorted(rows)) for h, rows in self.hoop_rows.items()}
        self.players: dict[int, np.ndarray] = {}
        self.player_ids: dict[int, np.ndarray] = {}
        for f, g in tracks.groupby("frame"):
            self.players[int(f)] = g[["x1", "y1", "x2", "y2"]].to_numpy(float)
            self.player_ids[int(f)] = g["track_id"].to_numpy()

    def rim_at(self, hoop_id: int, frame: int, hold_s: float = 1.0):
        rows = self.hoop_rows.get(hoop_id)
        if not rows:
            return None
        if frame in rows:
            return rows[frame]
        fr = self.hoop_frames[hoop_id]
        k = np.searchsorted(fr, frame)
        best = None
        for j in (k - 1, k):
            if 0 <= j < len(fr) and abs(fr[j] - frame) <= hold_s * self.info.fps:
                if self.fi.scene_of(int(fr[j])) == self.fi.scene_of(frame):
                    if best is None or abs(fr[j] - frame) < abs(best - frame):
                        best = int(fr[j])
        return rows[best] if best is not None else None

    def rel(self, hoop_id: int, frame: int):
        b = self.ball.get(frame)
        rim = self.rim_at(hoop_id, frame)
        if b is None or rim is None or rim[2] <= 1:
            return None
        rx, ry, rw, _ = rim
        return (b.x - rx) / rw, (b.y - ry) / rw, b.status

    def frames_between(self, a: int, b: int) -> np.ndarray:
        lo, hi = np.searchsorted(self.ball_frames, a), np.searchsorted(self.ball_frames, b, side="right")
        return self.ball_frames[lo:hi]

    # ---------------------------------------------------------- approaches
    def _held(self, frame: int, x: float, y: float) -> bool:
        """Ball inside a player's body box (in hands at chest/waist level)."""
        boxes = self.players.get(frame)
        if boxes is None or len(boxes) == 0:
            return False
        w = boxes[:, 2] - boxes[:, 0]
        return bool(np.any((x >= boxes[:, 0] - 0.1 * w) & (x <= boxes[:, 2] + 0.1 * w)
                           & (y >= boxes[:, 1]) & (y <= boxes[:, 3])))

    def find_approaches(self) -> list[_Approach]:
        """Closest ball-to-rim moments. A run of near-rim frames is split when a
        player holds the ball in between (rebound then putback = two attempts)."""
        out = []
        gap_allow = max(1, int(round(0.2 * self.info.fps)))
        hold_frames = max(2, int(round(0.1 * self.info.fps)))
        for hid, rows in self.hoop_rows.items():
            frames = [f for f in sorted(rows) if f in self.ball]
            run: list[tuple[int, float]] = []
            held_streak = 0
            for f in frames:
                rim = rows[f]
                b = self.ball[f]
                held_streak = held_streak + 1 if self._held(f, b.x, b.y) else 0
                d = math.hypot(b.x - rim[0], b.y - rim[1]) / max(rim[2], 1.0)
                if d > self.sc.near_rim_widths or held_streak >= hold_frames:
                    if run and held_streak >= hold_frames:
                        out.append(self._close(hid, run))
                        run = []
                    continue
                if run and (f - run[-1][0] > gap_allow or self.fi.scene_of(f) != self.fi.scene_of(run[-1][0])):
                    out.append(self._close(hid, run))
                    run = []
                run.append((f, d))
            if run:
                out.append(self._close(hid, run))
        return sorted(out, key=lambda a: a.frame)

    @staticmethod
    def _close(hid, run) -> _Approach:
        f, d = min(run, key=lambda x: x[1])
        return _Approach(hid, f, d, run[0][0], run[-1][0])

    # ------------------------------------------------------------- release
    def _reach(self, frame: int, x: float, y: float, ball_r: float | None = None) -> tuple[int | None, float]:
        boxes = self.players.get(frame)
        if boxes is None or len(boxes) == 0:
            return None, math.inf
        w = boxes[:, 2] - boxes[:, 0]
        h = boxes[:, 3] - boxes[:, 1]
        k = self.sc.reach_body_heights
        inside = ((x >= boxes[:, 0] - 0.3 * w) & (x <= boxes[:, 2] + 0.3 * w)
                  & (y >= boxes[:, 1] - k * 0.65 * h) & (y <= boxes[:, 3]))
        if not inside.any():
            return None, math.inf
        cx = (boxes[:, 0] + boxes[:, 2]) / 2
        cy = boxes[:, 1] + 0.25 * h
        d = np.hypot(cx - x, cy - y) / np.maximum(h, 1)
        if ball_r is not None and ball_r > 0:
            # Depth consistency: a held ball's radius is ~6% of its holder's height.
            d = d + 0.35 * np.abs(np.log(ball_r / np.maximum(0.06 * h, 1e-3)))
        d = d + 0.15 * behind_visible_point(x, y, boxes, ball_r)
        d = np.where(inside, d, np.inf)
        j = int(np.argmin(d))
        return int(self.player_ids[frame][j]), float(d[j])

    def flight_start(self, hoop_id: int, apex: int, earliest: int) -> int | None:
        """Earliest frame consistent with one ballistic arc through the apex.

        In rim-relative coordinates a free flight is linear in u and quadratic
        in v. The fit is grown backward from the apex until a point no longer
        fits: that is where the ball left the shooter's hands.
        """
        pts = []
        for f in self.frames_between(earliest, apex + int(0.15 * self.info.fps)):
            r = self.rel(hoop_id, int(f))
            if r is not None and r[2] == DETECTED:
                pts.append((int(f), r[0], r[1]))
        if len(pts) < 4:
            return None
        ts = np.array([p[0] for p in pts], dtype=float)
        k = int(np.argmin(np.abs(ts - apex)))
        lo, hi = max(0, k - 3), min(len(pts), k + 3)
        b = self.ball.get(apex)
        rim = self.rim_at(hoop_id, apex)
        tol = 0.2 if b is None or rim is None else max(0.15, 0.6 * b.r / max(rim[2], 1.0))
        start = lo
        while lo > 0:
            cand = pts[lo - 1:hi]
            t = np.array([p[0] for p in cand], dtype=float)
            t0 = t.mean()
            u = np.array([p[1] for p in cand])
            v = np.array([p[2] for p in cand])
            cu = np.polyfit(t - t0, u, 1)
            cv = np.polyfit(t - t0, v, 2) if len(cand) >= 4 else np.polyfit(t - t0, v, 1)
            res = np.hypot(np.polyval(cu, t - t0) - u, np.polyval(cv, t - t0) - v)
            gap = pts[lo][0] - pts[lo - 1][0]
            if res[0] > 2.5 * tol or np.sqrt(np.mean(res ** 2)) > tol or gap > 0.25 * self.info.fps:
                break
            lo -= 1
            start = lo
        return pts[start][0]

    def find_release(self, apex: int, hoop_id: int):
        """(release_frame, shooter_track, reach distance) from the flight start
        and a majority vote of the ball holder just before it."""
        fps = self.info.fps
        earliest = apex - int(round(self.sc.release_search_s * fps))
        scene = self.fi.scene_of(apex)
        start = self.flight_start(hoop_id, apex, earliest)
        if start is None:
            return None, None, None
        votes: dict[int, list[float]] = defaultdict(list)
        window = [int(f) for f in self.frames_between(start - int(round(0.4 * fps)), start + 2)
                  if self.fi.scene_of(int(f)) == scene]
        radii = [self.ball[f].r for f in window if self.ball[f].status == DETECTED]
        ball_r = float(np.median(radii)) if radii else None
        for f in window:
            b = self.ball[f]
            tid, d = self._reach(f, b.x, b.y, ball_r)
            if tid is not None:
                votes[tid].append(d)
        if not votes:
            return start, None, None
        tid = max(votes, key=lambda t: (len(votes[t]), -min(votes[t])))
        return start, tid, float(min(votes[tid]))

    # ------------------------------------------------------------- outcome
    def classify_outcome(self, hoop_id: int, approach: _Approach) -> tuple[str, float, str, dict]:
        fps = self.info.fps
        scene = self.fi.scene_of(approach.frame)
        end = approach.frame + int(round(self.sc.outcome_window_s * fps))
        cut_frames = [f for f in range(approach.frame, min(end, self.fi.last) + 1) if self.fi.scene_of(f) != scene]
        if cut_frames and cut_frames[0] - approach.frame <= int(round(0.25 * fps)):
            return UNKNOWN, 0.05, "broadcast cut before the outcome was visible", {"cut_frame": cut_frames[0]}
        if cut_frames:
            end = cut_frames[0] - 1
        pts = []
        for f in self.frames_between(approach.frame - int(round(0.4 * fps)), end):
            r = self.rel(hoop_id, int(f))
            # Only the hoop neighbourhood carries make/miss evidence.
            if r is not None and abs(r[0]) <= 3.0 and -3.0 <= r[1] <= 8.0:
                pts.append((int(f), r[0], r[1], 1.0 if r[2] == DETECTED else 0.5))
        pts = _drop_rim_locked(pts, fps)
        after = [p for p in pts if p[0] > approach.frame]
        ev = {"points": len(pts), "points_after_rim": len(after)}
        if len(after) < self.sc.min_outcome_points:
            return UNKNOWN, 0.1, "too few ball observations after the rim approach", ev

        made = missed = 0.0
        # 1) Rim contact: once the ball centre is at rim height (up to ~0.6 rim
        #    widths above the plane, the ball radius), any clear rise is a bounce.
        #    A make never goes back up. Starting slightly before the approach
        #    frame is safe: the ball is still descending there.
        lead_in = approach.frame - max(1, int(round(0.1 * fps)))
        at_rim = [p for p in pts if p[0] >= lead_in and p[2] >= -0.6 and abs(p[1]) <= 1.6]
        bounce = None
        if at_rim:
            lowest = at_rim[0][2]
            for p in pts:
                if p[0] <= at_rim[0][0]:
                    continue
                if p[2] <= lowest - 0.3 and p[2] <= -0.1 and abs(p[1]) <= 3.0:
                    bounce = p
                    break
                if p[2] < 1.5:
                    lowest = max(lowest, p[2])
        if bounce is not None:
            later = [q for q in after if q[0] > bounce[0]]
            missed += 0.45 * bounce[3] + (0.15 if len(later) >= 2 else 0.0)
            ev["bounce_frame"] = bounce[0]
        before_bounce = [p for p in pts if bounce is None or p[0] < bounce[0]]

        # 2) Make cues, only from observations before any bounce and close in
        #    time to the rim moment. Even with net drag a make is ~1 rim width
        #    below the rim within 0.5 s; a bounce-and-drop miss needs longer.
        quick = approach.frame + int(round(0.5 * fps))
        above = [p for p in before_bounce if p[2] < 0 and abs(p[1]) <= 0.9 and p[0] <= approach.frame + 2]
        through = None
        if above:
            for p in before_bounce:
                if above[-1][0] < p[0] <= quick and 0.15 <= p[2] <= 1.4 and abs(p[1]) <= 0.45:
                    through = p
                    break
        entry = None
        lead = [p for p in before_bounce if p[0] <= approach.frame + 1][-3:]
        if (len(lead) >= 2 and all(abs(p[1]) <= 0.55 and -0.9 <= p[2] <= 0.35 for p in lead[-2:])
                and all(b[2] > a[2] for a, b in zip(lead, lead[1:]))):
            entry = lead[-1]
            ev["clean_entry_frame"] = entry[0]
        anchor = through or entry
        if through is not None:
            made += 0.5 * through[3]
            ev["through_frame"] = through[0]
        elif entry is not None:
            made += 0.3 * entry[3]
        if anchor is not None:
            below = [p for p in before_bounce if p[0] > anchor[0] and p[2] >= max(1.0, anchor[2] + 0.3) and abs(p[1]) <= 1.0]
            if below:
                made += 0.25 * max(p[3] for p in below)
                ev["continued_down"] = True
        elif bounce is None:
            # Emerged below the net: the ball reappears under the rim, centred and falling.
            horizon = approach.frame + int(round(1.0 * fps))
            under = [p for p in after if p[0] <= horizon and 1.0 <= p[2] <= 4.5 and abs(p[1]) <= 0.6]
            if len(under) >= 2 and under[-1][2] > under[0][2] + 0.2:
                made += 0.5 * min(under[0][3], under[1][3])
                anchor = under[0]
                ev["emerged_below_frame"] = under[0][0]
        if bounce is not None:
            # After a bounce, dropping back near the centre line could be a roll-in
            # or a bounce out in front of/behind the rim: genuinely ambiguous in 2-D.
            roll = [p for p in pts if p[0] > bounce[0] and 0.3 <= p[2] <= 2.5 and abs(p[1]) <= 0.6]
            if len(roll) >= 2:
                made += 0.4
                ev["possible_roll_in"] = True

        # 3) Other miss cues.
        side = [p for p in after if 1.3 <= abs(p[1]) <= 3.0 and -1.0 <= p[2] <= 1.5]
        if side:
            missed += 0.3 * max(p[3] for p in side)
            ev["deflected_out"] = True
        outside_drop = [p for p in after if p[2] > 0.5 and abs(p[1]) > 0.9]
        if outside_drop and anchor is None:
            missed += 0.35 * max(p[3] for p in outside_drop)
            ev["dropped_outside_cylinder"] = True
        if min((math.hypot(p[1], p[2]) for p in pts), default=9.0) > 1.0:
            missed += 0.2
            ev["never_reached_cylinder"] = True
        if anchor is not None and bounce is None:
            made += 0.1
        made, missed = min(made, 1.0), min(missed, 1.0)
        ev.update({"make_evidence": round(made, 3), "miss_evidence": round(missed, 3)})
        thr = self.sc.outcome_min_confidence
        if made >= thr and made >= missed + 0.25:
            return MADE, round(made, 3), "ball passed down through the rim cylinder", ev
        if missed >= thr and missed >= made + 0.25:
            reason = "ball bounced off the rim" if bounce is not None else "ball left the rim area without passing through"
            return MISSED, round(missed, 3), reason, ev
        return UNKNOWN, round(max(made, missed), 3), "conflicting or insufficient rim evidence", ev

    # ------------------------------------------------------------ location
    def locate(self, frame: int, track_id: int | None, hoop_id: int, tracks_by_id) -> ShotLocation:
        if track_id is None:
            return ShotLocation()
        rows = tracks_by_id.get(track_id)
        if rows is None or rows.empty:
            return ShotLocation()
        k = int(np.argmin(np.abs(rows["frame"].to_numpy() - frame)))
        r = rows.iloc[k]
        fx, fy = (r.x1 + r.x2) / 2.0, float(r.y2)
        loc = ShotLocation(image_x=round(float(fx), 1), image_y=round(fy, 1))
        f = int(r.frame)
        if self.mapper is not None and self.mapper.covers(f):
            cx, cy = self.mapper.to_court(f, [[fx, fy]])[0]
            rim = self.rim_at(hoop_id, f)
            basket = None
            if rim is not None:
                bx = self.mapper.to_court(f, [[rim[0], rim[1]]])[0][0]
                basket = 1 if bx >= 0 else 0
            zone, dist = classify_zone(self.std, float(cx), float(cy), basket)
            loc.court_x, loc.court_y = round(float(cx), 2), round(float(cy), 2)
            loc.distance_m, loc.zone, loc.source = round(dist, 2), zone, CALIBRATED
            return loc
        if self.cfg.court.estimate_without_calibration:
            rim = self.rim_at(hoop_id, f)
            if rim is not None:
                rx, ry, rw, _ = rim
                m_per_px = self.cfg.hoop.rim_width_m / max(rw, 1.0)
                floor_y = ry + self.std.rim_height / m_per_px * 0.9
                lateral = (fx - rx) * m_per_px
                depth = (fy - floor_y) * m_per_px / 0.42
                dist = math.hypot(lateral, depth)
                loc.distance_m = round(dist, 1)
                loc.source = ESTIMATED
                if dist < 1.6:
                    loc.zone = "restricted_area"
                elif dist < 4.0:
                    loc.zone = "paint"
                elif dist < self.std.three_radius - 1.2:
                    loc.zone = "mid_range"
                elif dist > self.std.three_radius + 1.2:
                    loc.zone = "corner_three" if abs(lateral) > self.std.corner_three_dist - 0.5 else "above_break_three"
        return loc

    def last_hold_end(self, frame: int, earliest: int) -> int | None:
        """Most recent frame before ``frame`` where the ball was held (inside a
        player's box for several consecutive frames)."""
        need = max(2, int(round(0.1 * self.info.fps)))
        streak = 0
        for f in reversed(self.frames_between(earliest, frame - 1)):
            b = self.ball[int(f)]
            if self._held(int(f), b.x, b.y):
                streak += 1
                if streak >= need:
                    return int(f) + need - 1
            else:
                streak = 0
        return None

    # ---------------------------------------------------------------- main
    def analyze(self, ball: pd.DataFrame, hoops: pd.DataFrame, tracks: pd.DataFrame, resolver) -> list[Shot]:
        if ball.empty or hoops.empty:
            log.warning("Shot detection skipped: %s", "no ball path" if ball.empty else "no hoop track")
            return []
        self._prepare(ball, hoops, tracks)
        fps = self.info.fps
        tracks_by_id = {int(t): g for t, g in tracks.groupby("track_id")} if len(tracks) else {}
        raw = []
        for ap in self.find_approaches():
            scene = self.fi.scene_of(ap.frame)
            w0 = ap.frame - int(round(self.sc.max_flight_s * fps))
            hold_end = self.last_hold_end(ap.frame, w0)
            if hold_end is not None:
                w0 = max(w0, hold_end - 2)
            window = [f for f in self.frames_between(w0, ap.frame) if self.fi.scene_of(f) == scene]
            rel = [(int(f), *self.rel(ap.hoop_id, int(f))) for f in window if self.rel(ap.hoop_id, int(f)) is not None]
            if len(rel) < 2:
                continue
            apex = min(rel, key=lambda p: p[2])
            before = [p for p in rel if p[0] <= apex[0]]
            rise = max(p[2] for p in before) - apex[2]
            release_f, shooter, reach_d = self.find_release(apex[0], ap.hoop_id)
            flight_start = release_f if release_f is not None else max(before, key=lambda p: p[2])[0]
            flight = [p for p in rel if flight_start <= p[0] <= ap.frame]
            detected_pts = sum(1 for p in flight if p[3] == DETECTED)
            raw.append({"ap": ap, "apex": apex, "rise": rise, "release": release_f, "shooter": shooter,
                        "reach_d": reach_d, "detected": detected_pts, "flight_start": flight_start})
        merged = []
        for item in raw:
            prev = merged[-1] if merged else None
            if (prev is not None and prev["ap"].hoop_id == item["ap"].hoop_id
                    and item["ap"].frame - prev["ap"].frame <= self.sc.dedup_s * fps * 1.5
                    and not (item["release"] is not None and item["release"] > prev["ap"].last)):
                continue                   # rim bounce of the same attempt
            merged.append(item)

        shots: list[Shot] = []
        for item in merged:
            ap, apex = item["ap"], item["apex"]
            above = apex[2] <= -self.sc.above_rim_widths
            arc = item["rise"] >= 0.8
            enough = item["detected"] >= self.sc.min_flight_points
            if above and arc and enough:
                status, conf = CONFIRMED, 0.9
            elif above and (arc or enough):
                status, conf = PROBABLE, 0.65
            else:
                status, conf = CANDIDATE, 0.3
            if item["release"] is None and status == CONFIRMED:
                conf = 0.8
            outcome, oconf, reason, oev = self.classify_outcome(ap.hoop_id, ap)
            shooter = item["shooter"]
            rel_frame = item["release"] if item["release"] is not None else item["flight_start"]
            team = resolver.team_at(shooter, rel_frame) if shooter is not None else None
            team_source = OBSERVED if team in (TEAM_A, TEAM_B) else UNKNOWN
            if team not in (TEAM_A, TEAM_B):
                team = None
            loc = self.locate(rel_frame, shooter, ap.hoop_id, tracks_by_id)
            value, value_source = None, UNAVAILABLE
            if loc.zone is not None and loc.source == CALIBRATED:
                value, value_source = zone_value(loc.zone), CALIBRATED
            elif loc.zone is not None and loc.source == ESTIMATED:
                value, value_source = zone_value(loc.zone), ESTIMATED
            shot = Shot(
                shot_id=len(shots) + 1, rim_frame=ap.frame, rim_time=round(ap.frame / fps, 3), status=status,
                confidence=conf, release_frame=item["release"],
                release_time=round(item["release"] / fps, 3) if item["release"] is not None else None,
                apex_frame=apex[0], hoop_id=ap.hoop_id, shooter_track=shooter, shooter_team=team,
                team_source=team_source, outcome=outcome, outcome_confidence=oconf, outcome_reason=reason,
                location=loc, value=value, value_source=value_source,
                evidence={"approach_distance_rim_widths": round(ap.d_min, 2), "apex_height_rim_widths": round(-apex[2], 2),
                          "rise_rim_widths": round(item["rise"], 2), "detected_flight_points": item["detected"],
                          "release_found": item["release"] is not None,
                          "shooter_reach_body_heights": None if item["reach_d"] is None else round(item["reach_d"], 2),
                          **oev},
            )
            shots.append(shot)
        self._infer_teams(shots)
        return shots

    def _infer_teams(self, shots: list[Shot]) -> None:
        """Attribute unknown-team shots from the team that attacks that hoop nearby in time."""
        known = [s for s in shots if s.shooter_team in (TEAM_A, TEAM_B) and s.counted]
        window = 600.0  # seconds
        for s in shots:
            if s.shooter_team is not None:
                continue
            near = [k.shooter_team for k in known if k.hoop_id == s.hoop_id and abs(k.rim_time - s.rim_time) <= window]
            if len(near) >= 2:
                best = max(set(near), key=near.count)
                if near.count(best) / len(near) >= 0.75:
                    s.shooter_team = best
                    s.team_source = INFERRED
