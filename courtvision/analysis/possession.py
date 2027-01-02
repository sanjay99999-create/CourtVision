"""Ball possession, rebounds and second-chance points.

* Holder: in every frame where the ball path exists and the ball is not in a
  shot flight, the player whose box (slightly expanded) contains the ball is
  the holder. Holder labels are smoothed and runs shorter than
  ``min_hold_s`` are dropped.
* Team possession: consecutive holder runs of the same team are merged; a
  run by the other team changes possession. Runs of unknown/other-team
  holders do not change possession.
* Rebound: after a *missed* shot only, the first player to hold the ball (or
  to release a new shot) within ``rebound_window_s`` is the rebounder.
  Offensive when the rebounder's team is the shooter's team.
* Second-chance points: made shots by a team after its offensive rebound and
  before the opponent regains possession.
"""

from __future__ import annotations

import math
from collections import Counter

import numpy as np
import pandas as pd

from courtvision.analysis.court import CourtMapper, CourtStandard, classify_zone
from courtvision.config import Config
from courtvision.entities import (
    CALIBRATED, ESTIMATED, MADE, MISSED, TEAM_A, TEAM_B, UNKNOWN, PossessionSegment, Rebound, Shot, ShotLocation,
    VideoInfo,
)
from courtvision.frames import FrameIndex
from courtvision.geometry import behind_visible_point


def ball_holders(ball: pd.DataFrame, tracks: pd.DataFrame, shots: list[Shot], cfg: Config, info: VideoInfo) -> pd.DataFrame:
    """Per-frame holder track id (after smoothing). Columns: frame, holder, dist."""
    if ball.empty or tracks.empty:
        return pd.DataFrame(columns=["frame", "holder", "dist"])
    fps = info.fps
    in_flight = set()
    for s in shots:
        if not s.counted:
            continue
        start = s.release_frame if s.release_frame is not None else (s.apex_frame or s.rim_frame) - int(0.5 * fps)
        in_flight.update(range(start + 1, s.rim_frame + int(0.2 * fps) + 1))
    boxes_by_frame = {int(f): (g[["x1", "y1", "x2", "y2"]].to_numpy(float), g["track_id"].to_numpy())
                      for f, g in tracks.groupby("frame")}
    rows = []
    for r in ball.itertuples(index=False):
        f = int(r.frame)
        if f in in_flight or f not in boxes_by_frame:
            continue
        boxes, ids = boxes_by_frame[f]
        w = boxes[:, 2] - boxes[:, 0]
        h = np.maximum(boxes[:, 3] - boxes[:, 1], 1.0)
        cx = (boxes[:, 0] + boxes[:, 2]) / 2
        dx = np.maximum(0.0, np.abs(r.x - cx) - 0.5 * w) / h
        dy = np.maximum(0.0, boxes[:, 1] - r.y) / h + np.maximum(0.0, r.y - boxes[:, 3]) / h
        d = dx + dy + 0.05 * np.abs(r.x - cx) / h
        # Rank by geometry plus depth consistency (ball radius ~6% of holder height)
        # and occlusion order (a visible ball over a front body is not held behind it).
        rank = d + (0.35 * np.abs(np.log(max(r.r, 0.5) / np.maximum(0.06 * h, 1e-3))) if r.r > 0 else 0.0)
        rank = rank + 0.15 * behind_visible_point(r.x, r.y, boxes, r.r if r.r > 0 else None)
        j = int(np.argmin(rank))
        if d[j] <= cfg.possession.reach_body_heights * 0.45:
            rows.append((f, int(ids[j]), float(d[j])))
    raw = pd.DataFrame(rows, columns=["frame", "holder", "dist"])
    if raw.empty:
        return raw
    # Mode filter over a centred window, then drop short runs.
    half = max(1, int(round(cfg.possession.smooth_s * fps / 2)))
    frames = raw["frame"].to_numpy()
    holders = raw["holder"].to_numpy()
    smooth = holders.copy()
    for i in range(len(frames)):
        lo = np.searchsorted(frames, frames[i] - half)
        hi = np.searchsorted(frames, frames[i] + half, side="right")
        smooth[i] = Counter(holders[lo:hi].tolist()).most_common(1)[0][0]
    raw["holder"] = smooth
    min_len = max(1, int(round(cfg.possession.min_hold_s * fps)))
    keep = np.ones(len(raw), dtype=bool)
    start = 0
    for i in range(1, len(raw) + 1):
        if i == len(raw) or smooth[i] != smooth[start] or frames[i] - frames[i - 1] > half:
            if frames[i - 1] - frames[start] + 1 < min_len:
                keep[start:i] = False
            start = i
    return raw[keep].reset_index(drop=True)


def holder_runs(holders: pd.DataFrame, fps: float) -> list[tuple[int, int, int]]:
    """(track_id, first_frame, last_frame) runs of the same holder."""
    runs = []
    if holders.empty:
        return runs
    gap = max(1, int(round(0.25 * fps)))
    cur = None
    for f, h in holders[["frame", "holder"]].itertuples(index=False):
        if cur is not None and cur[0] == h and f - cur[2] <= gap:
            cur = (cur[0], cur[1], f)
        else:
            if cur is not None:
                runs.append(cur)
            cur = (int(h), int(f), int(f))
    if cur is not None:
        runs.append(cur)
    return runs


def possession_segments(runs, team_at, fps: float) -> list[PossessionSegment]:
    segs: list[PossessionSegment] = []
    for tid, f0, f1 in runs:
        team = team_at(tid, (f0 + f1) // 2)
        if team not in (TEAM_A, TEAM_B):
            continue
        if segs and segs[-1].team == team:
            segs[-1].end_frame = f1
            segs[-1].end_time = round(f1 / fps, 3)
            if tid not in segs[-1].holder_tracks:
                segs[-1].holder_tracks.append(tid)
        else:
            segs.append(PossessionSegment(team, f0, f1, round(f0 / fps, 3), round(f1 / fps, 3), [tid]))
    return segs


def _foot(tracks_by_id, tid, frame):
    rows = tracks_by_id.get(tid)
    if rows is None or rows.empty:
        return None
    k = int(np.argmin(np.abs(rows["frame"].to_numpy() - frame)))
    r = rows.iloc[k]
    return int(r.frame), (r.x1 + r.x2) / 2.0, float(r.y2)


def detect_rebounds(shots: list[Shot], runs, team_at, tracks: pd.DataFrame, cfg: Config, info: VideoInfo,
                    fi: FrameIndex, std: CourtStandard, mapper: CourtMapper | None, rim_at) -> tuple[list[Rebound], int]:
    fps = info.fps
    tracks_by_id = {int(t): g for t, g in tracks.groupby("track_id")} if len(tracks) else {}
    window = int(round(cfg.possession.rebound_window_s * fps))
    counted = sorted((s for s in shots if s.counted), key=lambda s: s.rim_frame)
    rebounds: list[Rebound] = []
    unresolved = 0
    for s in counted:
        if s.outcome != MISSED:
            continue
        start = s.rim_frame + 1
        end = start + window
        scene = fi.scene_of(s.rim_frame)
        nxt = next((o for o in counted if o.rim_frame > s.rim_frame and o.release_frame is not None
                    and start <= o.release_frame <= end), None)
        stop = nxt.release_frame if nxt is not None else end + 1
        min_hold = max(1, int(round(cfg.possession.rebound_min_hold_s * fps)))
        run = next((r for r in runs if start <= r[1] < stop and fi.scene_of(r[1]) == scene
                    and r[2] - r[1] + 1 >= min_hold), None)
        candidates = []
        if run is not None:
            candidates.append((run[1], run[0], "gained possession"))
        if nxt is not None and (nxt.shooter_track is not None or nxt.shooter_team is not None):
            candidates.append((nxt.release_frame, nxt.shooter_track, "putback attempt"))
        if not candidates:
            unresolved += 1
            continue
        frame, tid, how = min(candidates, key=lambda c: c[0])
        if tid is not None:
            team = team_at(tid, frame)
        else:
            team = nxt.shooter_team
        team = team if team in (TEAM_A, TEAM_B) else None
        if team is not None and s.shooter_team is not None:
            kind = "offensive" if team == s.shooter_team else "defensive"
        else:
            kind = UNKNOWN
        loc = ShotLocation()
        foot = _foot(tracks_by_id, tid, frame) if tid is not None else None
        if foot is not None:
            ff, fx, fy = foot
            loc.image_x, loc.image_y = round(fx, 1), round(fy, 1)
            if mapper is not None and mapper.available and mapper.covers(ff):
                cx, cy = mapper.to_court(ff, [[fx, fy]])[0]
                zone, dist = classify_zone(std, float(cx), float(cy))
                loc.court_x, loc.court_y, loc.zone, loc.distance_m, loc.source = (
                    round(float(cx), 2), round(float(cy), 2), zone, round(dist, 2), CALIBRATED)
            else:
                rim = rim_at(s.hoop_id, ff)
                if rim is not None:
                    m_per_px = cfg.hoop.rim_width_m / max(rim[2], 1.0)
                    floor_y = rim[1] + std.rim_height / m_per_px * 0.9
                    loc.distance_m = round(math.hypot((fx - rim[0]) * m_per_px, (fy - floor_y) * m_per_px / 0.42), 1)
                    loc.source = ESTIMATED
        conf = 0.8 if team is not None else 0.5
        if how == "putback attempt":
            conf -= 0.1
        rebounds.append(Rebound(len(rebounds) + 1, s.shot_id, int(frame), round(frame / fps, 3),
                                int(tid) if tid is not None else None, team, kind,
                                round(conf, 2), loc, {"how": how, "delay_s": round((frame - s.rim_frame) / fps, 2)}))
    return rebounds, unresolved


def mark_second_chance(shots: list[Shot], rebounds: list[Rebound], segments: list[PossessionSegment],
                       fps: float, max_window_s: float = 24.0) -> None:
    """Flag the first made shot by the rebounding team after an offensive
    rebound, if it comes before the opponent regains possession (and within
    one shot clock)."""
    ordered = sorted((s for s in shots if s.counted), key=lambda s: s.rim_frame)
    for rb in rebounds:
        if rb.kind != "offensive" or rb.team is None:
            continue
        opp_start = next((sg.start_frame for sg in segments if sg.team != rb.team and sg.start_frame > rb.frame), None)
        limit = rb.frame + int(round(max_window_s * fps))
        if opp_start is not None:
            limit = min(limit, opp_start)
        for s in ordered:
            if s.rim_frame <= rb.frame or s.rim_frame >= limit:
                continue
            if s.outcome == MADE and s.shooter_team == rb.team:
                s.second_chance = True
                break
            if s.outcome == MADE:
                break
