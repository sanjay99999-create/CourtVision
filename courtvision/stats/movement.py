"""Player movement analytics in court coordinates (requires calibration)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from courtvision.analysis.court import CourtMapper, CourtStandard, classify_zone, on_court

MAX_SPEED_MS = 9.5     # faster steps are identity switches / noise


def court_positions(tracks: pd.DataFrame, mapper: CourtMapper | None) -> pd.DataFrame:
    """Foot points of all track rows mapped to court metres (rows without mapping dropped)."""
    if mapper is None or not mapper.available or tracks.empty:
        return pd.DataFrame(columns=["frame", "track_id", "team", "cx", "cy"])
    out = []
    for f, g in tracks.groupby("frame"):
        if not mapper.covers(int(f)):
            continue
        feet = np.stack([(g["x1"] + g["x2"]).to_numpy() / 2.0, g["y2"].to_numpy()], axis=1)
        court = mapper.to_court(int(f), feet)
        for tid, team, (cx, cy) in zip(g["track_id"], g.get("team", pd.Series(["unknown"] * len(g))), court):
            out.append((int(f), int(tid), team, float(cx), float(cy)))
    return pd.DataFrame(out, columns=["frame", "track_id", "team", "cx", "cy"])


def movement_stats(pos: pd.DataFrame, fps: float, std: CourtStandard, smooth_s: float = 0.4) -> dict[int, dict]:
    stats = {}
    if pos.empty:
        return stats
    win = max(1, int(round(smooth_s * fps)))
    for tid, g in pos.groupby("track_id"):
        g = g.sort_values("frame")
        g = g[[on_court(std, x, y, margin=1.5) for x, y in zip(g["cx"], g["cy"])]]
        if len(g) < max(3, win):
            continue
        x = g["cx"].rolling(win, center=True, min_periods=1).median().to_numpy()
        y = g["cy"].rolling(win, center=True, min_periods=1).median().to_numpy()
        fr = g["frame"].to_numpy()
        dt = np.diff(fr) / fps
        step = np.hypot(np.diff(x), np.diff(y))
        ok = (dt > 0) & (dt <= 0.5)
        speed = np.where(ok, step / np.where(dt > 0, dt, 1), 0)
        valid = ok & (speed <= MAX_SPEED_MS)
        dist = float(step[valid].sum())
        duration = float(dt[ok].sum())
        zones = [classify_zone(std, a, b)[0] for a, b in zip(x, y)]
        zone_share = pd.Series(zones).value_counts(normalize=True).round(3).to_dict()
        stats[int(tid)] = {
            "tracked_s": round(duration, 1),
            "distance_m": round(dist, 1),
            "avg_speed_ms": round(dist / duration, 2) if duration > 0 else None,
            "max_speed_ms": round(float(np.percentile(speed[valid], 95)), 2) if valid.any() else None,
            "zone_occupancy": zone_share,
        }
    return stats


def heatmap(pos: pd.DataFrame, std: CourtStandard, bin_m: float = 0.75) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    xb = np.arange(-std.length / 2, std.length / 2 + bin_m, bin_m)
    yb = np.arange(-std.width / 2, std.width / 2 + bin_m, bin_m)
    if pos.empty:
        return np.zeros((len(xb) - 1, len(yb) - 1)), xb, yb
    H, _, _ = np.histogram2d(pos["cx"], pos["cy"], bins=[xb, yb])
    return H, xb, yb
