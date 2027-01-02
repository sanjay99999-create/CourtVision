"""Score pipeline outputs against synthetic ground truth."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from courtvision.geometry import iou_matrix


def load_ground_truth(gt_dir: str | Path) -> dict:
    gt_dir = Path(gt_dir)
    gt = json.loads((gt_dir / "ground_truth.json").read_text())
    gt["ball"] = pd.read_csv(gt_dir / "gt_ball.csv.gz")
    gt["players_df"] = pd.read_csv(gt_dir / "gt_players.csv.gz")
    gt["hoops"] = pd.read_csv(gt_dir / "gt_hoops.csv.gz")
    return gt


def score_ball_track(ball: pd.DataFrame, gt_ball: pd.DataFrame) -> dict:
    g = gt_ball.set_index("frame")[["x", "y", "r"]].rename(columns=lambda c: c + "_gt")
    m = ball.set_index("frame").join(g, how="left")
    m["err"] = np.hypot(m["x"] - m["x_gt"], m["y"] - m["y_gt"])
    out = {"gt_frames": int(len(g)), "output_frames": int(len(m))}
    for status in ("detected", "interpolated"):
        sub = m[m["status"] == status]
        ok = sub["err"] <= np.maximum(2 * sub["r_gt"], 4)
        out[status] = {
            "n": int(len(sub)),
            "median_error_px": round(float(sub["err"].median()), 2) if len(sub) else None,
            "correct_rate": round(float(ok.mean()), 4) if len(sub) else None,
        }
    correct = m[(m["status"] == "detected") & (m["err"] <= np.maximum(2 * m["r_gt"], 4))]
    out["correct_detected_coverage"] = round(len(correct) / max(1, len(g)), 4)
    return out


def match_tracks_to_gt(tracks: pd.DataFrame, gt_players: pd.DataFrame, min_iou: float = 0.5) -> dict[int, int]:
    votes: dict[int, list[int]] = {}
    gt_by_frame = {f: g for f, g in gt_players.groupby("frame")}
    for f, g in tracks.groupby("frame"):
        gg = gt_by_frame.get(f)
        if gg is None or gg.empty:
            continue
        iou = iou_matrix(g[["x1", "y1", "x2", "y2"]].to_numpy(), gg[["x1", "y1", "x2", "y2"]].to_numpy())
        for i, tid in enumerate(g["track_id"].to_numpy()):
            j = int(iou[i].argmax())
            if iou[i, j] >= min_iou:
                votes.setdefault(int(tid), []).append(int(gg["pid"].iloc[j]))
    return {tid: max(set(v), key=v.count) for tid, v in votes.items()}


def score_player_tracks(tracks: pd.DataFrame, gt_players: pd.DataFrame) -> dict:
    votes: dict[int, list[int]] = {}
    tp = fn = fp = 0
    gt_by_frame = {f: g for f, g in gt_players.groupby("frame")}
    tr_by_frame = {f: g for f, g in tracks.groupby("frame")}
    for f, gg in gt_by_frame.items():
        g = tr_by_frame.get(f)
        if g is None or g.empty:
            fn += len(gg)
            continue
        iou = iou_matrix(g[["x1", "y1", "x2", "y2"]].to_numpy(), gg[["x1", "y1", "x2", "y2"]].to_numpy())
        hit_gt = (iou.max(axis=0) >= 0.5)
        tp += int(hit_gt.sum())
        fn += int((~hit_gt).sum())
        fp += int((iou.max(axis=1) < 0.5).sum())
        for i, tid in enumerate(g["track_id"].to_numpy()):
            j = int(iou[i].argmax())
            if iou[i, j] >= 0.5:
                votes.setdefault(int(tid), []).append(int(gg["pid"].iloc[j]))
    majority = {t: max(set(v), key=v.count) for t, v in votes.items()}
    purity = float(np.mean([v.count(majority[t]) / len(v) for t, v in votes.items()])) if votes else 0.0
    per_player = pd.Series(majority).value_counts().to_dict() if majority else {}
    return {
        "recall": round(tp / max(1, tp + fn), 4),
        "precision": round(tp / max(1, tp + fp), 4),
        "tracks": int(tracks["track_id"].nunique()) if len(tracks) else 0,
        "id_purity": round(purity, 4),
        "tracks_per_gt_player": {int(k): int(v) for k, v in sorted(per_player.items())},
    }


def score_hoops(hoops: pd.DataFrame, gt_hoops: pd.DataFrame) -> dict:
    if "status" in hoops.columns:
        hoops = hoops[hoops["status"] != "offscreen"]
    if hoops.empty:
        return {"gt_hoop_frames": int(len(gt_hoops)), "found": 0, "recall": 0.0}
    m = gt_hoops.merge(hoops, on="frame", suffixes=("_gt", ""))
    m["d"] = np.hypot((m.x1_gt + m.x2_gt) / 2 - (m.x1 + m.x2) / 2, (m.y1_gt + m.y2_gt) / 2 - (m.y1 + m.y2) / 2)
    good = m[m["d"] < 0.5 * (m.x2_gt - m.x1_gt)]
    found = good[["frame", "basket"]].drop_duplicates().shape[0]
    return {
        "gt_hoop_frames": int(len(gt_hoops)),
        "found": int(found),
        "recall": round(found / max(1, len(gt_hoops)), 4),
        "median_center_error_px": round(float(good["d"].median()), 2) if len(good) else None,
    }


def score_events(shots: list, rebounds: list, gt: dict, track_to_pid: dict[int, int], fps: float,
                 tolerance_s: float = 0.6) -> dict:
    """Match detected shots/rebounds to ground truth and report accuracy."""
    gt_shots = gt["shots"]
    counted = [s for s in shots if s.counted]
    used: set[int] = set()
    pairs = []
    for s in sorted(counted, key=lambda s: s.rim_frame):
        best = None
        for g in gt_shots:
            if g["shot_id"] in used:
                continue
            dt = abs(s.rim_frame - g["rim_frame"]) / fps
            if dt <= tolerance_s and (best is None or dt < best[0]):
                best = (dt, g)
        if best is not None:
            used.add(best[1]["shot_id"])
            pairs.append((s, best[1]))
    n_gt = len(gt_shots)
    outcome_known = [(s, g) for s, g in pairs if s.outcome != "unknown"]
    outcome_ok = sum(1 for s, g in outcome_known if s.outcome == g["outcome"])
    team_known = [(s, g) for s, g in pairs if s.shooter_team is not None]
    team_ok = sum(1 for s, g in team_known if s.shooter_team == g["team"])
    shooter_known = [(s, g) for s, g in pairs if s.shooter_track is not None and s.shooter_track in track_to_pid]
    shooter_ok = sum(1 for s, g in shooter_known if track_to_pid[s.shooter_track] == g["shooter"])
    zone_known = [(s, g) for s, g in pairs if s.location.zone is not None]
    zone_ok = sum(1 for s, g in zone_known if s.location.zone == g["zone"])
    value_ok = sum(1 for s, g in pairs if s.value is not None and s.value == g["value"])
    gt_reb = {r["shot_id"]: r for r in gt["rebounds"]}
    det_to_gt = {s.shot_id: g["shot_id"] for s, g in pairs}
    reb_pairs = [(r, gt_reb.get(det_to_gt.get(r.shot_id))) for r in rebounds]
    reb_pairs = [(r, g) for r, g in reb_pairs if g is not None]
    reb_kind_ok = sum(1 for r, g in reb_pairs if r.kind == g["kind"])
    reb_team_ok = sum(1 for r, g in reb_pairs if r.team == g["team"])
    return {
        "gt_shots": n_gt,
        "detected_counted_shots": len(counted),
        "matched": len(pairs),
        "shot_recall": round(len(pairs) / max(1, n_gt), 3),
        "shot_precision": round(len(pairs) / max(1, len(counted)), 3),
        "outcome_decided": len(outcome_known),
        "outcome_accuracy_when_decided": round(outcome_ok / max(1, len(outcome_known)), 3),
        "outcome_unknown_rate": round(1 - len(outcome_known) / max(1, len(pairs)), 3),
        "team_attributed": len(team_known),
        "team_accuracy": round(team_ok / max(1, len(team_known)), 3),
        "shooter_accuracy": round(shooter_ok / max(1, len(shooter_known)), 3),
        "zone_accuracy": round(zone_ok / max(1, len(zone_known)), 3),
        "value_accuracy": round(value_ok / max(1, len(pairs)), 3),
        "gt_rebounds": len(gt["rebounds"]),
        "rebounds_detected": len(rebounds),
        "rebounds_matched": len(reb_pairs),
        "rebound_kind_accuracy": round(reb_kind_ok / max(1, len(reb_pairs)), 3),
        "rebound_team_accuracy": round(reb_team_ok / max(1, len(reb_pairs)), 3),
        "details": [{"det": s.shot_id, "gt": g["shot_id"], "outcome": s.outcome, "gt_outcome": g["outcome"],
                     "team": s.shooter_team, "gt_team": g["team"], "zone": s.location.zone, "gt_zone": g["zone"]}
                    for s, g in pairs],
    }
