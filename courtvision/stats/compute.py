"""Aggregate events into team/player statistics with explicit caveats."""

from __future__ import annotations

import json
from collections import Counter, defaultdict

import pandas as pd

from courtvision.analysis.court import PAINT_ZONES, THREE_ZONES, ZONES
from courtvision.analysis.possession import holder_runs
from courtvision.config import Config
from courtvision.entities import ESTIMATED, MADE, MISSED, TEAM_A, TEAM_B, UNKNOWN, VideoInfo
from courtvision.stats.gameflow import game_flow, scoring_events
from courtvision.stats.movement import court_positions, movement_stats


def _pct(num: int, den: int):
    return round(100.0 * num / den, 1) if den else None


def team_names(cfg: Config, model_dict: dict | None) -> dict[str, str]:
    names = {TEAM_A: "Team A", TEAM_B: "Team B"}
    if model_dict and model_dict.get("names"):
        names.update(model_dict["names"])
    names.update({k: v for k, v in cfg.teams.names.items() if k in (TEAM_A, TEAM_B)})
    return names


def team_stats(team: str, shots, rebounds, segments, fps: float) -> dict:
    mine = [s for s in shots if s.counted and s.shooter_team == team]
    made = [s for s in mine if s.outcome == MADE]
    missed = [s for s in mine if s.outcome == MISSED]
    unknown = [s for s in mine if s.outcome == UNKNOWN]
    located = [s for s in mine if s.location.zone is not None]
    by_zone = {z: {"attempts": 0, "made": 0, "missed": 0, "points": 0} for z in ZONES}
    for s in located:
        z = by_zone[s.location.zone]
        z["attempts"] += 1
        z["made"] += s.outcome == MADE
        z["missed"] += s.outcome == MISSED
        z["points"] += s.points
    for z in by_zone.values():
        z["fg_pct"] = _pct(z["made"], z["made"] + z["missed"])
    distribution = {z: _pct(v["attempts"], len(located)) for z, v in by_zone.items()} if located else {}
    two = [s for s in mine if s.value == 2]
    three = [s for s in mine if s.value == 3]
    oreb = sum(1 for r in rebounds if r.team == team and r.kind == "offensive")
    dreb = sum(1 for r in rebounds if r.team == team and r.kind == "defensive")
    reb_unknown_kind = sum(1 for r in rebounds if r.team == team and r.kind == UNKNOWN)
    poss_s = sum(sg.end_time - sg.start_time for sg in segments if sg.team == team)
    loc_source = Counter(s.location.source for s in mine)
    return {
        "fga": len(mine),
        "fgm": len(made),
        "fg_missed": len(missed),
        "fg_outcome_unknown": len(unknown),
        "fg_pct": _pct(len(made), len(made) + len(missed)),
        "fg_pct_note": "made / (made + missed); attempts with unknown outcome excluded",
        "two_pa": len(two), "two_pm": sum(1 for s in two if s.outcome == MADE),
        "three_pa": len(three), "three_pm": sum(1 for s in three if s.outcome == MADE),
        "three_pct": _pct(sum(1 for s in three if s.outcome == MADE),
                          sum(1 for s in three if s.outcome in (MADE, MISSED))),
        "value_unknown_makes": sum(1 for s in made if s.value is None),
        "points": sum(s.points for s in made),
        "paint_points": sum(s.points for s in made if s.location.zone in PAINT_ZONES),
        "mid_range_points": sum(s.points for s in made if s.location.zone == "mid_range"),
        "three_point_points": sum(s.points for s in made if s.location.zone in THREE_ZONES),
        "corner_three_attempts": sum(1 for s in mine if s.location.zone == "corner_three"),
        "corner_three_made": sum(1 for s in made if s.location.zone == "corner_three"),
        "second_chance_points": sum(s.points for s in made if s.second_chance),
        "zones": by_zone,
        "shot_distribution_pct": distribution,
        "location_source": dict(loc_source),
        "oreb": oreb,
        "dreb": dreb,
        "reb_kind_unknown": reb_unknown_kind,
        "reb": oreb + dreb + reb_unknown_kind,
        "possession_s": round(poss_s, 1),
    }


def compute_all(cfg: Config, info: VideoInfo, r: dict) -> dict:
    shots, rebounds, segments = r["shots"], r["rebounds"], r["segments"]
    fps = info.fps
    model_dict = r.get("team_model_dict") or (r["team_model"].to_dict() if r.get("team_model") else None)
    names = team_names(cfg, model_dict)
    teams = {T: team_stats(T, shots, rebounds, segments, fps) for T in (TEAM_A, TEAM_B)}
    for T, O in ((TEAM_A, TEAM_B), (TEAM_B, TEAM_A)):
        t, o = teams[T], teams[O]
        t["oreb_pct"] = _pct(t["oreb"], t["oreb"] + o["dreb"])
        t["dreb_pct"] = _pct(t["dreb"], t["dreb"] + o["oreb"])
        total_poss = t["possession_s"] + o["possession_s"]
        t["possession_share_pct"] = _pct(t["possession_s"], total_poss) if total_poss else None
        t["name"] = names[T]
        if model_dict and model_dict.get("colors_bgr"):
            t["jersey_bgr"] = model_dict["colors_bgr"].get(T)
        t["rebound_locations"] = [
            {"court_x": rb.location.court_x, "court_y": rb.location.court_y, "zone": rb.location.zone,
             "kind": rb.kind, "source": rb.location.source}
            for rb in rebounds if rb.team == T and rb.location.source != "unavailable"]

    start_t = info.time_of(info.start_frame)
    fi = r["fi"]
    end_t = fi.time(fi.last)
    flow = game_flow(scoring_events(shots), cfg.game.initial_score, start_t, end_t, cfg.game.periods, cfg.game.min_run_points)

    # Players (tracking identities).
    tracks = r["tracks"]
    team_of = dict(zip(r["teams"]["track_id"], r["teams"]["team"])) if len(r["teams"]) else {}
    holders = r.get("holders")
    touches = Counter()
    hold_s = defaultdict(float)
    if holders is not None and len(holders):
        for tid, f0, f1 in holder_runs(holders, fps):
            touches[tid] += 1
            hold_s[tid] += (f1 - f0 + 1) / fps
    mapper, std = r.get("mapper"), r["std"]
    positions = court_positions(tracks, mapper)
    r["court_positions"] = positions
    movement = movement_stats(positions, fps, std)
    durations = tracks.groupby("track_id")["frame"].agg(["min", "max", "count"]) if len(tracks) else pd.DataFrame()
    players = []
    for tid, row in durations.iterrows():
        tid = int(tid)
        ps = [s for s in shots if s.counted and s.shooter_track == tid]
        pm = [s for s in ps if s.outcome == MADE]
        pmiss = [s for s in ps if s.outcome == MISSED]
        orb = sum(1 for x in rebounds if x.player_track == tid and x.kind == "offensive")
        drb = sum(1 for x in rebounds if x.player_track == tid and x.kind == "defensive")
        rec = {
            "player": f"P{tid}", "track_id": tid, "team": team_of.get(tid, UNKNOWN),
            "first_time": round(row["min"] / fps, 2), "last_time": round(row["max"] / fps, 2),
            "observed_frames": int(row["count"]),
            "fga": len(ps), "fgm": len(pm), "fg_missed": len(pmiss),
            "fg_pct": _pct(len(pm), len(pm) + len(pmiss)), "points": sum(s.points for s in pm),
            "three_pa": sum(1 for s in ps if s.value == 3), "three_pm": sum(1 for s in pm if s.value == 3),
            "oreb": orb, "dreb": drb, "reb": sum(1 for x in rebounds if x.player_track == tid),
            "touches": touches.get(tid, 0), "possession_s": round(hold_s.get(tid, 0.0), 1),
        }
        mv = movement.get(tid)
        if mv:
            rec.update({"distance_m": mv["distance_m"], "avg_speed_ms": mv["avg_speed_ms"],
                        "max_speed_ms": mv["max_speed_ms"], "tracked_s": mv["tracked_s"],
                        "zone_occupancy": json.dumps(mv["zone_occupancy"])})
        players.append(rec)
    players.sort(key=lambda p: (p["team"], -p["points"], -p["fga"], -p["observed_frames"]))

    counted = [s for s in shots if s.counted]
    quality = {
        "ball": r.get("ball_quality"),
        "shots_counted": len(counted),
        "shot_candidates_not_counted": len(shots) - len(counted),
        "outcome_unknown": sum(1 for s in counted if s.outcome == UNKNOWN),
        "shots_without_team": sum(1 for s in counted if s.shooter_team is None),
        "shots_team_inferred": sum(1 for s in counted if s.team_source == "inferred"),
        "rebounds": len(rebounds),
        "rebounds_unresolved": r.get("unresolved_rebounds", 0),
        "court_calibrated": bool(mapper is not None and mapper.available),
        "player_tracks": int(tracks["track_id"].nunique()) if len(tracks) else 0,
    }
    caveats = build_caveats(cfg, r, teams, flow, quality, counted)
    table_teams = []
    for T in (TEAM_A, TEAM_B):
        t = teams[T]
        table_teams.append({"team": T, "name": t["name"], **{k: v for k, v in t.items()
                            if not isinstance(v, (dict, list)) and k not in ("name", "fg_pct_note")}})
    return {
        "teams": teams,
        "team_names": names,
        "players": players,
        "game_flow": flow,
        "movement_available": bool(movement),
        "data_quality": quality,
        "caveats": caveats,
        "tables": {"team_stats": table_teams, "player_stats": players, "score_timeline": flow["timeline"]},
    }


def build_caveats(cfg: Config, r: dict, teams: dict, flow: dict, quality: dict, counted) -> list[str]:
    c = []
    hq = r.get("hoop_quality") or {}
    if hq and not hq.get("frames_with_hoop"):
        c.append("NO HOOP WAS LOCATED, so shot attempts cannot be detected and all shooting, rebounding and "
                 "scoring figures are unavailable (zero here means 'not measured'). Provide a hoop model or a "
                 "manual --hoop-seed (see README: Models and assets).")
    cov = (quality.get("ball") or {}).get("detected_coverage")
    if cov is not None and cov < 0.10:
        c.append(f"THE BALL WAS DETECTED IN ONLY {100 * cov:.1f}% OF FRAMES. Shot attempts, outcomes, rebounds "
                 "and possession are largely unobserved: counts are lower bounds and zero does not mean no shots "
                 "were taken. Use a ball detector trained for this kind of footage (see README: Models and assets).")
    elif cov is not None and cov < 0.25:
        c.append(f"The ball was detected in only {100 * cov:.0f}% of frames; some shot attempts and rebounds are "
                 "likely missed, so counts are lower bounds.")
    c.append("Scores are video-derived from detected field goals only. Free throws, and baskets not visible "
             "in the footage, are not counted, so totals can differ from the official score.")
    if not quality["court_calibrated"]:
        est = sum(1 for s in counted if s.location.source == ESTIMATED)
        c.append("No court calibration was supplied: shot zones, distances and 2/3-point values are rough "
                 f"estimates from hoop size ({est} attempts estimated) or unavailable. Movement metrics and "
                 "court heatmaps require calibration (see README: calibration).")
    unk_val = sum(t["value_unknown_makes"] for t in teams.values())
    if unk_val:
        c.append(f"{unk_val} made shot(s) have an unknown value and were credited {cfg.game.unknown_shot_value} "
                 "points (configurable: game.unknown_shot_value).")
    if quality["outcome_unknown"]:
        c.append(f"{quality['outcome_unknown']} shot attempt(s) have an undetermined outcome (no clear rim evidence, "
                 "or the broadcast cut away); they count as attempts but not in FG%.")
    if quality["shot_candidates_not_counted"]:
        c.append(f"{quality['shot_candidates_not_counted']} weak shot candidate(s) were not counted as attempts.")
    if quality["shots_without_team"]:
        c.append(f"{quality['shots_without_team']} attempt(s) could not be attributed to a team.")
    if quality["shots_team_inferred"]:
        c.append(f"{quality['shots_team_inferred']} attempt(s) were attributed to a team by inference "
                 "(which team attacks that basket), not by identifying the shooter.")
    if quality["rebounds_unresolved"]:
        c.append(f"{quality['rebounds_unresolved']} missed shot(s) had no identifiable rebounder.")
    c.append("Player IDs (P#) are tracking identities, not named players; one player can appear under several "
             "IDs after occlusions, so per-player totals are lower bounds.")
    if not cfg.teams.names:
        c.append("Team names are generic; Team A is the lighter jersey colour. Set teams.names in the config.")
    if not flow["periods_supplied"]:
        c.append("No period (quarter) boundaries were supplied, so period scoring covers the whole video. "
                 "Times are video time, not game clock.")
    tm = r.get("team_model_dict") or (r["team_model"].to_dict() if r.get("team_model") else None)
    if tm is None:
        c.append("Team colours could not be learned (too few player samples); team statistics are unavailable.")
    elif not tm.get("reliable", False):
        c.append("Team jersey colours are similar; team attribution is unreliable.")
    return c
