import pandas as pd
import pytest

from courtvision.analysis.teams import TeamResolver, track_samples, weighted_kmeans
from courtvision.entities import CALIBRATED, CONFIRMED, MADE, MISSED, UNKNOWN, Rebound, Shot, ShotLocation
from courtvision.stats.compute import team_stats
from courtvision.stats.gameflow import game_flow, scoring_events

import numpy as np


def made(i, t, team, pts, zone="mid_range"):
    return Shot(i, int(t * 30), t, CONFIRMED, 0.9, shooter_team=team, outcome=MADE, points=pts, value=pts,
                value_source=CALIBRATED, location=ShotLocation(zone=zone, source=CALIBRATED))


def test_game_flow_lead_changes_largest_lead_runs_and_time_leading():
    shots = [made(1, 10, "A", 2), made(2, 20, "A", 3), made(3, 30, "B", 2), made(4, 40, "B", 2),
             made(5, 50, "B", 3), made(6, 60, "A", 2)]
    flow = game_flow(scoring_events(shots), {}, 0.0, 100.0, [], min_run=6)
    assert flow["final_score"] == {"A": 7, "B": 7}
    # A 2-0, A 5-0, 5-2, 5-4, B 5-7 (lead change), 7-7 (tie)
    assert flow["lead_changes"] == 1
    assert flow["times_tied"] == 1
    assert flow["largest_lead"]["A"]["lead"] == 5 and flow["largest_lead"]["B"]["lead"] == 2
    assert flow["scoring_runs"] == [{"team": "B", "points": 7, "start_time": 30, "end_time": 50, "events": 3}]
    tl = flow["time_leading"]
    assert tl["A"]["leading_s"] == 40.0 and tl["B"]["leading_s"] == 10.0 and tl["A"]["tied_s"] == 50.0


def test_points_by_period_and_initial_score():
    shots = [made(1, 10, "A", 2), made(2, 700, "B", 3), made(3, 800, "A", 2)]
    periods = [{"name": "Q1", "start": 0, "end": 720}, {"name": "Q2", "start": 720, "end": 1440}]
    flow = game_flow(scoring_events(shots), {"A": 10, "B": 12}, 0.0, 1440.0, periods, 6)
    assert flow["final_score"] == {"A": 14, "B": 15}
    by = {p["period"]: p for p in flow["points_by_period"]}
    assert by["Q1"]["A"] == 2 and by["Q1"]["B"] == 3 and by["Q2"]["differential_A"] == 2


def test_team_stats_exclude_unknown_outcomes_from_fg_pct():
    shots = [made(1, 1, "A", 2, "paint"), made(2, 2, "A", 3, "corner_three"),
             Shot(3, 90, 3, CONFIRMED, 0.9, shooter_team="A", outcome=MISSED, value=3,
                  location=ShotLocation(zone="above_break_three", source=CALIBRATED)),
             Shot(4, 120, 4, CONFIRMED, 0.9, shooter_team="A", outcome=UNKNOWN),
             Shot(5, 150, 5, "candidate", 0.3, shooter_team="A", outcome=MISSED)]
    shots[1].second_chance = True
    rebounds = [Rebound(1, 3, 100, 3.3, 7, "A", "offensive", 0.8), Rebound(2, 9, 200, 6.6, 8, "B", "defensive", 0.8)]
    t = team_stats("A", shots, rebounds, [], 30.0)
    assert (t["fga"], t["fgm"], t["fg_missed"], t["fg_outcome_unknown"]) == (4, 2, 1, 1)
    assert t["fg_pct"] == pytest.approx(66.7)
    assert t["points"] == 5 and t["paint_points"] == 2 and t["three_point_points"] == 3
    assert t["corner_three_attempts"] == 1 and t["corner_three_made"] == 1
    assert t["three_pa"] == 2 and t["three_pm"] == 1
    assert t["second_chance_points"] == 3 and t["oreb"] == 1 and t["dreb"] == 0
    assert t["zones"]["paint"]["fg_pct"] == 100.0


def test_missing_hoop_and_rare_ball_are_flagged_before_any_number():
    from courtvision.config import Config
    from courtvision.stats.compute import build_caveats

    quality = {"ball": {"detected_coverage": 0.0015}, "court_calibrated": True, "outcome_unknown": 0,
               "shot_candidates_not_counted": 0, "shots_without_team": 0, "shots_team_inferred": 0,
               "rebounds_unresolved": 0}
    teams = {"A": {"value_unknown_makes": 0}, "B": {"value_unknown_makes": 0}}
    r = {"hoop_quality": {"frames_with_hoop": 0}, "team_model_dict": {"reliable": True}}
    c = build_caveats(Config(), r, teams, {"periods_supplied": True}, quality, [])
    assert c[0].startswith("NO HOOP") and c[1].startswith("THE BALL WAS DETECTED IN ONLY 0.1%")
    quality["ball"]["detected_coverage"] = 0.9
    r["hoop_quality"]["frames_with_hoop"] = 100
    assert not any(x.startswith(("NO HOOP", "THE BALL")) for x in build_caveats(Config(), r, teams,
                                                                                {"periods_supplied": True}, quality, []))


def test_weighted_kmeans_separates_jersey_colours():
    rng = np.random.default_rng(1)
    X = np.vstack([rng.normal(0, 0.02, (20, 4)) + [1, 0, 0, 0], rng.normal(0, 0.02, (20, 4)) + [0, 1, 0, 0]])
    C, lab = weighted_kmeans(X, np.ones(len(X)), 2)
    assert len(set(lab[:20])) == 1 and len(set(lab[20:])) == 1 and lab[0] != lab[-1]


def test_team_resolver_uses_local_samples_over_track_majority():
    samples = pd.DataFrame({"track_id": [5] * 8, "frame": [0, 3, 6, 9, 300, 303, 306, 309],
                            "team": ["A"] * 4 + ["B"] * 4})
    r = TeamResolver({5: "A"}, samples, fps=30.0, window_s=1.0)
    assert r.team_at(5, 4) == "A"
    assert r.team_at(5, 305) == "B"          # identity switch inside the track
    assert r.team_at(5, 150) == "A"          # no local samples: track majority
    assert r.team_at(None, 1) is None


def test_jersey_samples_hidden_behind_a_front_player_count_less():
    # Track 2's torso is mostly covered by near-camera track 1: its colours may be track 1's.
    tracks = pd.DataFrame([(0, 1, 448, 172, 511, 336, 0), (0, 2, 492, 173, 527, 265, 1), (0, 3, 700, 170, 740, 270, 2)],
                          columns=["frame", "track_id", "x1", "y1", "x2", "y2", "det_row"])
    feats = {"det_row": np.array([0, 1, 2]), "feature": np.zeros((3, 28)), "color": np.zeros((3, 3))}
    w = track_samples(tracks, feats).set_index("track_id")["w"]
    assert w[1] == 1.0 and w[3] == 1.0 and w[2] < 0.25


def test_team_resolver_weights_occluded_samples_down():
    # Three clean "A" samples outweigh four heavily occluded "B" ones.
    samples = pd.DataFrame({"track_id": [7] * 7, "frame": range(0, 14, 2),
                            "team": ["A", "B", "A", "B", "A", "B", "B"], "w": [1.0, 0.05, 1.0, 0.05, 1.0, 0.05, 0.05]})
    assert TeamResolver({7: "B"}, samples, fps=30.0).team_at(7, 6) == "A"
