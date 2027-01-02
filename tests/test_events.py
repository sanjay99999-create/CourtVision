import pandas as pd

from conftest import make_frames
from courtvision.analysis.court import get_standard
from courtvision.analysis.possession import (
    ball_holders, detect_rebounds, holder_runs, mark_second_chance, possession_segments,
)
from courtvision.analysis.shots import ShotAnalyzer
from courtvision.analysis.teams import TeamResolver
from courtvision.config import Config
from courtvision.entities import CONFIRMED, MADE, MISSED, UNKNOWN, VideoInfo

RIM = (640.0, 200.0, 30.0)
INFO = VideoInfo("test.mp4", 30.0, 200, 1280, 720)
SHOOTER_BOX = (380, 300, 420, 420)        # height 120 -> ball radius ~7 px at the same depth
REBOUNDER_BOX = (740, 300, 780, 420)


def flight(f):
    x = 400 + (640 - 400) * (f - 15) / 30.0
    y = 0.5247 * (f - 33) ** 2 + 120
    return x, y


def make_ball(after_rim):
    rows = []
    for f in range(0, 15):
        rows.append((f, 400.0, 340.0))                 # held at the chest
    for f in range(15, 46):
        rows.append((f, *flight(f)))
    for f in range(46, 90):
        p = after_rim(f)
        if p is not None:
            rows.append((f, *p))
    df = pd.DataFrame(rows, columns=["frame", "x", "y"])
    df["r"] = 7.0
    df["status"] = "detected"
    df["time"] = df["frame"] / 30.0
    return df


def made_after(f):
    return (640.0, 200.0 + 8 * (f - 45)) if f <= 62 else None


def missed_after(f):
    k = f - 46
    if f <= 62:
        return 640.0 + 6 * k, 200.0 - 7 * k + 0.6 * k * k
    if f <= 85:
        return 760.0, 360.0                             # caught by the rebounder
    return None


def hoops_df(n=90):
    return pd.DataFrame({"frame": range(n), "hoop_id": 0, "rim_x": RIM[0], "rim_y": RIM[1], "rim_w": RIM[2],
                         "status": "projected"})


def tracks_df(n=90):
    rows = []
    for f in range(n):
        rows.append((f, 1, *SHOOTER_BOX, "A"))
        rows.append((f, 2, *REBOUNDER_BOX, "B"))
    return pd.DataFrame(rows, columns=["frame", "track_id", "x1", "y1", "x2", "y2", "team"])


def analyze(ball, scenes=None):
    cfg = Config()
    fi = make_frames(90, scenes=scenes)
    an = ShotAnalyzer(cfg, INFO, fi, get_standard("nba"), None)
    resolver = TeamResolver({1: "A", 2: "B"}, pd.DataFrame(columns=["track_id", "frame", "team"]), INFO.fps)
    return an.analyze(ball, hoops_df(), tracks_df(), resolver), an, fi, cfg


def test_made_shot_is_detected_attributed_and_classified():
    shots, *_ = analyze(make_ball(made_after))
    assert len(shots) == 1
    s = shots[0]
    assert s.status == CONFIRMED and s.counted
    assert s.outcome == MADE and s.outcome_confidence >= 0.6
    assert s.shooter_track == 1 and s.shooter_team == "A"
    assert abs(s.release_frame - 15) <= 1
    assert 44 <= s.rim_frame <= 47


def test_rim_out_is_a_miss():
    shots, *_ = analyze(make_ball(missed_after))
    assert len(shots) == 1 and shots[0].outcome == MISSED
    assert "bounce_frame" in shots[0].evidence


def test_broadcast_cut_right_after_rim_gives_unknown():
    scenes = [0] * 47 + [1] * 43
    shots, *_ = analyze(make_ball(made_after), scenes=scenes)
    assert shots[0].outcome == UNKNOWN
    assert "cut" in shots[0].outcome_reason


def test_ball_lost_after_rim_gives_unknown_not_a_guess():
    shots, *_ = analyze(make_ball(lambda f: None))
    assert shots[0].outcome == UNKNOWN


def test_pass_near_head_height_is_not_a_shot():
    # Flat pass from one player to another that never rises above the rim.
    rows = [(f, 400 + 12 * f, 330.0) for f in range(0, 30)]
    ball = pd.DataFrame(rows, columns=["frame", "x", "y"]).assign(r=7.0, status="detected", time=lambda d: d.frame / 30)
    shots, *_ = analyze(ball)
    assert not [s for s in shots if s.counted]


def test_rebound_and_possession_after_a_miss():
    ball = make_ball(missed_after)
    shots, an, fi, cfg = analyze(ball)
    holders = ball_holders(ball, tracks_df(), shots, cfg, INFO)
    runs = holder_runs(holders, INFO.fps)
    resolver = TeamResolver({1: "A", 2: "B"}, pd.DataFrame(columns=["track_id", "frame", "team"]), INFO.fps)
    segments = possession_segments(runs, resolver.team_at, INFO.fps)
    assert [s.team for s in segments] == ["A", "B"]
    rebounds, unresolved = detect_rebounds(shots, runs, resolver.team_at, tracks_df(), cfg, INFO, fi,
                                           get_standard("nba"), None, an.rim_at)
    assert unresolved == 0 and len(rebounds) == 1
    rb = rebounds[0]
    assert rb.player_track == 2 and rb.team == "B" and rb.kind == "defensive"
    assert rb.location.distance_m is not None and rb.location.source == "estimated"


def test_second_chance_marks_only_first_make_after_offensive_rebound():
    from courtvision.entities import PossessionSegment, Rebound, Shot

    def shot(i, frame, team, outcome):
        return Shot(i, frame, frame / 30, CONFIRMED, 0.9, shooter_team=team, outcome=outcome, points=2 if outcome == MADE else 0)

    shots = [shot(1, 100, "A", MISSED), shot(2, 160, "A", MADE), shot(3, 400, "A", MADE)]
    rebounds = [Rebound(1, 1, 120, 4.0, 5, "A", "offensive", 0.8)]
    segments = [PossessionSegment("A", 0, 150, 0, 5), PossessionSegment("B", 170, 300, 5.7, 10)]
    mark_second_chance(shots, rebounds, segments, 30.0)
    assert [s.second_chance for s in shots] == [False, True, False]


def test_scale_consistency_prefers_the_true_holder():
    # A large near-camera player overlaps a small far player who actually holds the ball.
    cfg = Config()
    fi = make_frames(10)
    an = ShotAnalyzer(cfg, INFO, fi, get_standard("nba"), None)
    tracks = pd.DataFrame([(f, 1, 470, 160, 540, 330, "A") for f in range(10)]
                          + [(f, 2, 494, 175, 528, 264, "B") for f in range(10)],
                          columns=["frame", "track_id", "x1", "y1", "x2", "y2", "team"])
    ball = pd.DataFrame({"frame": range(10), "x": 503.0, "y": 219.0, "r": 5.5, "status": "detected"})
    an._prepare(ball, hoops_df(10), tracks)
    tid, _ = an._reach(5, 503.0, 219.0, ball_r=5.5)
    assert tid == 2


def test_visible_ball_over_front_body_belongs_to_front_player():
    # Two overlapping players at similar depth; the ball is visible over the torso
    # of the one in front (feet lower), so the player behind cannot be holding it.
    back, front = (448, 214, 486, 314), (466, 226, 501, 322)
    tracks = pd.DataFrame([(f, 1, *back, "A") for f in range(20)] + [(f, 2, *front, "B") for f in range(20)],
                          columns=["frame", "track_id", "x1", "y1", "x2", "y2", "team"])
    ball = pd.DataFrame({"frame": range(20), "x": 475.0, "y": 270.0, "r": 6.0, "status": "detected"})
    holders = ball_holders(ball, tracks, [], Config(), INFO)
    assert set(holders["holder"]) == {2}


def bounce_then_central_drop(f):
    # Hits the rim, pops up ~0.6 rim widths, then falls just inside the rim's
    # horizontal extent: in 2-D a roll-in and a bounce out in front look alike.
    k = f - 46
    if f <= 58:
        return 646.0, 200.0 - 4.0 * k + 0.33 * k * k
    if f <= 75:
        return 646.0, 200.0 - 48.0 + 0.33 * 144 + 9.0 * (f - 58)
    return None


def test_rim_bounce_then_drop_near_centre_is_unknown_not_made():
    shots, *_ = analyze(make_ball(bounce_then_central_drop))
    s = shots[0]
    assert s.outcome == UNKNOWN
    assert "bounce_frame" in s.evidence


def test_slow_bounce_apex_is_not_mistaken_for_rim_clutter():
    from courtvision.analysis.shots import _drop_rim_locked

    # Top of a bounce at 30 fps: three samples within 0.05 rim widths are real motion.
    pts = [(10, 0.0, -0.20, 1.0), (11, 0.0, -0.28, 1.0), (12, 0.01, -0.30, 1.0), (13, 0.01, -0.29, 1.0),
           (14, 0.02, -0.25, 1.0), (15, 0.02, -0.15, 1.0)]
    assert len(_drop_rim_locked(pts, 30.0)) == len(pts)
    # Something fixed to the rim for half a second is clutter.
    locked = [(f, -0.58, 0.05, 1.0) for f in range(20, 36)]
    assert _drop_rim_locked(pts + locked, 30.0) == pts
