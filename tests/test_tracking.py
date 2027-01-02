import numpy as np
import pandas as pd

from conftest import det_rows, make_frames
from courtvision.config import BallTrackConfig, HoopConfig, PlayerTrackConfig
from courtvision.entities import DETECTED, INTERPOLATED, VideoInfo
from courtvision.tracking.ball import BallTracker
from courtvision.tracking.hoop import SEED_MATCH_COLUMNS, HoopTracker
from courtvision.tracking.players import PlayerTracker


def ball_path(f):
    """Ballistic arc in image coordinates."""
    t = f / 30.0
    return 200 + 300 * t, 500 - 600 * t + 450 * t * t


def test_ball_viterbi_follows_true_ball_through_clutter_and_gaps(info):
    rng = np.random.default_rng(0)
    rows = []
    for f in range(60):
        if f not in (20, 21, 22):                         # short occlusion
            x, y = ball_path(f)
            rows.append((f, "ball", x, y, 14, 14, 0.6, 0.8, 0.9, 0.9))
        for _ in range(2):                                # random clutter
            rows.append((f, "ball", rng.uniform(0, 1280), rng.uniform(0, 720), 12, 12, 0.5, 0.6, 0.6, 0.3))
        rows.append((f, "ball", 1000, 100, 14, 14, 0.7, 0.9, 0.9, 0.9))  # static orange logo
    df = det_rows(rows)
    tracker = BallTracker(BallTrackConfig(), info, make_frames(60))
    track, q = tracker.track(df)
    assert q["static_suppressed"] >= 50
    det = track[track["status"] == DETECTED]
    truth = np.array([ball_path(f) for f in det["frame"]])
    err = np.hypot(det["x"] - truth[:, 0], det["y"] - truth[:, 1])
    assert (err < 3).mean() > 0.95
    gap = track[track["frame"].isin([20, 21, 22])]
    assert set(gap["status"]) == {INTERPOLATED}
    truth_gap = np.array([ball_path(f) for f in gap["frame"]])
    assert np.hypot(gap["x"] - truth_gap[:, 0], gap["y"] - truth_gap[:, 1]).max() < 4  # ballistic fill


def test_ball_tracker_does_not_invent_long_gaps(info):
    rows = [(f, "ball", *ball_path(f), 14, 14, 0.6, 0.8, 0.9, 0.9) for f in list(range(0, 10)) + list(range(40, 50))]
    track, _ = BallTracker(BallTrackConfig(), info, make_frames(60)).track(det_rows(rows))
    assert not track["frame"].between(11, 39).any()


def test_ball_tracker_compensates_camera_pan(info):
    # The camera pans 12 px/frame; the ball is static in the world (held at chest).
    pan = lambda f: np.array([[1, 0, 12.0 * f], [0, 1, 0], [0, 0, 1]])
    rows = [(f, "ball", 640 - 12.0 * f, 300, 14, 14, 0.6, 0.8, 0.9, 0.9) for f in range(30)]
    rows += [(f, "person", 640 - 12.0 * f, 300, 60, 200, 0.9) for f in range(30)]
    track, _ = BallTracker(BallTrackConfig(), info, make_frames(30, H_fn=pan)).track(det_rows(rows))
    assert len(track) == 30 and (track["status"] == DETECTED).all()


def test_player_tracker_keeps_identities_through_crossing(info):
    rows = []
    for f in range(60):
        rows.append((f, "person", 300 + 8 * f, 400, 60, 180, 0.9))
        rows.append((f, "person", 780 - 8 * f, 420, 60, 180, 0.9))
    tracks = PlayerTracker(PlayerTrackConfig(), info, make_frames(60)).track(det_rows(rows), list(range(60)))
    first = tracks[tracks["frame"] == 5].sort_values("x1")
    last = tracks[tracks["frame"] == 55].sort_values("x1")
    left_id = int(first["track_id"].iloc[0])
    # the player who started on the left ends on the right
    assert int(last["track_id"].iloc[1]) == left_id
    assert tracks["track_id"].nunique() == 2


def test_player_tracker_recovers_low_confidence_detections(info):
    rows = [(f, "person", 300 + 3 * f, 400, 60, 180, 0.9 if f < 20 or f > 30 else 0.3) for f in range(50)]
    tracks = PlayerTracker(PlayerTrackConfig(), info, make_frames(50)).track(det_rows(rows), list(range(50)))
    assert tracks["track_id"].nunique() == 1
    assert len(tracks) == 50


def test_hoop_projected_into_every_registered_frame(info):
    pan = lambda f: np.array([[1, 0, 10.0 * f], [0, 1, 0], [0, 0, 1]])
    rows = [(f, "hoop", 900 - 10.0 * f, 200, 40, 30, 0.6) for f in range(0, 60, 6)]   # sparse detections
    hoops, summary = HoopTracker(HoopConfig(min_cluster_detections=4), info, make_frames(60, H_fn=pan)).track(det_rows(rows))
    on = hoops[hoops["status"] != "offscreen"]
    assert on["frame"].nunique() == 60
    expected = 900 - 10.0 * on["frame"].to_numpy()
    np.testing.assert_allclose(on["rim_x"], expected, atol=0.5)
    assert set(on["status"]) == {"detected", "projected"}


def test_hoop_seed_alone_is_enough_with_registration(info):
    pan = lambda f: np.array([[1, 0, 5.0 * f], [0, 1, 0], [0, 0, 1]])
    cfg = HoopConfig(seeds=[{"frame": 10, "box": [600, 180, 640, 210]}])
    hoops, _ = HoopTracker(cfg, info, make_frames(40, H_fn=pan)).track(det_rows([]))
    row = hoops[hoops["frame"] == 30].iloc[0]
    assert abs(row["rim_x"] - (620 - 5.0 * 20)) < 0.5


def test_hoop_temporal_fallback_without_registration(info):
    rows = [(f, "hoop", 500, 200, 40, 30, 0.6) for f in range(0, 30, 3)]
    hoops, _ = HoopTracker(HoopConfig(), info, make_frames(30)).track(det_rows(rows))
    assert hoops["frame"].nunique() >= 27
    assert {"detected", "interpolated"} <= set(hoops["status"])


def test_hoop_isolated_false_positive_is_ignored(info):
    pan = lambda f: np.eye(3)
    rows = [(f, "hoop", 500, 200, 40, 30, 0.6) for f in range(0, 60, 3)] + [(7, "hoop", 100, 600, 40, 30, 0.9)]
    hoops, s = HoopTracker(HoopConfig(), info, make_frames(60, H_fn=pan)).track(det_rows(rows))
    assert hoops["hoop_id"].nunique() == 1
    assert pd.Series(hoops["rim_x"]).between(495, 505).all()


def test_seeded_hoops_follow_nearest_match_and_drop_contradicted_ones(info):
    # The camera pans 5 px/frame; the rim (width 20) sits at reference x=600.
    pan = lambda f: np.array([[1, 0, 5.0 * f], [0, 1, 0], [0, 0, 1]])
    rim_x = lambda f: 600 - 5.0 * f
    rows = [(f, 0, 0, rim_x(f) - 10, 195, rim_x(f) + 10, 225, rim_x(f), 198, 20, 300) for f in range(0, 60, 10)]
    rows.append((25, 0, 0, 90, 195, 110, 225, 100, 198, 20, 60))     # false match far from the rim
    matches = pd.DataFrame(rows, columns=SEED_MATCH_COLUMNS)
    hoops, summary = HoopTracker(HoopConfig(), info, make_frames(60, H_fn=pan)).track(det_rows([]), matches)
    by_frame = hoops.set_index("frame")
    assert by_frame.loc[20, "status"] == "matched" and by_frame.loc[23, "status"] == "projected"
    for f in (23, 25, 27, 59):
        assert abs(by_frame.loc[f, "rim_x"] - rim_x(f)) < 0.5
    assert summary["frames_with_hoop"] == 60


def test_video_info_helpers():
    vi = VideoInfo("v.mp4", 60.0, 600, 854, 480, start_frame=60, end_frame=300)
    assert vi.duration == 10.0 and vi.last_frame == 299 and vi.frames_for(0.5) == 30
