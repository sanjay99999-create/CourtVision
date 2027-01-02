import math

import numpy as np
import pytest

from courtvision.analysis.court import (
    CourtMapper, classify_zone, fit_homography, get_standard, landmarks, parse_calibration_points, zone_value,
)
from courtvision.frames import FrameIndex
from courtvision.geometry import apply_homography, homography_is_sane, iou_matrix
from courtvision.detection.store import H_COLUMNS

import pandas as pd


def test_iou_matrix_known_values():
    a = np.array([[0, 0, 10, 10]])
    b = np.array([[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]])
    np.testing.assert_allclose(iou_matrix(a, b), [[1.0, 50 / 150, 0.0]])


def test_homography_sanity_rejects_flips_and_zoom_jumps():
    assert homography_is_sane(np.eye(3))
    assert not homography_is_sane(np.diag([-1.0, 1.0, 1.0]))
    assert not homography_is_sane(np.diag([3.0, 3.0, 1.0]), max_scale_change=1.5)


NBA = get_standard("nba")
BX = NBA.basket_x  # right basket at +x


@pytest.mark.parametrize("pt,zone", [
    ((BX - 0.5, 0.2), "restricted_area"),
    ((BX - 3.0, 1.0), "paint"),
    ((BX - 5.0, 4.0), "mid_range"),
    ((NBA.length / 2 - 0.5, 7.0), "corner_three"),
    ((NBA.length / 2 - 0.5, -7.0), "corner_three"),
    ((BX - 8.0, 0.0), "above_break_three"),
    ((-3.0, 0.0), "backcourt"),
])
def test_zone_classification_nba(pt, zone):
    z, _ = classify_zone(NBA, *pt, basket=1)
    assert z == zone


def test_zone_value_and_symmetry():
    assert zone_value("corner_three") == 3 and zone_value("paint") == 2
    left, _ = classify_zone(NBA, -(BX - 8.0), 0.0, basket=0)
    assert left == "above_break_three"


def test_three_point_line_distance_matches_standard():
    for name in ("nba", "fiba", "nfhs"):
        std = get_standard(name)
        top = landmarks(std)["R_three_top"]
        assert math.isclose(std.basket_x - top[0], std.three_radius, abs_tol=1e-9)
        z_in, d_in = classify_zone(std, top[0] + 0.05, 0.0, basket=1)
        z_out, _ = classify_zone(std, top[0] - 0.05, 0.0, basket=1)
        assert z_in == "mid_range" and z_out == "above_break_three"
        assert math.isclose(d_in, std.three_radius - 0.05, abs_tol=1e-9)


def _projective():
    return np.array([[40.0, 3.0, 640.0], [-2.0, 18.0, 360.0], [0.001, 0.004, 1.0]])


def test_fit_homography_recovers_exact_mapping():
    H = _projective()
    court = np.array([[-10, -5], [10, -5], [10, 5], [-10, 5], [0, 0], [5, 2]], float)
    img = apply_homography(H, court)
    H2, rms = fit_homography(court, img)
    assert rms < 1e-3
    np.testing.assert_allclose(apply_homography(H2, [[3, -1]]), apply_homography(H, [[3, -1]]), atol=1e-6)


def test_parse_calibration_rejects_unknown_landmark():
    with pytest.raises(ValueError, match="Unknown landmark"):
        parse_calibration_points({"points": [{"landmark": "nope", "image": [1, 2]}]}, NBA)


def _frame_index(H_per_frame):
    rows = []
    for f, H in enumerate(H_per_frame):
        rec = {"frame": f, "time": f / 30.0, "scene": 0, "reg_ok": True, "ref_id": 0}
        rec.update(dict(zip(H_COLUMNS, H.reshape(-1))))
        rows.append(rec)
    return FrameIndex(pd.DataFrame(rows), 30.0)


def test_court_mapper_pools_views_through_registration():
    # Camera pans: frame f sees the reference shifted by 40 px per frame.
    court_to_ref = _projective()
    H_f_to_ref = [np.array([[1, 0, 40.0 * f], [0, 1, 0], [0, 0, 1]]) for f in range(3)]
    fi = _frame_index(H_f_to_ref)
    mapper = CourtMapper(NBA, fi)
    named = landmarks(NBA)
    right = ["R_lane_baseline_near", "R_lane_ft_near"]
    left = ["L_lane_baseline_far", "L_lane_ft_far", "center"]
    for frame, names in ((0, right), (2, left)):
        court = np.array([named[n] for n in names])
        ref = apply_homography(court_to_ref, court)
        img = ref - np.array([40.0 * frame, 0.0])
        mapper.add_view(frame, court, img)
    assert mapper.available
    probe = np.array([[4.0, -2.0]])
    img1 = apply_homography(court_to_ref, probe) - np.array([40.0, 0.0])
    np.testing.assert_allclose(mapper.to_court(1, img1), probe, atol=1e-6)


def test_court_mapper_static_requires_four_points():
    mapper = CourtMapper(NBA, None)
    with pytest.raises(ValueError):
        mapper.add_view(0, [[0, 0], [1, 1], [2, 0]], [[0, 0], [1, 1], [2, 0]])
