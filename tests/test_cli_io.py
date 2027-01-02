import json

import numpy as np
import pandas as pd
import pytest

from courtvision.cli import main
from courtvision.detection.base import canonical_label
from courtvision.detection.store import load_detections, save_detections
from courtvision.detection.verification import jersey_descriptor, orange_support, size_support


@pytest.mark.parametrize("name,label", [
    ("sports ball", "ball"), ("basketball", "ball"), ("Ball", "ball"), ("hoop", "hoop"), ("basketball hoop", "hoop"),
    ("rim", "hoop"), ("backboard", "backboard"), ("person", "person"), ("Made Basket", None), ("car", None),
])
def test_class_name_mapping(name, label):
    assert canonical_label(name) == label


def test_detection_store_round_trip_tolerates_missing_optional_columns(tmp_path):
    df = pd.DataFrame([(3, "ball", 1, 2, 3, 4, 0.5, "m", 0.2, 0.3, 0.9)],
                      columns=["frame", "label", "x1", "y1", "x2", "y2", "conf", "source", "orange", "shape", "size"])
    save_detections(df, tmp_path)
    back = load_detections(tmp_path)
    assert back.iloc[0]["size"] == pytest.approx(0.9)
    legacy = df.drop(columns=["size"])
    legacy.to_csv(tmp_path / "detections.csv.gz", index=False)
    assert np.isnan(load_detections(tmp_path).iloc[0]["size"])


def test_visual_evidence_functions():
    img = np.zeros((60, 60, 3), np.uint8)
    img[20:40, 20:40] = (20, 110, 240)                  # orange square
    assert orange_support(img, (20, 20, 40, 40)) == pytest.approx(1.0)
    assert orange_support(img, (0, 0, 15, 15)) == 0.0
    assert size_support(6.0, [100, 100]) == pytest.approx(1.0)
    assert size_support(2.0, [100, 100]) < 0.05
    assert np.isnan(size_support(6.0, []))
    person = np.zeros((100, 40, 3), np.uint8)
    person[15:55, 8:32] = (240, 240, 240)
    feat, color = jersey_descriptor(person, (0, 0, 40, 100))
    assert feat.sum() == pytest.approx(1.0) and feat[3] > 0.9   # brightest achromatic bin


def test_cli_doctor_runs(capsys):
    assert main(["doctor"]) in (0, 1)
    assert "person model" in capsys.readouterr().out


def test_cli_reports_missing_video(tmp_path, capsys):
    assert main(["analyze", str(tmp_path / "missing.mp4"), "--out", str(tmp_path / "o")]) != 0
    assert "not found" in capsys.readouterr().err.lower()


def test_cli_rejects_bad_config(tmp_path, capsys):
    cfg = tmp_path / "bad.yaml"
    cfg.write_text("shots:\n  typo: 1\n")
    video = tmp_path / "v.mp4"
    video.write_bytes(b"not a video")
    assert main(["analyze", str(video), "--config", str(cfg)]) == 2
    assert "typo" in capsys.readouterr().err


def test_calibrate_from_points_writes_file(tmp_path):
    from courtvision.analysis.court import get_standard, landmarks
    from courtvision.calibrate import calibrate_from_points
    from courtvision.geometry import apply_homography

    std = get_standard("nba")
    H = np.array([[30.0, 2.0, 640.0], [1.0, 15.0, 360.0], [0.0005, 0.002, 1.0]])
    names = ["R_lane_baseline_near", "R_lane_baseline_far", "R_lane_ft_near", "R_lane_ft_far", "center"]
    pts = [{"landmark": n, "image": apply_homography(H, [landmarks(std)[n]])[0].tolist()} for n in names]
    out = tmp_path / "cal.json"
    assert calibrate_from_points("unused.mp4", 10, json.dumps(pts), str(out), "nba", None) == 0
    data = json.loads(out.read_text())
    assert data["views"][0]["frame"] == 10 and len(data["views"][0]["points"]) == 5
