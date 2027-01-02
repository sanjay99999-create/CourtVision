"""End-to-end: render a synthetic game, analyse the video, score against ground truth."""

import json

import pytest

from courtvision.config import Config
from courtvision.pipeline import Pipeline
from courtvision.synthetic.evaluate import load_ground_truth, match_tracks_to_gt, score_events
from courtvision.synthetic.generator import SyntheticSpec, generate


@pytest.mark.slow
def test_synthetic_game_end_to_end(tmp_path):
    spec = SyntheticSpec(seconds=36, fps=30, seed=11, width=960, height=540)
    gt = generate(tmp_path, spec)
    assert len(gt["shots"]) >= 2

    cfg = Config()
    cfg.detection.backend = "color"
    cfg.court.calibration = str(tmp_path / "calibration.json")
    cfg.output.video_scale = 0.5
    out = tmp_path / "analysis"
    pipe = Pipeline(tmp_path / "game.mp4", out, cfg)
    summary = pipe.run()

    for name in ("report.html", "stats.json", "events.json", "shots.csv", "annotated.mp4", "summary.md",
                 "charts/team_dashboard.png"):
        assert (out / name).exists(), name
    stats = json.loads((out / "stats.json").read_text())
    assert stats["data_quality"]["court_calibrated"]

    g = load_ground_truth(tmp_path)
    r = pipe.results
    ev = score_events(r["shots"], r["rebounds"], g, match_tracks_to_gt(r["tracks"], g["players_df"]), spec.fps)
    assert ev["shot_recall"] >= 0.75 and ev["shot_precision"] >= 0.75
    assert ev["outcome_accuracy_when_decided"] >= 0.75
    assert ev["team_accuracy"] >= 0.75

    # Second run reuses the cached detections.
    again = Pipeline(tmp_path / "game.mp4", out, cfg)
    assert again.detection_cached()
    assert summary["stages"]["detect"]["seconds"] > again.run(["detect"])["stages"]["detect"]["seconds"]
