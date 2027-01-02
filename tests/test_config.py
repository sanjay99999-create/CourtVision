import json

import numpy as np
import pytest

from courtvision.config import ConfigError, Config, config_from_dict, load_config


def test_yaml_overrides_merge_into_defaults(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("models:\n  device: cuda\n  imgsz: 1280\nshots:\n  near_rim_widths: 3.0\n")
    cfg = load_config(p)
    assert cfg.models.device == "cuda"
    assert cfg.models.imgsz == 1280
    assert cfg.shots.near_rim_widths == 3.0
    assert cfg.ball.max_gap_s == Config().ball.max_gap_s


def test_unknown_key_is_rejected():
    with pytest.raises(ConfigError, match="shots.not_a_setting"):
        config_from_dict({"shots": {"not_a_setting": 1}})


@pytest.mark.parametrize("values", [
    {"detection": {"ball_stride": 0}},
    {"court": {"standard": "wnba"}},
    {"start_s": 10, "end_s": 5},
    {"game": {"periods": [{"name": "Q1", "start": 10, "end": 5}]}},
    {"hoop": {"seeds": [{"frame": 1, "box": [1, 2, 3]}]}},
])
def test_invalid_values_are_reported(values):
    with pytest.raises(ConfigError):
        config_from_dict(values)


def test_section_hash_changes_only_with_section():
    a, b = Config(), Config()
    b.shots.near_rim_widths = 9
    assert a.section_hash("models", "detection") == b.section_hash("models", "detection")
    assert a.section_hash("shots") != b.section_hash("shots")


def test_json_config(tmp_path):
    p = tmp_path / "c.json"
    p.write_text(json.dumps({"teams": {"names": {"A": "Home"}}}))
    assert load_config(p).teams.names == {"A": "Home"}
    assert np.isclose(load_config(None).hoop.rim_width_m, 0.48)


def test_shipped_example_config_is_valid():
    from pathlib import Path

    cfg = load_config(Path(__file__).resolve().parent.parent / "configs" / "example.yaml")
    assert cfg.teams.names == {"A": "Home", "B": "Away"} and cfg.court.standard == "nba"
