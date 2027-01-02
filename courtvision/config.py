"""Typed configuration for the whole pipeline.

Every tunable parameter lives here with a documented default. A run can be
customised with a YAML/JSON file (``--config``) whose structure mirrors these
dataclasses, plus a few common CLI overrides. The effective configuration is
written to the output folder so every result is reproducible.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class ModelsConfig:
    # Each entry is a checkpoint path, an Ultralytics model name, "auto"
    # (search the known project locations, see courtvision/assets.py) or "none".
    ball: str = "auto"
    person: str = "auto"
    hoop: str = "auto"
    device: str = "cpu"
    imgsz: int = 960
    ball_conf: float = 0.05
    person_conf: float = 0.20
    hoop_conf: float = 0.20
    half: bool = False
    # Optional explicit class-name overrides, e.g. {"basketball": "ball"}.
    class_map: dict[str, str] = field(default_factory=dict)
    # Text prompts used only when a YOLOE / YOLO-World model is configured.
    prompts: dict[str, list[str]] = field(default_factory=lambda: {
        "ball": ["basketball"],
        "hoop": ["basketball hoop"],
        "person": ["person"],
    })


@dataclass
class DetectionConfig:
    backend: str = "yolo"            # "yolo" | "color" (synthetic footage only)
    ball_stride: int = 1
    person_stride: int = 1
    hoop_stride: int = 3
    max_ball_candidates: int = 8
    min_ball_radius_px: float = 2.0
    max_ball_radius_frac: float = 0.08   # of frame height
    min_ball_aspect: float = 0.45
    verify_ball: bool = True
    team_feature_stride: int = 3
    min_person_height_frac: float = 0.06  # of frame height


@dataclass
class SceneConfig:
    enabled: bool = True
    # A cut is declared when both soft thresholds are crossed, or either hard one.
    diff_threshold: float = 32.0
    hist_threshold: float = 0.55
    hard_diff_threshold: float = 55.0
    hard_hist_threshold: float = 0.30
    min_scene_frames: int = 8


@dataclass
class CameraConfig:
    registration: bool = True
    proc_width: int = 640
    max_features: int = 2000
    min_inliers: int = 30
    min_inlier_ratio: float = 0.25
    new_keyframe_overlap: float = 0.55   # new keyframe when overlap with the active one drops below
    max_scale_change: float = 1.35       # per-frame zoom sanity bound
    overlay_mask: bool = True            # auto-mask static broadcast graphics
    # Post-processing (not part of the detection cache key): join references
    # started after registration losses into one coordinate system.
    link_references: bool = True
    link_samples: int = 24               # frames sampled per reference
    link_min_inliers: int = 40
    link_max_scale: float = 4.0          # zoom difference allowed between linked frames


@dataclass
class BallTrackConfig:
    max_gap_s: float = 0.20              # max gap bridged inside a tracklet
    max_speed_fw_per_s: float = 3.0      # gate: frame-widths per second
    min_tracklet_points: int = 3
    link_max_gap_s: float = 0.6          # gap allowed when linking tracklets
    interp_max_gap_s: float = 0.25       # gaps <= this are filled and flagged "interpolated"
    min_det_score: float = 0.10
    chain_min_score: float = 0.50        # points scoring below this weaken the ball path
    static_suppress_s: float = 3.0       # detections static this long are treated as clutter
    stationary_s: float = 0.4            # motionless + untouched this long = clutter
    static_radius_px: float = 3.0
    # Camera-compensated motion candidates for the ball in flight (detection/motion.py),
    # computed once after detection and cached. Experimental and slow on CPU
    # (~2x real time at 480p): off by default.
    motion_candidates: str = "off"       # off | on | auto (auto = on with the YOLO backend)


@dataclass
class PlayerTrackConfig:
    high_thresh: float = 0.45
    low_thresh: float = 0.15
    new_track_thresh: float = 0.50
    match_iou: float = 0.20
    second_match_iou: float = 0.40
    track_buffer_s: float = 1.5
    min_hits: int = 3
    min_track_s: float = 0.5
    stitch: bool = True                  # post-hoc tracklet stitching by colour + motion
    stitch_max_gap_s: float = 2.5
    stitch_max_speed_bh_per_s: float = 3.5  # body heights / s (~7 m/s for a 2 m player)


@dataclass
class HoopConfig:
    min_board_size_px: float = 20.0
    min_hoop_width_px: float = 8.0
    confirm_frames: int = 3
    max_missed_s: float = 1.0
    smoothing: float = 0.35
    max_hoops: int = 2
    cluster_radius_rim: float = 2.0      # registration-space clustering radius, in rim widths
    min_cluster_detections: int = 5
    # Manual seeds: [{"frame": 1200, "box": [x1, y1, x2, y2]}]
    seeds: list[dict] = field(default_factory=list)
    # Seeds are found again in frames sampled every seed_match_step_s by direct
    # image matching (local, drift-free); each frame then takes the hoop from
    # the nearest such observation within seed_max_gap_s.
    seed_match_step_s: float = 0.25
    seed_match_min_inliers: int = 40
    seed_max_gap_s: float = 5.0
    rim_width_m: float = 0.48            # outer rim width incl. ring


@dataclass
class TeamConfig:
    n_clusters: int = 3
    min_track_samples: int = 4
    # {"A": "Hazen", "B": "Harwood"} after inspecting colours, or map by colour:
    names: dict[str, str] = field(default_factory=dict)
    # Optional reference colours (hex) to name clusters deterministically.
    colors: dict[str, str] = field(default_factory=dict)


@dataclass
class ShotConfig:
    min_rise_frac: float = 0.03          # apex rise, fraction of frame height
    min_fall_frac: float = 0.015
    min_flight_points: int = 5
    max_flight_s: float = 2.6
    near_rim_widths: float = 2.6         # ball must come this close (in rim widths)
    above_rim_widths: float = 0.4        # ball must be seen above the rim before approach
    release_search_s: float = 1.6
    reach_body_heights: float = 0.55     # ball-to-player distance that counts as "in hands"
    outcome_window_s: float = 1.6
    min_outcome_points: int = 2
    dedup_s: float = 1.0
    outcome_min_confidence: float = 0.6
    count_candidates_without_hoop: bool = False


@dataclass
class PossessionConfig:
    reach_body_heights: float = 0.55
    min_hold_s: float = 0.15
    smooth_s: float = 0.30
    rebound_window_s: float = 5.0
    rebound_min_hold_s: float = 0.3      # a rebounder must keep the ball this long
    possession_change_s: float = 0.8


@dataclass
class CourtConfig:
    standard: str = "nba"                # nba | fiba | ncaa | nfhs
    calibration: str | None = None       # path to calibration JSON
    estimate_without_calibration: bool = True


@dataclass
class GameConfig:
    # [{"name": "Q1", "start": 0.0, "end": 720.0}] in video seconds.
    periods: list[dict] = field(default_factory=list)
    initial_score: dict[str, int] = field(default_factory=dict)
    unknown_shot_value: int = 2
    min_run_points: int = 6


@dataclass
class OutputConfig:
    annotated_video: bool = True
    video_scale: float = 1.0
    shot_clips: bool = False
    clip_pre_s: float = 2.0
    clip_post_s: float = 2.0
    charts: bool = True
    html: bool = True


@dataclass
class Config:
    models: ModelsConfig = field(default_factory=ModelsConfig)
    detection: DetectionConfig = field(default_factory=DetectionConfig)
    scene: SceneConfig = field(default_factory=SceneConfig)
    camera: CameraConfig = field(default_factory=CameraConfig)
    ball: BallTrackConfig = field(default_factory=BallTrackConfig)
    players: PlayerTrackConfig = field(default_factory=PlayerTrackConfig)
    hoop: HoopConfig = field(default_factory=HoopConfig)
    teams: TeamConfig = field(default_factory=TeamConfig)
    shots: ShotConfig = field(default_factory=ShotConfig)
    possession: PossessionConfig = field(default_factory=PossessionConfig)
    court: CourtConfig = field(default_factory=CourtConfig)
    game: GameConfig = field(default_factory=GameConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    start_s: float | None = None
    end_s: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    def section_hash(self, *sections: str) -> str:
        """Stable hash of selected sections, used to invalidate stage caches."""
        data = self.to_dict()
        payload = {name: data[name] for name in sections}
        raw = json.dumps(payload, sort_keys=True, default=str).encode()
        return hashlib.sha1(raw).hexdigest()[:16]


class ConfigError(ValueError):
    pass


def _merge_into(obj: Any, values: dict[str, Any], path: str = "") -> None:
    if not isinstance(values, dict):
        raise ConfigError(f"Section '{path or 'root'}' must be a mapping")
    known = {f.name: f for f in dataclasses.fields(obj)}
    for key, value in values.items():
        where = f"{path}.{key}" if path else key
        if key not in known:
            raise ConfigError(f"Unknown configuration key: '{where}'")
        current = getattr(obj, key)
        if dataclasses.is_dataclass(current):
            _merge_into(current, value, where)
        else:
            setattr(obj, key, value)


def config_from_dict(values: dict[str, Any] | None) -> Config:
    cfg = Config()
    if values:
        _merge_into(cfg, values)
    validate_config(cfg)
    return cfg


def load_config(path: str | Path | None) -> Config:
    if path is None:
        return config_from_dict(None)
    path = Path(path)
    if not path.exists():
        raise ConfigError(f"Config file not found: {path}")
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() in {".yaml", ".yml"}:
        import yaml

        values = yaml.safe_load(text) or {}
    else:
        values = json.loads(text) if text.strip() else {}
    return config_from_dict(values)


def validate_config(cfg: Config) -> None:
    problems = []
    for name in ("ball_stride", "person_stride", "hoop_stride", "team_feature_stride"):
        if int(getattr(cfg.detection, name)) < 1:
            problems.append(f"detection.{name} must be >= 1")
    if cfg.detection.backend not in {"yolo", "color"}:
        problems.append("detection.backend must be 'yolo' or 'color'")
    if cfg.court.standard not in {"nba", "fiba", "ncaa", "nfhs"}:
        problems.append("court.standard must be one of nba, fiba, ncaa, nfhs")
    if cfg.game.unknown_shot_value not in (2, 3):
        problems.append("game.unknown_shot_value must be 2 or 3")
    if cfg.start_s is not None and cfg.end_s is not None and cfg.end_s <= cfg.start_s:
        problems.append("end_s must be greater than start_s")
    for p in cfg.game.periods:
        if not {"name", "start", "end"} <= set(p):
            problems.append(f"period {p} needs name/start/end")
        elif float(p["end"]) <= float(p["start"]):
            problems.append(f"period {p['name']} ends before it starts")
    for seed in cfg.hoop.seeds:
        if "frame" not in seed or len(seed.get("box", [])) != 4:
            problems.append(f"hoop seed {seed} needs 'frame' and 4-value 'box'")
    if int(cfg.camera.link_samples) < 2:
        problems.append("camera.link_samples must be >= 2")
    if float(cfg.camera.link_max_scale) < 1.0:
        problems.append("camera.link_max_scale must be >= 1")
    if isinstance(cfg.ball.motion_candidates, bool):          # YAML reads bare on/off as booleans
        cfg.ball.motion_candidates = "on" if cfg.ball.motion_candidates else "off"
    if cfg.ball.motion_candidates not in {"auto", "on", "off"}:
        problems.append("ball.motion_candidates must be auto, on or off")
    if problems:
        raise ConfigError("; ".join(problems))
