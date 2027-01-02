"""Command-line interface.

    courtvision analyze game.mp4 --out results/game [options]
    courtvision report results/game              # re-run analysis stages on cached detections
    courtvision calibrate game.mp4 --frame 1200 --out calib.json
    courtvision synth samples/synth --seconds 90 --analyze
    courtvision doctor
    courtvision eval-detector --images ... --labels ... NAME=weights.pt
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

from courtvision import __version__
from courtvision.config import ConfigError, load_config

log = logging.getLogger("courtvision")


class Progress:
    """Throttled progress lines on stderr."""

    def __init__(self):
        self.last = {}

    def __call__(self, stage: str, done: int, total: int, msg: str = "") -> None:
        now = time.time()
        if total and done < total and now - self.last.get(stage, 0) < 5:
            return
        self.last[stage] = now
        pct = f"{100.0 * done / total:5.1f}%" if total else f"{done}"
        print(f"  [{stage}] {pct} ({done}/{total}) {msg}", file=sys.stderr, flush=True)


def _parse_periods(text: str) -> list[dict]:
    p = Path(text)
    if p.exists():
        return json.loads(p.read_text())
    out = []
    for part in text.split(","):
        name, rng = part.split(":")
        a, b = rng.split("-")
        out.append({"name": name.strip(), "start": float(a), "end": float(b)})
    return out


def _apply_overrides(cfg, a) -> None:
    if getattr(a, "device", None):
        cfg.models.device = a.device
    if getattr(a, "backend", None):
        cfg.detection.backend = a.backend
    for role in ("ball", "hoop", "person"):
        v = getattr(a, f"{role}_model", None)
        if v:
            setattr(cfg.models, role, v)
    if getattr(a, "imgsz", None):
        cfg.models.imgsz = a.imgsz
    if getattr(a, "start", None) is not None:
        cfg.start_s = a.start
    if getattr(a, "end", None) is not None:
        cfg.end_s = a.end
    if getattr(a, "calibration", None):
        cfg.court.calibration = a.calibration
    if getattr(a, "standard", None):
        cfg.court.standard = a.standard
    if getattr(a, "stride", None):
        cfg.detection.ball_stride = cfg.detection.person_stride = a.stride
    if getattr(a, "no_video", False):
        cfg.output.annotated_video = False
    if getattr(a, "video_scale", None):
        cfg.output.video_scale = a.video_scale
    if getattr(a, "clips", False):
        cfg.output.shot_clips = True
    if getattr(a, "team_names", None):
        for part in a.team_names.split(","):
            k, v = part.split("=", 1)
            cfg.teams.names[k.strip().upper()] = v.strip()
    if getattr(a, "periods", None):
        cfg.game.periods = _parse_periods(a.periods)
    if getattr(a, "initial_score", None):
        sa, sb = a.initial_score.split(":")
        cfg.game.initial_score = {"A": int(sa), "B": int(sb)}
    for seed in getattr(a, "hoop_seed", None) or []:
        frame, box = seed.split(":")
        cfg.hoop.seeds.append({"frame": int(frame), "box": [float(v) for v in box.split(",")]})
    if getattr(a, "no_registration", False):
        cfg.camera.registration = False


def _print_summary(out: Path, summary: dict) -> None:
    stats_path = out / "stats.json"
    print("\nCourtVision finished.")
    for stage, v in summary["stages"].items():
        print(f"  {stage:<7} {v['seconds']:8.1f}s")
    if stats_path.exists():
        stats = json.loads(stats_path.read_text())
        names = stats["team_names"]
        f = stats["game_flow"]["final_score"]
        for warning in stats.get("caveats", []):
            if warning.startswith(("NO HOOP", "THE BALL")):
                print(f"\n  WARNING: {warning}")
        print(f"\n  Video-derived score: {names['A']} {f['A']} - {f['B']} {names['B']}  (field goals only)")
        for T in ("A", "B"):
            t = stats["teams"][T]
            fg = "n/a" if t["fg_pct"] is None else f"{t['fg_pct']:.1f}%"
            unknown = t.get("fg_outcome_unknown") or 0
            if unknown:
                fg += f" of decided, {unknown} unknown"
            print(f"  {names[T]:<12} FG {t['fgm']}/{t['fga']} ({fg})  3P {t['three_pm']}/{t['three_pa']}  "
                  f"OREB {t['oreb']} DREB {t['dreb']}  paint {t['paint_points']}  2nd-chance {t['second_chance_points']}")
    report = out / "report.html"
    if report.exists():
        print(f"\n  Report: {report.resolve()}")
    video = out / "annotated.mp4"
    if video.exists():
        print(f"  Annotated video: {video.resolve()}")


def cmd_analyze(a) -> int:
    from courtvision.pipeline import Pipeline, STAGES

    cfg = load_config(a.config)
    _apply_overrides(cfg, a)
    from courtvision.config import validate_config

    validate_config(cfg)
    out = Path(a.out) if a.out else Path("results") / Path(a.video).stem
    stages = a.stages.split(",") if a.stages else list(STAGES)
    pipe = Pipeline(a.video, out, cfg, force=a.force, progress=Progress())
    print(f"CourtVision {__version__}: analysing {a.video} -> {out}")
    info = pipe.info
    print(f"  {info.width}x{info.height} @ {info.fps:.2f} fps, frames {info.start_frame}-{(info.end_frame or info.frame_count) - 1}")
    summary = pipe.run(stages)
    _print_summary(out, summary)
    return 0


def cmd_report(a) -> int:
    from courtvision.config import config_from_dict
    from courtvision.pipeline import DETECT_SECTIONS, Pipeline

    out = Path(a.results)
    cfg_path = out / "config.json"
    if not cfg_path.exists() or not (out / "detections.csv.gz").exists():
        print(f"error: {out} does not contain a previous analysis (config.json/detections.csv.gz)", file=sys.stderr)
        return 2
    cached = json.loads(cfg_path.read_text())
    if a.config:
        # New analysis settings, but keep the detection settings so the cache stays valid.
        merged = load_config(a.config).to_dict()
        merged.update({k: cached[k] for k in DETECT_SECTIONS})
        cfg = config_from_dict(merged)
    else:
        cfg = config_from_dict(cached)
    _apply_overrides(cfg, a)
    video = a.video
    summary_path = out / "run_summary.json"
    if not video and summary_path.exists():
        video = json.loads(summary_path.read_text())["video"]["path"]
    if not video or not Path(video).exists():
        print("error: original video not found; pass --video PATH", file=sys.stderr)
        return 2
    pipe = Pipeline(video, out, cfg, progress=Progress())
    if not pipe.detection_cached():
        print("error: cached detections do not match this video/configuration; use 'analyze'", file=sys.stderr)
        return 2
    stages = ["events", "stats", "render"] if a.skip_tracking else ["track", "events", "stats", "render"]
    summary = pipe.run(stages)
    _print_summary(out, summary)
    return 0


def cmd_doctor(a) -> int:
    from courtvision.assets import doctor_report

    cfg = load_config(a.config) if a.config else None
    rows = doctor_report(cfg)
    width = max(len(r[0]) for r in rows)
    bad = False
    for item, status, detail in rows:
        print(f"  {item:<{width}}  {status:<9} {detail}")
        bad |= status == "MISSING" and item in ("cv2", "numpy", "pandas", "scipy", "matplotlib")
    print("\nNotes:\n  * 'fallback' ball model: COCO sports-ball class with orange/shape verification (weaker).\n"
          "  * Missing hoop model: shot detection needs hoop positions. Provide models/hoop.pt, the project checkpoint\n"
          "    full_video_analyzer/runs/detect/train-2/weights/best.pt, or --hoop-seed FRAME:x1,y1,x2,y2.")
    return 1 if bad else 0


def cmd_calibrate(a) -> int:
    from courtvision.calibrate import calibrate_interactive, calibrate_from_points

    if a.points:
        return calibrate_from_points(a.video, a.frame, a.points, a.out, a.standard, a.preview)
    return calibrate_interactive(a.video, a.frame, a.out, a.standard)


def cmd_synth(a) -> int:
    from courtvision.synthetic.generator import SyntheticSpec, generate

    out = Path(a.out)
    spec = SyntheticSpec(seconds=a.seconds, fps=a.fps, seed=a.seed, pan=not a.static_camera)
    print(f"Rendering synthetic game ({a.seconds}s) to {out} ...")
    gt = generate(out, spec)
    print(f"  ground truth: {len(gt['shots'])} shots, {len(gt['rebounds'])} rebounds, final {gt['final_score']}")
    if not a.analyze:
        return 0
    from courtvision.config import Config
    from courtvision.pipeline import Pipeline
    from courtvision.synthetic.evaluate import (load_ground_truth, match_tracks_to_gt, score_ball_track,
                                                score_events, score_hoops, score_player_tracks)

    cfg = Config()
    cfg.detection.backend = "color"
    cfg.court.calibration = str(out / "calibration.json")
    cfg.teams.names = {"A": spec.team_names[0], "B": spec.team_names[1]}
    pipe = Pipeline(out / "game.mp4", out / "analysis", cfg, progress=Progress())
    pipe.run()
    g = load_ground_truth(out)
    r = pipe.results
    scores = {
        "ball": score_ball_track(r["ball"], g["ball"]),
        "players": score_player_tracks(r["tracks"], g["players_df"]),
        "hoops": score_hoops(r["hoops"], g["hoops"]),
        "events": score_events(r["shots"], r["rebounds"], g, match_tracks_to_gt(r["tracks"], g["players_df"]), pipe.info.fps),
        "gt_final_score": g["final_score"],
        "detected_final_score": r["stats"]["game_flow"]["final_score"],
    }
    (out / "analysis" / "ground_truth_scores.json").write_text(json.dumps(scores, indent=2, default=str))
    ev = {k: v for k, v in scores["events"].items() if k != "details"}
    print(json.dumps({"ball": scores["ball"], "events": ev, "gt_score": g["final_score"],
                      "detected_score": scores["detected_final_score"]}, indent=1, default=str))
    return 0


def cmd_eval_detector(a) -> int:
    from courtvision.evaluation import evaluate_detectors

    rows = evaluate_detectors(Path(a.images), Path(a.labels), a.models, a.imgsz, a.device, a.pattern)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    import csv

    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    for row in rows:
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()})
    return 0


def cmd_add_detections(a) -> int:
    from courtvision.config import config_from_dict
    from courtvision.detection.runner import run_supplementary
    from courtvision.detection.yolo import SingleModelDetector
    from courtvision.pipeline import Pipeline, write_json

    out = Path(a.results)
    if not (out / "detections.csv.gz").exists():
        print(f"error: {out} has no detections; run 'analyze' first", file=sys.stderr)
        return 2
    cfg = config_from_dict(json.loads((out / "config.json").read_text()))
    if a.device:
        cfg.models.device = a.device
    if a.imgsz:
        cfg.models.imgsz = a.imgsz
    labels = {x.strip() for x in a.labels.split(",")}
    for lab in labels:
        setattr(cfg.models, {"hoop": "hoop_conf", "backboard": "hoop_conf", "ball": "ball_conf",
                             "person": "person_conf"}[lab], a.conf)
    if a.prompt:
        for lab in labels:
            cfg.models.prompts[lab] = [a.prompt]
    video = a.video or json.loads((out / "run_summary.json").read_text())["video"]["path"]
    pipe = Pipeline(video, out, cfg)
    if not pipe.detection_cached():
        print("error: cached detections do not match this video/configuration", file=sys.stderr)
        return 2
    detector = SingleModelDetector(cfg, a.model, labels)
    print(f"Adding {sorted(detector.available)} detections from {a.model} every {a.stride} frames ...")
    result = run_supplementary(pipe.info, out, detector, labels, a.stride, Progress())
    pipe.manifest.setdefault("detect", {}).setdefault("supplements", []).append(
        {"model": a.model, "labels": sorted(labels), **result})
    write_json(pipe.manifest_path, pipe.manifest)
    print(f"  added {result['added']} detections {result['by_label']}. Re-run: courtvision report {out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="courtvision", description="Basketball video analytics.")
    p.add_argument("--version", action="version", version=f"courtvision {__version__}")
    p.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    sub = p.add_subparsers(dest="command", required=True)

    def common(sp):
        sp.add_argument("--config", help="YAML/JSON configuration file")
        sp.add_argument("--calibration", help="court calibration JSON (enables zones, charts, movement)")
        sp.add_argument("--standard", choices=["nba", "fiba", "ncaa", "nfhs"], help="court dimensions")
        sp.add_argument("--team-names", help="e.g. 'A=Hazen,B=Harwood' (A = lighter jersey by default)")
        sp.add_argument("--periods", help="'Q1:0-720,Q2:720-1440' (video seconds) or a JSON file")
        sp.add_argument("--initial-score", help="score at the start of the analysed window, 'A:B'")
        sp.add_argument("--no-video", action="store_true", help="skip the annotated video")
        sp.add_argument("--video-scale", type=float, help="annotated video scale factor (e.g. 0.5)")
        sp.add_argument("--clips", action="store_true", help="also write a short clip per shot attempt")

    a = sub.add_parser("analyze", help="analyse a basketball video end to end")
    a.add_argument("video")
    a.add_argument("--out", help="output folder (default results/<video name>)")
    common(a)
    a.add_argument("--device", help="cpu, cuda, cuda:0, mps ...")
    a.add_argument("--backend", choices=["yolo", "color"], help="detector backend ('color' = synthetic footage only)")
    a.add_argument("--ball-model", help="ball checkpoint, 'auto' or 'none'")
    a.add_argument("--hoop-model", help="hoop checkpoint, 'auto' or 'none'")
    a.add_argument("--person-model", help="person checkpoint (default COCO yolo11n)")
    a.add_argument("--imgsz", type=int, help="YOLO inference size")
    a.add_argument("--stride", type=int, help="run ball/person detection every N frames")
    a.add_argument("--start", type=float, help="analyse from this time (s)")
    a.add_argument("--end", type=float, help="analyse until this time (s)")
    a.add_argument("--hoop-seed", action="append", help="manual hoop box 'FRAME:x1,y1,x2,y2' (repeatable)")
    a.add_argument("--no-registration", action="store_true", help="disable camera registration")
    a.add_argument("--stages", help="comma-separated subset of detect,track,events,stats,render")
    a.add_argument("--force", action="store_true", help="ignore cached detections")
    a.set_defaults(func=cmd_analyze)

    r = sub.add_parser("report", help="re-run analysis/report on cached detections")
    r.add_argument("results")
    r.add_argument("--video", help="original video (if moved)")
    common(r)
    r.add_argument("--hoop-seed", action="append")
    r.add_argument("--skip-tracking", action="store_true", help="reuse cached tracks too")
    r.set_defaults(func=cmd_report)

    c = sub.add_parser("calibrate", help="create a court calibration for a frame")
    c.add_argument("video")
    c.add_argument("--frame", type=int, required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--standard", default="nba", choices=["nba", "fiba", "ncaa", "nfhs"])
    c.add_argument("--points", help="JSON list of {landmark|court, image} pairs (non-interactive)")
    c.add_argument("--preview", help="write a PNG showing the fitted court over the frame")
    c.set_defaults(func=cmd_calibrate)

    s = sub.add_parser("synth", help="render a synthetic game with ground truth (and optionally analyse it)")
    s.add_argument("out")
    s.add_argument("--seconds", type=float, default=60.0)
    s.add_argument("--fps", type=float, default=30.0)
    s.add_argument("--seed", type=int, default=7)
    s.add_argument("--static-camera", action="store_true")
    s.add_argument("--analyze", action="store_true", help="run the pipeline and score it against ground truth")
    s.set_defaults(func=cmd_synth)

    d = sub.add_parser("doctor", help="check dependencies and model files")
    d.add_argument("--config")
    d.set_defaults(func=cmd_doctor)

    x = sub.add_parser("add-detections", help="append detections from an extra model (e.g. a hoop model) to a run")
    x.add_argument("results")
    x.add_argument("--model", required=True, help="checkpoint, OpenVINO folder, or YOLOE/YOLO-World weights")
    x.add_argument("--labels", default="hoop,backboard", help="canonical labels to take from the model")
    x.add_argument("--stride", type=int, default=15, help="run on every Nth frame")
    x.add_argument("--conf", type=float, default=0.15)
    x.add_argument("--prompt", help="text prompt for open-vocabulary models (e.g. 'basketball hoop')")
    x.add_argument("--imgsz", type=int)
    x.add_argument("--device")
    x.add_argument("--video")
    x.set_defaults(func=cmd_add_detections)

    e = sub.add_parser("eval-detector", help="compare detector checkpoints on YOLO-labelled images")
    e.add_argument("--images", required=True)
    e.add_argument("--labels", required=True)
    e.add_argument("--imgsz", type=int, default=960)
    e.add_argument("--device", default="cpu")
    e.add_argument("--pattern", default="*.jpg")
    e.add_argument("--out", default="detector_metrics.csv")
    e.add_argument("models", nargs="+", help="NAME=CHECKPOINT")
    e.set_defaults(func=cmd_eval_detector)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s", datefmt="%H:%M:%S")
    for noisy in ("ultralytics", "matplotlib", "PIL"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    try:
        return int(args.func(args) or 0)
    except (ConfigError, FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130
    except Exception as exc:
        from courtvision.pipeline import PipelineError
        from courtvision.video import VideoError

        if isinstance(exc, (PipelineError, VideoError, RuntimeError)):
            print(f"error: {exc}", file=sys.stderr)
            if args.verbose:
                raise
            return 1
        raise


if __name__ == "__main__":
    sys.exit(main())
