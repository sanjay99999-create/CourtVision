"""End-to-end orchestration of the CourtVision stages.

Stages: detect -> track -> events -> stats -> render. Detection (the only
expensive stage) is cached in the output folder and reused when the video
and the detection-relevant configuration are unchanged, so analysis
parameters can be tuned and re-run in seconds.
"""

from __future__ import annotations

import hashlib
import json
import logging
import shutil
import time
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from courtvision import __version__
from courtvision.analysis.court import CourtMapper, get_standard
from courtvision.analysis.possession import (
    ball_holders, detect_rebounds, holder_runs, mark_second_chance, possession_segments,
)
from courtvision.analysis.shots import ShotAnalyzer
from courtvision.analysis.teams import TeamResolver, assign_teams, fit_team_model, sample_teams, stitch_tracks
from courtvision.config import Config
from courtvision.detection.store import load_detections, load_features, load_frames
from courtvision.entities import VideoInfo
from courtvision.frames import FrameIndex
from courtvision.tracking.ball import BallTracker
from courtvision.tracking.hoop import HoopTracker
from courtvision.tracking.players import PlayerTracker
from courtvision.video import probe_video

log = logging.getLogger(__name__)

STAGES = ("detect", "track", "events", "stats", "render")
DETECT_SECTIONS = ("models", "detection", "scene", "camera", "start_s", "end_s")
RAW_FRAMES_FILE = "frames_raw.csv.gz"
# Bump when reference linking or hoop seed matching changes (invalidates their caches).
POST_DETECT_VERSION = 2


class PipelineError(RuntimeError):
    pass


def video_fingerprint(path: str | Path) -> dict:
    p = Path(path)
    st = p.stat()
    h = hashlib.sha1()
    with p.open("rb") as fh:
        h.update(fh.read(1 << 20))
    return {"name": p.name, "size": st.st_size, "head_sha1": h.hexdigest()}


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (set, tuple)):
        return list(o)
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"Not JSON serialisable: {type(o)}")


def write_json(path: Path, data) -> None:
    path.write_text(json.dumps(data, indent=2, default=_json_default), encoding="utf-8")


class Pipeline:
    def __init__(self, video: str | Path, out_dir: str | Path, cfg: Config, force: bool = False,
                 progress: Callable[[str, int, int, str], None] | None = None):
        self.video = Path(video)
        self.out = Path(out_dir)
        self.cfg = cfg
        self.force = force
        self.progress = progress
        self.out.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.out / "manifest.json"
        self.manifest = json.loads(self.manifest_path.read_text()) if self.manifest_path.exists() else {}
        self.info: VideoInfo = probe_video(self.video, cfg.start_s, cfg.end_s)
        self.results: dict = {}

    # ------------------------------------------------------------ helpers
    def _save_manifest(self) -> None:
        write_json(self.manifest_path, self.manifest)

    def _detection_key(self) -> dict:
        data = self.cfg.to_dict()
        sections = {k: data[k] for k in DETECT_SECTIONS}
        # Reference linking is post-processing of the registration: changing it
        # must not invalidate the (expensive) detection cache.
        sections["camera"] = {k: v for k, v in sections["camera"].items() if not k.startswith("link_")}
        payload = json.dumps(sections, sort_keys=True, default=str)
        return {"video": video_fingerprint(self.video), "config_sha1": hashlib.sha1(payload.encode()).hexdigest()[:16],
                "backend": self.cfg.detection.backend}

    def detection_cached(self) -> bool:
        cached = self.manifest.get("detect")
        if not cached or self.force:
            return False
        files = ("detections.csv.gz", "frames.csv.gz")
        return all((self.out / f).exists() for f in files) and cached.get("key") == self._detection_key()

    def _report(self, stage: str):
        if self.progress is None:
            return None
        return lambda done, total, msg="": self.progress(stage, done, total, msg)

    # ------------------------------------------------------------- stages
    def make_backend(self):
        if self.cfg.detection.backend == "color":
            from courtvision.detection.color import SyntheticColorDetector

            return SyntheticColorDetector()
        from courtvision.detection.yolo import UltralyticsBackend

        return UltralyticsBackend(self.cfg)

    def stage_detect(self) -> dict:
        from courtvision.detection.runner import run_detection

        if self.detection_cached():
            log.info("Detection cache is valid; reusing %s", self.out)
            return self.manifest["detect"]["summary"]
        backend = self.make_backend()
        summary = run_detection(self.info, self.cfg, self.out, backend, self._report("detect"))
        summary["models"] = getattr(backend, "provenance", {})
        self.manifest["detect"] = {"key": self._detection_key(), "summary": summary, "completed": time.time(),
                                   "courtvision_version": __version__}
        raw = self.out / RAW_FRAMES_FILE
        if raw.exists():
            raw.unlink()                  # registration was recomputed
        self._save_manifest()
        return summary

    def ensure_reference_links(self) -> dict | None:
        """Join camera references started after registration losses (cached post-processing).

        The un-linked registration is kept in ``frames_raw.csv.gz`` so linking
        can be redone with other settings or switched off without re-detecting.
        """
        from courtvision.analysis.camera import estimate_overlay_mask, link_references, link_samples
        from courtvision.detection.runner import sample_frames
        from courtvision.detection.store import save_frames
        from courtvision.video import read_frames

        det = self.manifest.get("detect")
        cam = self.cfg.camera
        if not det or not cam.registration:
            return None
        key = (f"v{POST_DETECT_VERSION}-{int(cam.link_references)}-{cam.link_samples}-{cam.link_min_inliers}-"
               f"{cam.link_max_scale}")
        done = det.get("reference_links")
        if done and done.get("key") == key:
            return done
        raw = self.out / RAW_FRAMES_FILE
        if raw.exists():
            frames = pd.read_csv(raw)
            frames["frame"] = frames["frame"].astype(int)
        else:
            frames = load_frames(self.out)
            shutil.copyfile(self.out / "frames.csv.gz", raw)
        report: dict = {"key": key, "applied": False}
        t0 = time.time()
        if cam.link_references:
            samples = link_samples(frames, cam.link_samples, int(round(2 * self.info.fps)))
            report["references"] = {int(r): len(v) for r, v in samples.items()}
            if len(samples) >= 2:
                log.info("Linking %d camera references ...", len(samples))
                images = read_frames(self.video, sorted({f for v in samples.values() for f in v}))
                dets = load_detections(self.out)
                persons = dets[(dets["label"] == "person") & dets["frame"].isin(list(images))]
                boxes = {int(f): g[["x1", "y1", "x2", "y2"]].to_numpy(float) for f, g in persons.groupby("frame")}
                overlay = (estimate_overlay_mask(sample_frames(self.info, 40), cam.proc_width)
                           if cam.overlay_mask else None)
                frames, rep = link_references(frames, samples, images, boxes, cam, self.info.width,
                                              self.info.height, overlay)
                report.update(rep)
                report["applied"] = bool(rep["links"])
        report["seconds"] = round(time.time() - t0, 1)
        save_frames(frames, self.out)
        det["reference_links"] = report
        self._save_manifest()
        if report["applied"]:
            log.info("Joined %d camera reference(s) into reference %s; unlinked: %s",
                     len(report["links"]), report["root"], report["unlinked"])
        return report

    def ensure_hoop_seed_matches(self) -> pd.DataFrame | None:
        """Find manual hoop seeds again across the video (cached in hoop_seed_matches.csv)."""
        from courtvision.analysis.camera import estimate_overlay_mask
        from courtvision.detection.runner import sample_frames
        from courtvision.tracking.hoop import SEED_MATCH_COLUMNS, match_seed_views

        hc, cam = self.cfg.hoop, self.cfg.camera
        if not hc.seeds or not cam.registration:
            return None
        path = self.out / "hoop_seed_matches.csv"
        key = hashlib.sha1(json.dumps([POST_DETECT_VERSION, hc.seeds, hc.seed_match_step_s, hc.seed_match_min_inliers,
                                       cam.proc_width, cam.max_features, cam.link_max_scale],
                                      sort_keys=True, default=str).encode()).hexdigest()[:16]
        det = self.manifest.setdefault("detect", {})
        if path.exists() and det.get("hoop_seed_matches", {}).get("key") == key:
            return pd.read_csv(path)
        t0 = time.time()
        step = max(1, int(round(hc.seed_match_step_s * self.info.fps)))
        log.info("Finding %d hoop seed(s) in every %d-th frame ...", len(hc.seeds), step)
        dets = load_detections(self.out)
        persons = dets[dets["label"] == "person"]
        boxes = {int(f): g[["x1", "y1", "x2", "y2"]].to_numpy(float) for f, g in persons.groupby("frame")}
        overlay = estimate_overlay_mask(sample_frames(self.info, 40), cam.proc_width) if cam.overlay_mask else None
        matches = match_seed_views(self.info, hc.seeds, boxes, cam, overlay, step, hc.seed_match_min_inliers,
                                   hc.min_hoop_width_px, self._report("hoop seeds"))
        matches[SEED_MATCH_COLUMNS].to_csv(path, index=False, float_format="%.2f")
        det["hoop_seed_matches"] = {"key": key, "rows": int(len(matches)), "seconds": round(time.time() - t0, 1),
                                    "hoops": int(matches["hoop"].nunique()) if len(matches) else 0}
        self._save_manifest()
        return matches

    def ensure_motion_candidates(self, fi: FrameIndex) -> pd.DataFrame | None:
        """Camera-compensated motion candidates for the ball in flight (cached in motion_ball.csv.gz)."""
        from courtvision.analysis.camera import estimate_overlay_mask
        from courtvision.detection.motion import run_motion_pass
        from courtvision.detection.runner import sample_frames

        mode = self.cfg.ball.motion_candidates
        if mode == "off" or (mode == "auto" and self.cfg.detection.backend != "yolo") or not self.cfg.camera.registration:
            return None
        path = self.out / "motion_ball.csv.gz"
        key = f"v{POST_DETECT_VERSION}-{self.cfg.detection.ball_stride}"
        det = self.manifest.setdefault("detect", {})
        if path.exists() and det.get("motion_candidates", {}).get("key") == key:
            return pd.read_csv(path)
        t0 = time.time()
        log.info("Computing motion candidates for the ball in flight ...")
        dets = load_detections(self.out)
        persons = {int(f): g[["x1", "y1", "x2", "y2"]].to_numpy(float)
                   for f, g in dets[dets["label"] == "person"].groupby("frame")}
        overlay = (estimate_overlay_mask(sample_frames(self.info, 40), self.cfg.camera.proc_width)
                   if self.cfg.camera.overlay_mask else None)
        motion = run_motion_pass(self.info, fi, persons, overlay, self.cfg.detection.ball_stride,
                                 progress=self._report("motion"))
        motion.to_csv(path, index=False, float_format="%.3f")
        det["motion_candidates"] = {"key": key, "rows": int(len(motion)), "seconds": round(time.time() - t0, 1)}
        self._save_manifest()
        return motion

    def stage_track(self) -> dict:
        cfg, info = self.cfg, self.info
        links = self.ensure_reference_links()
        det = load_detections(self.out)
        frames = load_frames(self.out)
        fi = FrameIndex(frames, info.fps)
        feats = load_features(self.out)
        motion = self.ensure_motion_candidates(fi)
        ball_det = det if motion is None or motion.empty else pd.concat([det, motion], ignore_index=True)
        ball, ball_q = BallTracker(cfg.ball, info, fi).track(ball_det)
        if motion is not None:
            ball_q["motion_candidates"] = int(len(motion))
        run_frames = [int(f) for f in fi.frames if (int(f) - info.start_frame) % cfg.detection.person_stride == 0]
        tracks = PlayerTracker(cfg.players, info, fi).track(det, run_frames)
        model, samples = fit_team_model(tracks, feats, cfg.teams)
        teams = assign_teams(tracks, feats, model, samples)
        tracks, remap = stitch_tracks(tracks, teams, feats, samples, cfg.players, info, fi)
        if remap:
            samples = samples.assign(track_id=samples["track_id"].map(lambda t: remap.get(int(t), int(t))))
            teams = assign_teams(tracks, feats, model, samples)
        team_samples = sample_teams(feats, model, samples)
        tracks = tracks.merge(teams[["track_id", "team"]], on="track_id", how="left")
        hoops, hoop_q = HoopTracker(cfg.hoop, info, fi).track(det, self.ensure_hoop_seed_matches())
        ball.to_csv(self.out / "ball_track.csv", index=False, float_format="%.2f")
        tracks.to_csv(self.out / "player_tracks.csv", index=False, float_format="%.2f")
        hoops.to_csv(self.out / "hoop_track.csv", index=False, float_format="%.2f")
        team_samples.to_csv(self.out / "team_samples.csv", index=False)
        team_info = {"model": model.to_dict() if model else None, "tracks": teams.to_dict(orient="records")}
        write_json(self.out / "teams.json", team_info)
        summary = {
            "ball": ball_q,
            "players": {"tracks": int(tracks["track_id"].nunique()) if len(tracks) else 0,
                        "rows": int(len(tracks)), "stitched_joins": int(sum(1 for k, v in remap.items() if k != v)),
                        "team_counts": teams["team"].value_counts().to_dict() if len(teams) else {}},
            "teams": team_info["model"],
            "hoops": hoop_q,
            "camera_reference_links": None if links is None else
            {k: links.get(k) for k in ("applied", "root", "links", "unlinked", "seconds")},
        }
        self.results.update(fi=fi, ball=ball, tracks=tracks, hoops=hoops, teams=teams, team_model=model,
                            team_samples=team_samples, ball_quality=ball_q, hoop_quality=hoop_q)
        write_json(self.out / "track_summary.json", summary)
        return summary

    def _court_mapper(self, fi: FrameIndex) -> CourtMapper | None:
        if not self.cfg.court.calibration:
            return None
        mapper = CourtMapper.from_config(self.cfg.court, fi)
        if not mapper.available:
            log.warning("Calibration could not be applied (calibrated frames not registered)")
        return mapper

    def _load_tracking(self):
        if "ball" in self.results:
            return
        info = self.info
        fi = FrameIndex(load_frames(self.out), info.fps)
        teams_json = json.loads((self.out / "teams.json").read_text())
        samples_path = self.out / "team_samples.csv"
        self.results.update(
            fi=fi,
            ball=pd.read_csv(self.out / "ball_track.csv"),
            tracks=pd.read_csv(self.out / "player_tracks.csv"),
            hoops=pd.read_csv(self.out / "hoop_track.csv"),
            teams=pd.DataFrame(teams_json["tracks"]) if teams_json["tracks"] else pd.DataFrame(columns=["track_id", "team"]),
            team_model_dict=teams_json["model"],
            team_samples=pd.read_csv(samples_path) if samples_path.exists() else pd.DataFrame(columns=["track_id", "frame", "team"]),
        )
        ts = self.out / "track_summary.json"
        if ts.exists():
            summary = json.loads(ts.read_text())
            self.results["ball_quality"] = summary.get("ball")
            self.results["hoop_quality"] = summary.get("hoops")

    def stage_events(self) -> dict:
        self._load_tracking()
        r, cfg, info = self.results, self.cfg, self.info
        fi = r["fi"]
        mapper = self._court_mapper(fi)
        std = mapper.std if mapper is not None else get_standard(cfg.court.standard)
        team_of = dict(zip(r["teams"]["track_id"], r["teams"]["team"])) if len(r["teams"]) else {}
        resolver = TeamResolver(team_of, r["team_samples"], info.fps)
        analyzer = ShotAnalyzer(cfg, info, fi, std, mapper)
        shots = analyzer.analyze(r["ball"], r["hoops"], r["tracks"], resolver)
        holders = ball_holders(r["ball"], r["tracks"], shots, cfg, info)
        runs = holder_runs(holders, info.fps)
        segments = possession_segments(runs, resolver.team_at, info.fps)
        rebounds, unresolved = detect_rebounds(shots, runs, resolver.team_at, r["tracks"], cfg, info, fi, std, mapper,
                                               analyzer.rim_at if len(r["hoops"]) and len(r["ball"]) else (lambda *a: None))
        mark_second_chance(shots, rebounds, segments, info.fps)
        self._assign_periods(shots)
        self._assign_points(shots)
        holders.to_csv(self.out / "ball_holders.csv", index=False)
        pd.DataFrame([_flat(s.to_dict()) for s in shots]).to_csv(self.out / "shots.csv", index=False)
        pd.DataFrame([_flat(x.to_dict()) for x in rebounds]).to_csv(self.out / "rebounds.csv", index=False)
        pd.DataFrame([sg.to_dict() for sg in segments]).to_csv(self.out / "possessions.csv", index=False)
        events = {"shots": [s.to_dict() for s in shots], "rebounds": [x.to_dict() for x in rebounds],
                  "possessions": [sg.to_dict() for sg in segments], "unresolved_rebounds": unresolved,
                  "court": mapper.to_dict() if mapper is not None else None}
        write_json(self.out / "events.json", events)
        r.update(shots=shots, rebounds=rebounds, segments=segments, holders=holders, mapper=mapper, std=std,
                 unresolved_rebounds=unresolved,
                 rel_fn=analyzer.rel if len(r["hoops"]) and len(r["ball"]) else None)
        counted = [s for s in shots if s.counted]
        return {
            "shot_attempts_counted": len(counted),
            "shot_candidates_not_counted": len(shots) - len(counted),
            "made": sum(1 for s in counted if s.outcome == "made"),
            "missed": sum(1 for s in counted if s.outcome == "missed"),
            "unknown_outcome": sum(1 for s in counted if s.outcome == "unknown"),
            "rebounds": len(rebounds),
            "unresolved_rebounds": unresolved,
            "possession_segments": len(segments),
            "court_calibrated": bool(mapper is not None and mapper.available),
        }

    def _assign_periods(self, shots) -> None:
        periods = self.cfg.game.periods
        for s in shots:
            s.period = next((p["name"] for p in periods if float(p["start"]) <= s.rim_time < float(p["end"])), None)
            if s.period is None and not periods:
                s.period = "Full video"

    def _assign_points(self, shots) -> None:
        for s in shots:
            if s.counted and s.outcome == "made":
                s.points = s.value if s.value is not None else self.cfg.game.unknown_shot_value
            else:
                s.points = 0

    def stage_stats(self) -> dict:
        from courtvision.stats.compute import compute_all

        self._ensure_events()
        r = self.results
        stats = compute_all(self.cfg, self.info, r)
        write_json(self.out / "stats.json", stats)
        for name in ("team_stats", "player_stats", "score_timeline"):
            table = stats.get("tables", {}).get(name)
            if table is not None:
                pd.DataFrame(table).to_csv(self.out / f"{name}.csv", index=False)
        r["stats"] = stats
        return {"teams": list(stats["teams"].keys()), "final_score": stats["game_flow"]["final_score"]}

    def _ensure_events(self) -> None:
        if "shots" not in self.results:
            self.stage_events()

    def stage_render(self) -> dict:
        from courtvision.report.html import build_report
        from courtvision.viz.annotate import render_annotated_video
        from courtvision.viz.charts import make_charts

        if "stats" not in self.results:
            self.stage_stats()
        out = {}
        if self.cfg.output.charts:
            out["charts"] = make_charts(self.out / "charts", self.cfg, self.info, self.results)
        if self.cfg.output.annotated_video:
            out["video"] = render_annotated_video(self.out / "annotated.mp4", self.cfg, self.info, self.results,
                                                  self._report("render"))
        if self.cfg.output.shot_clips:
            from courtvision.viz.annotate import render_shot_clips

            out["clips"] = render_shot_clips(self.out / "clips", self.cfg, self.info, self.results)
        if self.cfg.output.html:
            out["report"] = str(build_report(self.out, self.cfg, self.info, self.results, self.manifest))
        return out

    # ----------------------------------------------------------------- run
    def run(self, stages: list[str] | None = None) -> dict:
        stages = list(stages or STAGES)
        unknown = set(stages) - set(STAGES)
        if unknown:
            raise PipelineError(f"Unknown stage(s): {sorted(unknown)}")
        write_json(self.out / "config.json", self.cfg.to_dict())
        summary = {"video": self.info.to_dict(), "courtvision_version": __version__, "stages": {}}
        for stage in STAGES:
            if stage not in stages:
                continue
            if stage != "detect" and not (self.out / "detections.csv.gz").exists():
                raise PipelineError("No detections found; run the 'detect' stage first")
            t0 = time.time()
            log.info("Stage %s ...", stage)
            result = getattr(self, f"stage_{stage}")()
            summary["stages"][stage] = {"seconds": round(time.time() - t0, 2), "result": result}
            log.info("Stage %s done in %.1fs", stage, time.time() - t0)
        write_json(self.out / "run_summary.json", summary)
        return summary


def _flat(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flat(v, key + "_"))
        else:
            out[key] = v
    return out
