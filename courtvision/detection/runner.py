"""Detection stage: one decoding pass producing all frame-level evidence."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import pandas as pd

from courtvision.analysis.camera import CameraRegistrar, estimate_overlay_mask
from courtvision.analysis.scenes import SceneCutDetector, assign_scenes
from courtvision.config import Config
from courtvision.detection.base import Detection
from courtvision.detection.store import (
    DET_COLUMNS, H_COLUMNS, save_detections, save_features, save_frames,
)
from courtvision.detection.verification import jersey_descriptor, orange_support, shape_support, size_support
from courtvision.entities import BACKBOARD, BALL, HOOP, PERSON, VideoInfo
from courtvision.video import FrameReader

log = logging.getLogger(__name__)

ProgressFn = Callable[[int, int, str], None]


def sample_frames(info: VideoInfo, n: int) -> list[np.ndarray]:
    """Evenly spaced frames from the analysis window (seek, with sequential fallback)."""
    start = info.start_frame
    end = info.end_frame if info.end_frame is not None else info.frame_count
    if end <= start:
        return []
    positions = np.linspace(start, end - 1, num=min(n, max(1, end - start))).astype(int)
    cap = cv2.VideoCapture(info.path)
    frames: list[np.ndarray] = []
    try:
        for p in positions:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(p))
            if int(cap.get(cv2.CAP_PROP_POS_FRAMES)) != int(p):
                frames = []
                break
            ok, f = cap.read()
            if ok:
                frames.append(f)
        if not frames:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            want = set(int(p) for p in positions)
            idx = 0
            while idx <= positions[-1] and cap.grab():
                if idx in want:
                    ok, f = cap.retrieve()
                    if ok:
                        frames.append(f)
                idx += 1
    finally:
        cap.release()
    return frames


def run_supplementary(info: VideoInfo, out_dir: Path, detector, labels: set[str], stride: int,
                      progress: ProgressFn | None = None) -> dict:
    """Run an extra detector on every ``stride``-th frame and append its
    detections (e.g. a hoop model added after the main pass)."""
    from courtvision.detection.store import load_detections

    out_dir = Path(out_dir)
    existing = load_detections(out_dir)
    rows = []
    total = (info.end_frame or info.frame_count) - info.start_frame
    t0 = time.time()
    for idx, frame in FrameReader(info):
        rel = idx - info.start_frame
        if rel % stride:
            continue
        for d in detector.detect(frame, labels):
            rows.append((idx, d.label, d.x1, d.y1, d.x2, d.y2, d.conf, d.source, np.nan, np.nan, np.nan))
        if progress is not None and rel % (stride * 20) == 0:
            progress(rel + 1, total, f"{(rel + 1) / max(1e-6, time.time() - t0):.1f} video-fps")
    added = pd.DataFrame(rows, columns=DET_COLUMNS)
    merged = pd.concat([existing, added], ignore_index=True).sort_values("frame", kind="stable").reset_index(drop=True)
    save_detections(merged, out_dir)
    return {"added": int(len(added)), "by_label": {k: int(v) for k, v in added["label"].value_counts().items()},
            "stride": stride, "seconds": round(time.time() - t0, 1)}


def _ball_filter(det: Detection, frame: np.ndarray, cfg: Config) -> bool:
    c = cfg.detection
    w, h = det.w, det.h
    if w <= 0 or h <= 0:
        return False
    r = max(w, h) / 2.0
    if r < c.min_ball_radius_px or r > c.max_ball_radius_frac * frame.shape[0]:
        return False
    return min(w, h) / max(w, h) >= c.min_ball_aspect


def run_detection(
    info: VideoInfo,
    cfg: Config,
    out_dir: Path,
    backend,
    progress: ProgressFn | None = None,
) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dc = cfg.detection
    scene = SceneCutDetector(cfg.scene)
    registrar = None
    overlay_found = False
    if cfg.camera.registration:
        overlay = None
        if cfg.camera.overlay_mask:
            overlay = estimate_overlay_mask(sample_frames(info, 40), cfg.camera.proc_width)
            overlay_found = overlay is not None and bool((overlay == 0).any())
        registrar = CameraRegistrar(cfg.camera, info.width, info.height, overlay)

    det_rows: list[tuple] = []
    frame_rows: list[dict] = []
    feat_rows: list[int] = []
    feat_frames: list[int] = []
    feats: list[np.ndarray] = []
    colors: list[np.ndarray] = []

    total = (info.end_frame or info.frame_count) - info.start_frame
    t0 = time.time()
    min_person_h = dc.min_person_height_frac * info.height
    for idx, frame in FrameReader(info):
        rel = idx - info.start_frame
        labels = set()
        if rel % dc.ball_stride == 0:
            labels.add(BALL)
        if rel % dc.person_stride == 0:
            labels.add(PERSON)
        if rel % dc.hoop_stride == 0:
            labels |= {HOOP, BACKBOARD}
        detections = backend.detect(frame, labels) if labels else []

        balls = [d for d in detections if d.label == BALL and _ball_filter(d, frame, cfg)]
        persons = [d for d in detections if d.label == PERSON and d.h >= min_person_h]
        heights = [d.h for d in persons if d.conf >= 0.3]
        for d in balls:
            d.size = size_support(max(d.w, d.h) / 2.0, heights)
            if dc.verify_ball:
                box = d.box()
                d.orange = orange_support(frame, box)
                d.shape = shape_support(frame, box)
        balls.sort(key=lambda d: d.conf * (0.5 + 0.5 * (d.size if np.isfinite(d.size) else 0.5)), reverse=True)
        balls = balls[: dc.max_ball_candidates]
        others = [d for d in detections if d.label in (HOOP, BACKBOARD)]

        want_features = rel % dc.team_feature_stride == 0
        for d in persons:
            row = len(det_rows)
            det_rows.append((idx, d.label, d.x1, d.y1, d.x2, d.y2, d.conf, d.source, np.nan, np.nan, np.nan))
            if want_features and d.conf >= 0.35:
                res = jersey_descriptor(frame, d.box())
                if res is not None:
                    feat_rows.append(row)
                    feat_frames.append(idx)
                    feats.append(res[0])
                    colors.append(res[1])
        for d in balls + others:
            det_rows.append((idx, d.label, d.x1, d.y1, d.x2, d.y2, d.conf, d.source, d.orange, d.shape, d.size))

        diff, corr, cut = scene.update(frame)
        rec = {"frame": idx, "time": info.time_of(idx), "diff": diff, "hist_corr": corr, "cut_raw": cut}
        if registrar is not None:
            reg = registrar.process(idx, frame, [d.box() for d in persons], cut)
            if cut and reg.ok and reg.linked_to_previous:
                cut = False  # strong frame-to-frame registration: a pan/flash, not a cut
            H = reg.H if reg.ok else np.full((3, 3), np.nan)
            rec.update({"reg_ok": reg.ok, "ref_id": reg.ref_id, "inliers": reg.inliers, "reg_source": reg.source})
            rec.update({k: v for k, v in zip(H_COLUMNS, H.reshape(-1))})
        rec["is_cut"] = cut
        frame_rows.append(rec)

        if progress is not None and (rel % 100 == 0 or rel == total - 1):
            progress(rel + 1, total, f"{(rel + 1) / max(1e-6, time.time() - t0):.1f} fps")

    if not frame_rows:
        raise RuntimeError("No frames could be decoded in the requested window")
    detections_df = pd.DataFrame(det_rows, columns=DET_COLUMNS)
    frames_df = pd.DataFrame(frame_rows)
    frames_df["scene"] = assign_scenes(frames_df, cfg.scene.min_scene_frames)
    save_detections(detections_df, out_dir)
    save_frames(frames_df, out_dir)
    save_features(out_dir, feat_rows, feat_frames, feats, colors)
    elapsed = time.time() - t0
    summary = {
        "frames_processed": int(len(frames_df)),
        "first_frame": int(frames_df["frame"].iloc[0]),
        "last_frame": int(frames_df["frame"].iloc[-1]),
        "seconds": round(elapsed, 1),
        "processing_fps": round(len(frames_df) / max(elapsed, 1e-6), 2),
        "detections": {k: int(v) for k, v in detections_df["label"].value_counts().items()},
        "scenes": int(frames_df["scene"].nunique()),
        "registration_rate": float(frames_df["reg_ok"].mean()) if "reg_ok" in frames_df else None,
        "camera_references": int(frames_df.loc[frames_df.get("reg_ok", False) == True, "ref_id"].nunique()) if "reg_ok" in frames_df else 0,  # noqa: E712
        "overlay_mask": overlay_found,
        "jersey_samples": len(feat_rows),
    }
    return summary
