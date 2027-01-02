"""Annotated output video and per-shot review clips."""

from __future__ import annotations

from collections import deque
from pathlib import Path

import cv2
import numpy as np

from courtvision.entities import DETECTED, MADE, MISSED, TEAM_A, TEAM_B
from courtvision.video import FrameReader, VideoWriter


def _bgr(hexcolor: str) -> tuple[int, int, int]:
    h = hexcolor.lstrip("#")
    return int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16)


def _label(img, text, org, color=(255, 255, 255), bg=(0, 0, 0), scale=0.5, thick=1):
    (w, h), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    x, y = int(org[0]), int(org[1])
    cv2.rectangle(img, (x, y - h - base - 2), (x + w + 4, y + 2), bg, -1)
    cv2.putText(img, text, (x + 2, y - base), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


class Annotator:
    def __init__(self, cfg, info, r: dict):
        from courtvision.viz.charts import team_colors

        self.info = info
        self.fps = info.fps
        stats = r["stats"]
        self.names = stats["team_names"]
        tc = team_colors(stats)
        self.colors = {TEAM_A: _bgr(tc[TEAM_A]), TEAM_B: _bgr(tc[TEAM_B])}
        self.ball = {int(row.frame): row for row in r["ball"].itertuples(index=False)}
        self.tracks = {int(f): g for f, g in r["tracks"].groupby("frame")} if len(r["tracks"]) else {}
        hoops = r["hoops"]
        hoops = hoops[hoops["status"] != "offscreen"] if len(hoops) else hoops
        self.hoops = {int(f): g for f, g in hoops.groupby("frame")} if len(hoops) else {}
        self.shots = [s for s in r["shots"] if s.counted]
        self.rebounds = r["rebounds"]
        self.timeline = stats["game_flow"]["timeline"]
        self.initial = stats["game_flow"]["initial_score"]
        self.trail: deque = deque(maxlen=int(self.fps * 0.8))
        # Data-quality failures are burned into the video so a frame grab cannot be misread.
        self.warning = next((c.split(". ")[0].rstrip(".") for c in stats.get("caveats", [])
                             if c.startswith(("NO HOOP", "THE BALL"))), None)

    def score_at(self, t: float) -> tuple[int, int]:
        a, b = self.initial[TEAM_A], self.initial[TEAM_B]
        for e in self.timeline:
            if e["time"] <= t:
                a, b = e["score_A"], e["score_B"]
        return a, b

    def banners(self, frame: int) -> list[tuple[str, tuple]]:
        out = []
        hold = int(1.5 * self.fps)
        for s in self.shots:
            start = s.release_frame if s.release_frame is not None else s.rim_frame - int(0.5 * self.fps)
            if start <= frame < s.rim_frame:
                who = f"P{s.shooter_track}" if s.shooter_track is not None else "unknown shooter"
                team = self.names.get(s.shooter_team, "?") if s.shooter_team else "team ?"
                out.append((f"SHOT #{s.shot_id}: {who} ({team})", (255, 255, 255)))
            elif s.rim_frame <= frame < s.rim_frame + hold:
                if s.outcome == MADE:
                    out.append((f"#{s.shot_id} MADE +{s.points}", (60, 220, 60)))
                elif s.outcome == MISSED:
                    out.append((f"#{s.shot_id} MISSED", (60, 60, 230)))
                else:
                    out.append((f"#{s.shot_id} OUTCOME UNKNOWN", (0, 200, 255)))
        for rb in self.rebounds:
            if rb.frame <= frame < rb.frame + hold:
                who = f"P{rb.player_track}" if rb.player_track is not None else "?"
                out.append((f"{rb.kind.upper()} REBOUND {who}", (255, 200, 0)))
        return out

    def draw(self, frame_idx: int, img: np.ndarray) -> np.ndarray:
        g = self.tracks.get(frame_idx)
        if g is not None:
            for row in g.itertuples(index=False):
                color = self.colors.get(getattr(row, "team", None), (160, 160, 160))
                p1, p2 = (int(row.x1), int(row.y1)), (int(row.x2), int(row.y2))
                cv2.rectangle(img, p1, p2, color, 2)
                _label(img, f"P{row.track_id}", (p1[0], p1[1]), bg=color, scale=0.42)
        hg = self.hoops.get(frame_idx)
        if hg is not None:
            for row in hg.itertuples(index=False):
                col = (0, 255, 255) if row.status == "detected" else (0, 170, 255)
                cv2.rectangle(img, (int(row.x1), int(row.y1)), (int(row.x2), int(row.y2)), col, 1)
                cv2.line(img, (int(row.rim_x - row.rim_w / 2), int(row.rim_y)), (int(row.rim_x + row.rim_w / 2), int(row.rim_y)), col, 2)
        b = self.ball.get(frame_idx)
        if b is not None:
            self.trail.append((int(b.x), int(b.y)))
            c = (int(b.x), int(b.y))
            r = max(4, int(b.r) + 3)
            if b.status == DETECTED:
                cv2.circle(img, c, r, (0, 140, 255), 2, cv2.LINE_AA)
            else:
                for a in range(0, 360, 45):
                    cv2.ellipse(img, c, (r, r), 0, a, a + 22, (0, 140, 255), 1, cv2.LINE_AA)
        else:
            self.trail.append(None)
        pts = [p for p in self.trail if p is not None]
        for p, q in zip(pts, pts[1:]):
            cv2.line(img, p, q, (0, 140, 255), 1, cv2.LINE_AA)
        t = frame_idx / self.fps
        sa, sb = self.score_at(t)
        h, w = img.shape[:2]
        panel = f"{self.names[TEAM_A]} {sa} - {sb} {self.names[TEAM_B]}"
        _label(img, panel, (12, 28), scale=0.65, thick=2, bg=(30, 30, 30))
        _label(img, f"t={t:7.2f}s  video-derived score (FG only)", (12, 50), scale=0.42, bg=(30, 30, 30))
        if self.warning:
            _label(img, f"{self.warning}: score/shots incomplete", (12, 70), color=(0, 200, 255), scale=0.42,
                   bg=(30, 30, 30))
        for k, (text, col) in enumerate(self.banners(frame_idx)):
            _label(img, text, (w // 2 - 160, 40 + 30 * k), color=col, scale=0.7, thick=2, bg=(20, 20, 20))
        return img


def render_annotated_video(path: Path, cfg, info, r: dict, progress=None) -> str:
    ann = Annotator(cfg, info, r)
    scale = float(cfg.output.video_scale)
    size = (int(info.width * scale) // 2 * 2, int(info.height * scale) // 2 * 2)
    total = (info.end_frame or info.frame_count) - info.start_frame
    with VideoWriter(path, info.fps, size) as writer:
        for i, (idx, frame) in enumerate(FrameReader(info)):
            out = ann.draw(idx, frame)
            if scale != 1.0:
                out = cv2.resize(out, size, interpolation=cv2.INTER_AREA)
            writer.write(out)
            if progress is not None and i % 200 == 0:
                progress(i + 1, total, "annotating")
    return str(path)


def render_shot_clips(out_dir: Path, cfg, info, r: dict) -> list[str]:
    """Short annotated clips around every counted attempt, for human review."""
    from dataclasses import replace

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ann = Annotator(cfg, info, r)
    paths = []
    for s in ann.shots:
        start = max(info.start_frame, s.rim_frame - int(cfg.output.clip_pre_s * info.fps))
        end = s.rim_frame + int(cfg.output.clip_post_s * info.fps)
        sub = replace(info, start_frame=start, end_frame=end)
        p = out_dir / f"shot_{s.shot_id:03d}_{s.outcome}.mp4"
        ann.trail.clear()
        with VideoWriter(p, info.fps, (info.width // 2 * 2, info.height // 2 * 2)) as writer:
            for idx, frame in FrameReader(sub):
                writer.write(ann.draw(idx, frame))
        paths.append(str(p))
    return paths


def frame_with_overlay(info, r: dict, frame_idx: int, cfg=None) -> np.ndarray | None:
    from courtvision.video import read_frame

    img = read_frame(info.path, frame_idx)
    if img is None:
        return None
    return Annotator(cfg, info, r).draw(frame_idx, img)


__all__ = ["render_annotated_video", "render_shot_clips", "frame_with_overlay"]
