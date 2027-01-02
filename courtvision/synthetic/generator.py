"""Render a scripted synthetic game and its ground truth.

The scene is a 3-D court seen by a pinhole camera on the sideline that can
pan to follow play. Players are billboards, the ball is a sphere following
ballistic physics (rim bounces, floor bounces, net drag). Every shot, rebound,
possession and score change is recorded, together with per-frame boxes and
the exact court->image homography, so the analysis pipeline can be scored.

The colour scheme in ``PALETTE`` is shared with the synthetic colour detector
(``courtvision.detection.color``); it is not used for real footage.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from courtvision.analysis.court import classify_zone, court_polylines, get_standard, landmarks, zone_value

PALETTE = {
    "floor": (120, 170, 215),
    "paint": (100, 145, 200),
    "line": (245, 245, 245),
    "stands": (78, 72, 66),
    "ball": (20, 110, 240),
    "ball_seam": (20, 40, 90),
    "rim": (20, 30, 205),
    "net": (230, 230, 230),
    "board": (205, 195, 185),
    "board_frame": (30, 30, 30),
    "skin": (90, 120, 165),
    "shoe": (25, 25, 25),
    "A_jersey": (235, 235, 235),
    "A_shorts": (40, 40, 190),
    "B_jersey": (120, 55, 10),
    "B_shorts": (120, 55, 10),
    "R_shirt": (150, 150, 150),
    "R_pants": (25, 25, 25),
    "overlay": (90, 40, 20),
}

BALL_RADIUS = 0.12
GRAVITY = 9.81
HAND_HEIGHT = 1.05


@dataclass
class SyntheticSpec:
    seconds: float = 60.0
    fps: float = 30.0
    width: int = 1280
    height: int = 720
    seed: int = 7
    standard: str = "nba"
    pan: bool = True
    hfov_deg: float = 62.0
    noise: float = 2.5
    team_names: tuple[str, str] = ("Whites", "Blues")


class PinholeCamera:
    def __init__(self, width: int, height: int, hfov_deg: float, position):
        self.width, self.height = width, height
        self.f = width / (2.0 * math.tan(math.radians(hfov_deg) / 2.0))
        self.K = np.array([[self.f, 0, width / 2.0], [0, self.f, height / 2.0], [0, 0, 1.0]])
        self.C = np.asarray(position, dtype=float)
        self.R = np.eye(3)

    def look_at(self, target) -> None:
        fwd = np.asarray(target, dtype=float) - self.C
        fwd /= np.linalg.norm(fwd)
        right = np.cross(fwd, [0.0, 0.0, 1.0])
        right /= np.linalg.norm(right)
        down = np.cross(fwd, right)
        self.R = np.stack([right, down, fwd])

    def to_camera(self, pts) -> np.ndarray:
        return (np.asarray(pts, dtype=float).reshape(-1, 3) - self.C) @ self.R.T

    def project(self, pts) -> tuple[np.ndarray, np.ndarray]:
        pc = self.to_camera(pts)
        z = np.maximum(pc[:, 2], 1e-6)
        uv = np.stack([self.f * pc[:, 0] / z + self.width / 2.0, self.f * pc[:, 1] / z + self.height / 2.0], axis=1)
        return uv, pc[:, 2]

    def ground_homography(self) -> np.ndarray:
        P = self.K @ np.hstack([self.R, (-self.R @ self.C).reshape(3, 1)])
        H = P[:, [0, 1, 3]]
        return H / H[2, 2]


@dataclass
class Player:
    pid: int
    team: str           # "A", "B" or "R" (referee)
    number: int
    height: float
    pos: np.ndarray
    target: np.ndarray
    speed: float = 5.5

    def step(self, dt: float) -> None:
        d = self.target - self.pos
        dist = float(np.linalg.norm(d))
        step = self.speed * dt
        self.pos = self.target.copy() if dist <= step else self.pos + d / dist * step


@dataclass
class BallState:
    mode: str = "held"          # held | pass | flight | net | loose
    holder: int | None = None
    pos: np.ndarray = field(default_factory=lambda: np.zeros(3))
    vel: np.ndarray = field(default_factory=lambda: np.zeros(3))
    t: float = 0.0
    blend_from: np.ndarray | None = None   # catch point, eased into the hands
    blend_t: float = 0.0


class GameSimulator:
    """Coroutine-scripted possession simulator recording ground truth."""

    def __init__(self, spec: SyntheticSpec):
        self.spec = spec
        self.std = get_standard(spec.standard)
        self.rng = np.random.default_rng(spec.seed)
        self.dt = 1.0 / spec.fps
        self.frame = 0
        self.players: list[Player] = []
        heights = self.rng.uniform(1.88, 2.06, 11)
        numbers = self.rng.choice(np.arange(1, 56), size=10, replace=False)
        for i in range(10):
            team = "A" if i < 5 else "B"
            p0 = np.array([self.rng.uniform(-6, 6), self.rng.uniform(-6, 6)])
            self.players.append(Player(i, team, int(numbers[i]), float(heights[i]), p0, p0.copy()))
        ref0 = np.array([0.0, -self.std.width / 2 + 0.8])
        self.players.append(Player(10, "R", 0, 1.85, ref0, ref0.copy(), speed=4.5))
        self.ball = BallState(holder=0)
        self.score = {"A": 0, "B": 0}
        self.records: list[dict] = []
        self.shots: list[dict] = []
        self.rebounds: list[dict] = []
        self.possession_team = "A"
        self.possession_frame = 0
        self.second_chance = False

    # ----------------------------------------------------------- helpers
    def team_players(self, team: str) -> list[Player]:
        return [p for p in self.players if p.team == team]

    def other(self, team: str) -> str:
        return "B" if team == "A" else "A"

    def basket_of(self, team: str, frame: int | None = None) -> int:
        """Team A attacks the right basket (index 1) in the first half.

        The half is judged at the start of the current possession so a
        possession never changes basket mid-play.
        """
        frame = self.possession_frame if frame is None else frame
        half = frame >= int(self.spec.seconds * self.spec.fps / 2)
        right = (team == "A") != half
        return 1 if right else 0

    def basket_xy(self, basket: int) -> np.ndarray:
        return np.array(self.std.baskets()[basket])

    def hand(self, p: Player) -> np.ndarray:
        return np.array([p.pos[0], p.pos[1] - 0.25, HAND_HEIGHT])

    def spot(self, basket: int, zone: str) -> np.ndarray:
        """Random court spot in a zone in front of a basket."""
        std = self.std
        bx = self.basket_xy(basket)
        inward = -1.0 if bx[0] > 0 else 1.0
        for _ in range(200):
            if zone == "paint":
                r, a = self.rng.uniform(0.6, 3.2), self.rng.uniform(-1.1, 1.1)
            elif zone == "mid":
                r, a = self.rng.uniform(3.6, std.three_radius - 0.6), self.rng.uniform(-1.3, 1.3)
            elif zone == "corner3":
                side = self.rng.choice([-1, 1])
                return np.array([bx[0] + inward * self.rng.uniform(-0.8, 0.6), side * (std.corner_three_dist + self.rng.uniform(0.3, 0.7))])
            else:  # above-break three
                r, a = self.rng.uniform(std.three_radius + 0.4, std.three_radius + 1.6), self.rng.uniform(-1.0, 1.0)
            p = np.array([bx[0] + inward * r * math.cos(a), r * math.sin(a)])
            if abs(p[1]) < std.width / 2 - 0.5 and abs(p[0]) < std.length / 2 - 0.3:
                return p
        return bx + np.array([inward * 2.0, 0.0])

    def set_formation(self, offense: str) -> None:
        basket = self.basket_of(offense)
        bx = self.basket_xy(basket)
        inward = -1.0 if bx[0] > 0 else 1.0
        for p in self.team_players(offense):
            zone = self.rng.choice(["paint", "mid", "three", "corner3"], p=[0.25, 0.3, 0.3, 0.15])
            p.target = self.spot(basket, zone)
        offense_players = self.team_players(offense)
        for i, d in enumerate(self.team_players(self.other(offense))):
            mark = offense_players[i].target
            d.target = mark + (bx - mark) * 0.25 + np.array([0.0, 0.3])
        ref = self.players[10]
        ref.target = np.array([bx[0] + inward * 7.5, -self.std.width / 2 + 0.6])

    # ------------------------------------------------------- frame stepping
    def tick(self) -> None:
        for p in self.players:
            p.step(self.dt)
            p.pos = np.clip(p.pos, [-self.std.length / 2 + 0.3, -self.std.width / 2 + 0.3],
                            [self.std.length / 2 - 0.3, self.std.width / 2 - 0.3])
        b = self.ball
        if b.mode == "held" and b.holder is not None:
            h = self.players[b.holder]
            dribble = 0.15 + 0.85 * abs(math.sin(math.pi * 2.2 * self.frame * self.dt))
            moving = np.linalg.norm(h.target - h.pos) > 0.2
            target = np.array([h.pos[0], h.pos[1] - 0.28, dribble if moving else HAND_HEIGHT + 0.1])
            if b.blend_from is not None:
                s = min(1.0, b.blend_t / 0.15)
                b.pos = b.blend_from + (target - b.blend_from) * s
                b.blend_t += self.dt
                if s >= 1.0:
                    b.blend_from = None
            else:
                b.pos = target
            b.vel[:] = 0
        elif b.mode in ("flight", "loose"):
            b.vel[2] -= GRAVITY * self.dt
            b.pos = b.pos + b.vel * self.dt
            if b.pos[2] < BALL_RADIUS:
                b.pos[2] = BALL_RADIUS
                b.vel[2] = -b.vel[2] * 0.62
                b.vel[:2] *= 0.85
                if abs(b.vel[2]) < 0.4:
                    b.vel[2] = 0.0
                b.mode = "loose"
        elif b.mode == "net":
            b.pos = b.pos + b.vel * self.dt
        self.record()
        self.frame += 1

    def record(self) -> None:
        b = self.ball
        holder_team = self.players[b.holder].team if (b.mode == "held" and b.holder is not None) else None
        self.records.append({
            "frame": self.frame,
            "ball": b.pos.copy(),
            "ball_mode": b.mode,
            "holder": b.holder if b.mode == "held" else None,
            "holder_team": holder_team,
            "players": [(p.pid, p.team, p.number, p.height, float(p.pos[0]), float(p.pos[1])) for p in self.players],
            "score": dict(self.score),
        })

    def wait(self, seconds: float):
        for _ in range(max(1, int(round(seconds / self.dt)))):
            self.tick()
            yield

    def catch(self, pid: int) -> None:
        b = self.ball
        b.blend_from, b.blend_t = b.pos.copy(), 0.0
        b.mode, b.holder = "held", pid

    # ------------------------------------------------------------ actions
    def do_pass(self, to: Player, intercept: Player | None = None):
        b = self.ball
        frm = self.players[b.holder]
        start = self.hand(frm)
        catcher = intercept or to
        if intercept is not None:
            lane = (start[:2] + self.hand(to)[:2]) / 2.0
            intercept.target = lane.copy()
            intercept.speed = 7.0
            for _ in range(int(1.5 / self.dt)):
                if np.linalg.norm(intercept.pos - lane) < 0.4:
                    break
                self.tick()
                yield
            intercept.speed = 5.5
        end = self.hand(catcher)
        dist = float(np.linalg.norm(end[:2] - start[:2]))
        dur = max(0.3, dist / 9.0)
        n = max(2, int(round(dur / self.dt)))
        catcher.target = catcher.pos.copy()
        b.mode, b.holder = "pass", None
        for i in range(1, n + 1):
            s = i / n
            b.pos = start + (end - start) * s
            b.pos[2] += 4 * 0.35 * s * (1 - s) * min(1.0, dist / 6.0)
            self.tick()
            yield
        b.mode, b.holder = "held", catcher.pid

    def shoot(self, shooter: Player, outcome: str):
        b = self.ball
        basket = self.basket_of(shooter.team)
        bxy = self.basket_xy(basket)
        rim = np.array([bxy[0], bxy[1], self.std.rim_height])
        foot = shooter.pos.copy()
        zone, dist = classify_zone(self.std, float(foot[0]), float(foot[1]), basket)
        value = zone_value(zone)
        start = np.array([foot[0], foot[1] - 0.15, 2.35])
        to_rim = rim[:2] - start[:2]
        unit = to_rim / max(1e-6, np.linalg.norm(to_rim))
        target = rim.copy()
        if outcome == "missed":
            target[:2] += unit * self.rng.choice([-1.0, 1.0]) * self.rng.uniform(0.16, 0.22)
        elif outcome == "airball":
            target[:2] -= unit * 0.75
        T = 0.75 + 0.05 * float(np.linalg.norm(to_rim))
        v0 = (target - start - 0.5 * np.array([0, 0, -GRAVITY]) * T ** 2) / T
        release_frame = self.frame
        shot = {
            "shot_id": len(self.shots) + 1, "release_frame": release_frame, "shooter": shooter.pid,
            "team": shooter.team, "basket": basket, "outcome": "made" if outcome == "made" else "missed",
            "court_x": float(foot[0]), "court_y": float(foot[1]), "zone": zone, "distance_m": float(dist),
            "value": value, "second_chance": self.second_chance,
        }
        b.mode, b.holder, b.pos, b.vel = "flight", None, start, v0
        for p in self.players:
            p.target = p.pos.copy()
        t, contact = 0.0, False
        best = (1e9, release_frame)
        while t < T + 0.05:
            self.tick()
            t += self.dt
            d = float(np.linalg.norm(b.pos - rim))
            if d < best[0]:
                best = (d, self.frame - 1)
            if outcome == "missed" and not contact and b.vel[2] < 0 and b.pos[2] <= rim[2] + BALL_RADIUS + 0.05:
                contact = True
                horiz = b.vel[:2]
                b.vel = np.array([-0.35 * horiz[0] + self.rng.uniform(-1.2, 1.2),
                                  -0.35 * horiz[1] + self.rng.uniform(-1.2, 1.2), self.rng.uniform(2.0, 3.4)])
                break
            if outcome == "made" and b.vel[2] < 0 and b.pos[2] <= rim[2] + 0.02:
                break
            yield
        shot["rim_frame"] = best[1]
        self.shots.append(shot)
        if outcome == "made":
            b.mode, b.pos = "net", np.array([rim[0], rim[1], rim[2]])
            b.vel = np.array([0.0, 0.0, -1.6])
            for _ in range(int(0.28 / self.dt)):
                self.tick()
                yield
            b.mode, b.vel = "loose", np.array([0.0, 0.0, -1.0])
            self.score[shooter.team] += value
            shot["points"] = value
            yield from self.wait(0.8)
        else:
            shot["points"] = 0
            b.mode = "loose"

    def chase_rebound(self, shooter_team: str, offensive: bool):
        b = self.ball
        team = shooter_team if offensive else self.other(shooter_team)
        pool = self.team_players(team)
        for _ in range(int(4.0 / self.dt)):
            landing = b.pos[:2].copy()
            if b.vel[2] > 0 or b.pos[2] > 1.0:
                tt = (b.vel[2] + math.sqrt(max(0.0, b.vel[2] ** 2 + 2 * GRAVITY * max(0.0, b.pos[2] - 1.0)))) / GRAVITY
                landing = b.pos[:2] + b.vel[:2] * tt
            chaser = min(pool, key=lambda p: float(np.linalg.norm(p.pos - landing)))
            chaser.target = landing.copy()
            chaser.speed = 7.0
            self.tick()
            if np.linalg.norm(chaser.pos - b.pos[:2]) < 0.7 and b.pos[2] < 2.2 and b.mode != "flight":
                chaser.speed = 5.5
                self.catch(chaser.pid)
                self.rebounds.append({
                    "frame": self.frame - 1, "player": chaser.pid, "team": team,
                    "kind": "offensive" if offensive else "defensive", "shot_id": self.shots[-1]["shot_id"],
                    "court_x": float(chaser.pos[0]), "court_y": float(chaser.pos[1]),
                })
                return
            yield
        # Nobody reached it (rare): award to nearest player of the rebounding team.
        chaser = min(pool, key=lambda p: float(np.linalg.norm(p.pos - b.pos[:2])))
        self.catch(chaser.pid)

    def inbound(self, team: str):
        taker = min(self.team_players(team), key=lambda p: float(np.linalg.norm(p.pos - self.ball.pos[:2])))
        taker.speed = 7.0
        b = self.ball
        for _ in range(int(3.0 / self.dt)):
            taker.target = b.pos[:2].copy()
            self.tick()
            yield
            if np.linalg.norm(taker.pos - b.pos[:2]) < 0.6 and b.pos[2] < 1.6:
                break
        taker.speed = 5.5
        taker.target = taker.pos.copy()
        self.catch(taker.pid)

    def possession(self, team: str):
        self.possession_team = team
        self.possession_frame = self.frame
        self.set_formation(team)
        yield from self.wait(self.rng.uniform(1.6, 2.6))
        offense = self.team_players(team)
        turnover = self.rng.random() < 0.10
        for k in range(int(self.rng.integers(1, 4))):
            holder = self.players[self.ball.holder]
            mates = [p for p in offense if p.pid != holder.pid]
            to = mates[int(self.rng.integers(len(mates)))]
            if turnover and k == 0:
                thief = self.team_players(self.other(team))[int(self.rng.integers(5))]
                yield from self.do_pass(to, intercept=thief)
                yield from self.wait(0.6)
                return self.other(team)
            yield from self.do_pass(to)
            yield from self.wait(self.rng.uniform(0.8, 1.8))
        return (yield from self.shot_sequence(team))

    def shot_sequence(self, team: str):
        shooter = self.players[self.ball.holder]
        _, dist = classify_zone(self.std, float(shooter.pos[0]), float(shooter.pos[1]), self.basket_of(team))
        p_make = 0.62 if dist < 3.0 else (0.45 if dist < self.std.three_radius else 0.38)
        roll = self.rng.random()
        outcome = "made" if roll < p_make else ("airball" if roll > 0.97 else "missed")
        yield from self.wait(0.35)
        yield from self.shoot(shooter, outcome)
        if outcome == "made":
            self.second_chance = False
            return self.other(team)
        offensive = self.rng.random() < 0.3
        yield from self.chase_rebound(team, offensive)
        yield from self.wait(0.5)
        if offensive:
            self.second_chance = True
            holder = self.players[self.ball.holder]
            if np.linalg.norm(holder.pos - self.basket_xy(self.basket_of(team))) < 3.5 and self.rng.random() < 0.6:
                return (yield from self.shot_sequence(team))
            return (yield from self.possession(team))
        self.second_chance = False
        return self.other(team)

    def run(self) -> None:
        total = int(self.spec.seconds * self.spec.fps)
        team = "A"
        self.ball.holder = self.team_players("A")[0].pid
        game = self._game_loop(team)
        while self.frame < total:
            try:
                next(game)
            except StopIteration:
                break

    def _game_loop(self, team: str):
        while True:
            nxt = yield from self.possession(team)
            if nxt != team:
                self.second_chance = False
                if self.ball.mode != "held" or self.players[self.ball.holder].team != nxt:
                    yield from self.inbound(nxt)
            team = nxt


# ------------------------------------------------------------------- render
class Renderer:
    WALL_Y_OFFSET = 5.0      # wall distance behind the far sideline (m)
    WALL_X = 34.0            # half-width of the wall (m)
    WALL_TOP = 12.0          # wall height (m)
    TEX_PX_PER_M = 40.0

    def __init__(self, spec: SyntheticSpec, std):
        self.spec = spec
        self.std = std
        rng = np.random.default_rng(spec.seed + 1)
        h, w = spec.height, spec.width
        tw, th = int(2 * self.WALL_X * self.TEX_PX_PER_M), int(self.WALL_TOP * self.TEX_PX_PER_M)
        base = np.full((th, tw, 3), PALETTE["stands"], np.float32)
        base += rng.normal(0, 6, (th, tw, 1)).astype(np.float32)
        blobs = rng.integers(0, 255, (th // 10, tw // 10, 3)).astype(np.float32)
        blobs = cv2.resize(blobs, (tw, th), interpolation=cv2.INTER_NEAREST) * 0.14
        tex = np.clip(base + blobs - 18, 0, 255).astype(np.uint8)
        for k in range(0, th, int(0.9 * self.TEX_PX_PER_M)):
            cv2.line(tex, (0, k), (tw, k), (55, 52, 48), 2)
        self.wall_tex = tex
        self.noise = [rng.normal(0, spec.noise, (h, w, 3)).astype(np.int16) for _ in range(4)]
        self.lines = court_polylines(std)
        L2, W2 = std.length / 2 + 2.0, std.width / 2 + 2.0
        self.floor = np.array([[-L2, -W2], [L2, -W2], [L2, W2], [-L2, W2]])
        wy = std.width / 2 + self.WALL_Y_OFFSET
        self.surround = np.array([[-22.0, -8.0], [22.0, -8.0], [22.0, wy], [-22.0, wy]])
        self.lanes = []
        for side in (-1, 1):
            base_x = side * std.length / 2
            ftx = base_x - side * std.ft_line_from_baseline
            lw = std.lane_width / 2
            self.lanes.append(np.array([[base_x, -lw], [ftx, -lw], [ftx, lw], [base_x, lw]]))

    def background(self, cam) -> np.ndarray:
        """Crowd wall rendered through the camera so it moves consistently when panning."""
        P = cam.K @ np.hstack([cam.R, (-cam.R @ cam.C).reshape(3, 1)])
        s = 1.0 / self.TEX_PX_PER_M
        wy = self.std.width / 2 + self.WALL_Y_OFFSET
        H = np.column_stack([s * P[:, 0], -s * P[:, 2], -self.WALL_X * P[:, 0] + wy * P[:, 1] + self.WALL_TOP * P[:, 2] + P[:, 3]])
        img = cv2.warpPerspective(self.wall_tex, H, (self.spec.width, self.spec.height),
                                  flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(40, 36, 34))
        uv, depth = self._poly(cam, self.surround)
        if (depth > 0).all():
            cv2.fillPoly(img, [np.round(uv).astype(np.int32)], (70, 110, 150), cv2.LINE_AA)
        return img

    @staticmethod
    def _poly(cam, pts2d, z=0.0):
        pts = np.hstack([np.asarray(pts2d, float), np.full((len(pts2d), 1), z)])
        uv, depth = cam.project(pts)
        return uv, depth

    def draw_court(self, img, cam):
        uv, _ = self._poly(cam, self.floor)
        cv2.fillPoly(img, [np.round(uv).astype(np.int32)], PALETTE["floor"], cv2.LINE_AA)
        for lane in self.lanes:
            uv, _ = self._poly(cam, lane)
            cv2.fillPoly(img, [np.round(uv).astype(np.int32)], PALETTE["paint"], cv2.LINE_AA)
        for line in self.lines:
            uv, depth = self._poly(cam, line)
            if (depth <= 0).any():
                continue
            cv2.polylines(img, [np.round(uv).astype(np.int32)], False, PALETTE["line"], 2, cv2.LINE_AA)

    def hoop_geometry(self, cam, basket: int):
        std = self.std
        bx = std.baskets()[basket][0]
        side = 1.0 if bx > 0 else -1.0
        board_x = side * (std.length / 2 - std.backboard_from_baseline)
        hw = std.backboard_width / 2
        board = np.array([[board_x, -hw, 2.90], [board_x, hw, 2.90], [board_x, hw, 3.97], [board_x, -hw, 3.97]])
        ang = np.linspace(0, 2 * np.pi, 25)[:-1]
        rim = np.stack([bx + std.rim_radius * np.cos(ang), std.rim_radius * np.sin(ang), np.full_like(ang, std.rim_height)], 1)
        net = np.stack([bx + 0.13 * np.cos(ang), 0.13 * np.sin(ang), np.full_like(ang, std.rim_height - 0.42)], 1)
        return board, rim, net

    def hoop_box(self, cam, basket: int):
        """Ground-truth hoop box (rim + net), as a typical detector label."""
        _, rim, net = self.hoop_geometry(cam, basket)
        uv, depth = cam.project(np.vstack([rim, net]))
        if (depth <= 0).any():
            return None
        x1, y1 = uv.min(axis=0)
        x2, y2 = uv.max(axis=0)
        if x2 < 0 or y2 < 0 or x1 > self.spec.width or y1 > self.spec.height:
            return None
        return [float(x1), float(y1), float(x2), float(y2)]

    def draw_hoop_part(self, img, cam, basket: int, part: str):
        board, rim, net = self.hoop_geometry(cam, basket)
        rim_c = rim.mean(axis=0)
        rim_uv, rim_depth = cam.project(rim)
        net_uv, _ = cam.project(net)
        center_depth = cam.to_camera(rim_c[None])[0, 2]
        if part == "back":
            buv, _ = cam.project(board)
            pole_top = board.mean(axis=0) + np.array([0, 0, -0.5])
            pole_bot = pole_top.copy()
            pole_bot[0] += 1.2 * (1 if board[0, 0] > 0 else -1)
            pole_bot[2] = 0.0
            puv, _ = cam.project(np.vstack([pole_top, pole_bot]))
            cv2.line(img, tuple(np.round(puv[0]).astype(int)), tuple(np.round(puv[1]).astype(int)), (40, 40, 40), 5, cv2.LINE_AA)
            cv2.fillPoly(img, [np.round(buv).astype(np.int32)], PALETTE["board"], cv2.LINE_AA)
            cv2.polylines(img, [np.round(buv).astype(np.int32)], True, PALETTE["board_frame"], 3, cv2.LINE_AA)
        n = len(rim_uv)
        for i in range(n):
            j = (i + 1) % n
            behind = rim_depth[i] >= center_depth
            if (part == "back") == behind:
                cv2.line(img, tuple(np.round(rim_uv[i]).astype(int)), tuple(np.round(net_uv[i]).astype(int)), PALETTE["net"], 1, cv2.LINE_AA)
                cv2.line(img, tuple(np.round(rim_uv[i]).astype(int)), tuple(np.round(rim_uv[j]).astype(int)), PALETTE["rim"], 3, cv2.LINE_AA)

    def draw_player(self, img, cam, rec) -> list[float] | None:
        pid, team, number, height, x, y = rec
        (uv_f, uv_h), depth = cam.project(np.array([[x, y, 0.0], [x, y, height]]))
        if (depth <= 0).any():
            return None
        H = uv_f[1] - uv_h[1]
        if H < 4:
            return None
        W = H * 0.30
        cx, top = uv_f[0], uv_h[1]
        jersey = PALETTE[f"{team}_jersey"] if team in "AB" else PALETTE["R_shirt"]
        shorts = PALETTE[f"{team}_shorts"] if team in "AB" else PALETTE["R_pants"]

        def rect(y0, y1, w, color):
            cv2.rectangle(img, (int(cx - w / 2), int(top + y0 * H)), (int(cx + w / 2), int(top + y1 * H)), color, -1)

        leg_color = PALETTE["skin"] if team in "AB" else PALETTE["R_pants"]
        cv2.rectangle(img, (int(cx - W * 0.38), int(top + 0.64 * H)), (int(cx - W * 0.06), int(top + 0.97 * H)), leg_color, -1)
        cv2.rectangle(img, (int(cx + W * 0.06), int(top + 0.64 * H)), (int(cx + W * 0.38), int(top + 0.97 * H)), leg_color, -1)
        rect(0.95, 1.0, W * 0.85, PALETTE["shoe"])
        rect(0.20, 0.48, W * 1.25, PALETTE["skin"])
        rect(0.18, 0.50, W, jersey)
        if team == "R":
            for k in range(-2, 3):
                xs = int(cx + k * W / 5)
                cv2.line(img, (xs, int(top + 0.18 * H)), (xs, int(top + 0.5 * H)), (20, 20, 20), max(1, int(W / 14)))
        rect(0.48, 0.66, W * 0.95, shorts)
        cv2.circle(img, (int(cx), int(top + 0.09 * H)), max(2, int(0.085 * H)), PALETTE["skin"], -1, cv2.LINE_AA)
        if team in "AB" and H > 40:
            txt_color = (30, 30, 30) if team == "A" else (230, 230, 230)
            cv2.putText(img, str(number), (int(cx - W * 0.3), int(top + 0.38 * H)), cv2.FONT_HERSHEY_SIMPLEX,
                        H / 260.0, txt_color, max(1, int(H / 90)), cv2.LINE_AA)
        return [float(cx - W * 0.625), float(top), float(cx + W * 0.625), float(uv_f[1])]

    def draw_ball(self, img, cam, pos) -> tuple[float, float, float] | None:
        uv, depth = cam.project(pos[None])
        if depth[0] <= 0:
            return None
        r = max(2.0, cam.f * BALL_RADIUS / depth[0])
        c = (int(round(uv[0, 0])), int(round(uv[0, 1])))
        cv2.circle(img, c, int(round(r)), PALETTE["ball"], -1, cv2.LINE_AA)
        if r > 5:
            cv2.ellipse(img, c, (int(r), int(r * 0.35)), 30, 0, 360, PALETTE["ball_seam"], 1, cv2.LINE_AA)
        return float(uv[0, 0]), float(uv[0, 1]), float(r)

    def draw_overlay(self, img, score, names):
        h = img.shape[0]
        cv2.rectangle(img, (16, h - 74), (300, h - 16), PALETTE["overlay"], -1)
        cv2.rectangle(img, (16, h - 74), (300, h - 16), (230, 230, 230), 2)
        cv2.putText(img, f"{names[0][:8]} {score['A']:3d}", (28, h - 50), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(img, f"{names[1][:8]} {score['B']:3d}", (28, h - 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)


def generate(out_dir: str | Path, spec: SyntheticSpec | None = None, progress=None) -> dict:
    """Simulate, render ``game.mp4`` and write ground truth files. Returns the GT dict."""
    from courtvision.video import VideoWriter

    spec = spec or SyntheticSpec()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sim = GameSimulator(spec)
    sim.run()
    std = sim.std
    renderer = Renderer(spec, std)
    cam = PinholeCamera(spec.width, spec.height, spec.hfov_deg, (0.0, -(std.width / 2 + 8.5), 7.5))
    pan_x = 0.0
    player_rows, ball_rows, hoop_rows, homographies = [], [], [], []
    video_path = out_dir / "game.mp4"
    with VideoWriter(video_path, spec.fps, (spec.width, spec.height)) as writer:
        for i, rec in enumerate(sim.records):
            if spec.pan:
                goal = float(np.clip(rec["ball"][0], -(std.length / 2 - 7.5), std.length / 2 - 7.5))
                pan_x = goal if i == 0 else pan_x + (goal - pan_x) * min(1.0, sim.dt / 0.7)
            cam.look_at((pan_x, 0.0, 0.0))
            img = renderer.background(cam)
            renderer.draw_court(img, cam)
            items = []
            for pr in rec["players"]:
                depth = cam.to_camera(np.array([[pr[4], pr[5], 0.0]]))[0, 2]
                items.append((depth, "player", pr))
            bpos = rec["ball"]
            items.append((cam.to_camera(bpos[None])[0, 2], "ball", bpos))
            for basket in (0, 1):
                rim_c = np.array([std.baskets()[basket][0], 0.0, std.rim_height])
                d = cam.to_camera(rim_c[None])[0, 2]
                items.append((d + 0.3, "hoop_back", basket))
                items.append((d - 0.3, "hoop_front", basket))
            items.sort(key=lambda it: -it[0])
            boxes = {}
            ball_draw = None
            for _, kind, obj in items:
                if kind == "player":
                    boxes[obj[0]] = (obj, renderer.draw_player(img, cam, obj))
                elif kind == "ball":
                    ball_draw = renderer.draw_ball(img, cam, obj)
                else:
                    renderer.draw_hoop_part(img, cam, obj, "back" if kind == "hoop_back" else "front")
            renderer.draw_overlay(img, rec["score"], spec.team_names)
            noisy = np.clip(img.astype(np.int16) + renderer.noise[i % len(renderer.noise)], 0, 255).astype(np.uint8)
            writer.write(noisy)
            for pid, (pr, box) in boxes.items():
                if box is not None:
                    player_rows.append((i, pid, pr[1], pr[2], *box, pr[4], pr[5]))
            if ball_draw is not None:
                ball_rows.append((i, *ball_draw, *map(float, bpos), rec["ball_mode"], rec["holder"], rec["holder_team"]))
            for basket in (0, 1):
                hb = renderer.hoop_box(cam, basket)
                if hb is not None:
                    hoop_rows.append((i, basket, *hb))
            homographies.append(cam.ground_homography().reshape(-1))
            if progress and i % 100 == 0:
                progress(i + 1, len(sim.records), "rendering")
    players = pd.DataFrame(player_rows, columns=["frame", "pid", "team", "number", "x1", "y1", "x2", "y2", "court_x", "court_y"])
    ball = pd.DataFrame(ball_rows, columns=["frame", "x", "y", "r", "bx", "by", "bz", "mode", "holder", "holder_team"])
    hoops = pd.DataFrame(hoop_rows, columns=["frame", "basket", "x1", "y1", "x2", "y2"])
    players.to_csv(out_dir / "gt_players.csv.gz", index=False, float_format="%.3f")
    ball.to_csv(out_dir / "gt_ball.csv.gz", index=False, float_format="%.3f")
    hoops.to_csv(out_dir / "gt_hoops.csv.gz", index=False, float_format="%.3f")
    np.save(out_dir / "gt_homographies.npy", np.asarray(homographies))

    # Calibration a user would provide: landmarks clicked on the first frame.
    H0 = homographies[0].reshape(3, 3)
    named = landmarks(std)
    pts = []
    for name, (x, y) in named.items():
        uv = H0 @ np.array([x, y, 1.0])
        u, v = uv[:2] / uv[2]
        if 5 <= u <= spec.width - 5 and 5 <= v <= spec.height - 80:
            pts.append({"landmark": name, "image": [round(float(u), 1), round(float(v), 1)]})
    calibration = {"standard": spec.standard, "views": [{"frame": 0, "points": pts}]}
    (out_dir / "calibration.json").write_text(json.dumps(calibration, indent=2))

    fps = spec.fps
    for s in sim.shots:
        s["release_time"] = s["release_frame"] / fps
        s["rim_time"] = s["rim_frame"] / fps
    for r in sim.rebounds:
        r["time"] = r["frame"] / fps
    gt = {
        "spec": {k: (list(v) if isinstance(v, tuple) else v) for k, v in spec.__dict__.items()},
        "frames": len(sim.records),
        "teams": {"A": {"name": spec.team_names[0], "jersey_bgr": PALETTE["A_jersey"]},
                  "B": {"name": spec.team_names[1], "jersey_bgr": PALETTE["B_jersey"]}},
        "players": [{"pid": p.pid, "team": p.team, "number": p.number} for p in sim.players],
        "shots": sim.shots,
        "rebounds": sim.rebounds,
        "final_score": sim.score,
    }
    (out_dir / "ground_truth.json").write_text(json.dumps(gt, indent=2, default=float))
    return gt
