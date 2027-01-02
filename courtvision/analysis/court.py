"""Court geometry, shot zones and image<->court calibration.

Coordinates are metres with the origin at centre court; ``x`` runs along the
court length (baskets at ``x = +/-(L/2 - basket_from_baseline)``) and ``y``
across the width.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from courtvision.geometry import apply_homography

ZONES = ("restricted_area", "paint", "mid_range", "corner_three", "above_break_three", "backcourt")
THREE_ZONES = ("corner_three", "above_break_three", "backcourt")
PAINT_ZONES = ("restricted_area", "paint")
ZONE_LABELS = {
    "restricted_area": "Restricted area",
    "paint": "Paint (non-RA)",
    "mid_range": "Mid-range",
    "corner_three": "Corner three",
    "above_break_three": "Above-the-break three",
    "backcourt": "Backcourt",
}


@dataclass(frozen=True)
class CourtStandard:
    name: str
    length: float
    width: float
    basket_from_baseline: float
    three_radius: float
    corner_three_dist: float
    lane_width: float
    ft_line_from_baseline: float
    restricted_radius: float
    ft_circle_radius: float = 1.83
    center_circle_radius: float = 1.83
    backboard_from_baseline: float = 1.22
    backboard_width: float = 1.83
    rim_height: float = 3.05
    rim_radius: float = 0.2286

    @property
    def corner_three_len(self) -> float:
        """Distance from the baseline to where the corner line meets the arc."""
        d = min(self.corner_three_dist, self.three_radius)
        return self.basket_from_baseline + math.sqrt(max(0.0, self.three_radius ** 2 - d ** 2))

    @property
    def basket_x(self) -> float:
        return self.length / 2.0 - self.basket_from_baseline

    def baskets(self) -> list[tuple[float, float]]:
        return [(-self.basket_x, 0.0), (self.basket_x, 0.0)]


STANDARDS = {
    "nba": CourtStandard("nba", 28.65, 15.24, 1.600, 7.24, 6.71, 4.88, 5.79, 1.22),
    "fiba": CourtStandard("fiba", 28.0, 15.0, 1.575, 6.75, 6.60, 4.90, 5.80, 1.25),
    "ncaa": CourtStandard("ncaa", 28.65, 15.24, 1.600, 6.75, 6.60, 3.66, 5.79, 1.22),
    "nfhs": CourtStandard("nfhs", 25.60, 15.24, 1.600, 6.02, 6.02, 3.66, 5.79, 1.22),
}


def get_standard(name: str) -> CourtStandard:
    try:
        return STANDARDS[name.lower()]
    except KeyError as exc:
        raise ValueError(f"Unknown court standard '{name}'. Choose from {sorted(STANDARDS)}") from exc


def nearest_basket(std: CourtStandard, x: float) -> int:
    """Index of the basket on the same half (0 = negative x, 1 = positive x)."""
    return 1 if x >= 0 else 0


def basket_relative(std: CourtStandard, x: float, y: float, basket: int) -> tuple[float, float]:
    """(u, v): u = metres in front of the basket toward centre court, v = lateral."""
    bx = std.baskets()[basket][0]
    s = -1.0 if bx > 0 else 1.0
    return (x - bx) * s, y


def classify_zone(std: CourtStandard, x: float, y: float, basket: int | None = None) -> tuple[str, float]:
    """Return (zone, distance to basket in metres) for a court point."""
    if basket is None:
        basket = nearest_basket(std, x)
    u, v = basket_relative(std, x, y, basket)
    dist = math.hypot(u, v)
    depth = u + std.basket_from_baseline
    if depth > std.length / 2.0:
        return "backcourt", dist
    if depth <= std.corner_three_len:
        is_three = abs(v) >= std.corner_three_dist
        if is_three:
            return "corner_three", dist
    elif dist >= std.three_radius:
        return "above_break_three", dist
    if dist <= std.restricted_radius:
        return "restricted_area", dist
    if abs(v) <= std.lane_width / 2.0 and depth <= std.ft_line_from_baseline:
        return "paint", dist
    return "mid_range", dist


def zone_value(zone: str) -> int:
    return 3 if zone in THREE_ZONES else 2


def on_court(std: CourtStandard, x: float, y: float, margin: float = 1.0) -> bool:
    return abs(x) <= std.length / 2.0 + margin and abs(y) <= std.width / 2.0 + margin


# ----------------------------------------------------------------- drawing
def _arc(cx, cy, r, a0, a1, n=48):
    t = np.linspace(a0, a1, n)
    return np.stack([cx + r * np.cos(t), cy + r * np.sin(t)], axis=1)


def court_polylines(std: CourtStandard) -> list[np.ndarray]:
    """Court markings as polylines in court metres (for rendering/charts)."""
    L2, W2 = std.length / 2.0, std.width / 2.0
    lines = [
        np.array([[-L2, -W2], [L2, -W2], [L2, W2], [-L2, W2], [-L2, -W2]]),
        np.array([[0, -W2], [0, W2]]),
        _arc(0, 0, std.center_circle_radius, 0, 2 * math.pi, 64),
    ]
    for side in (-1, 1):
        base = side * L2
        bx = side * std.basket_x
        inward = -side
        lw = std.lane_width / 2.0
        ftx = base + inward * std.ft_line_from_baseline
        lines.append(np.array([[base, -lw], [ftx, -lw], [ftx, lw], [base, lw]]))
        a_mid = math.pi if side > 0 else 0.0
        lines.append(_arc(ftx, 0, std.ft_circle_radius, a_mid - math.pi / 2, a_mid + math.pi / 2))
        cl = std.corner_three_len
        cd = std.corner_three_dist
        brk = math.asin(min(1.0, cd / std.three_radius))
        corner_x = base + inward * cl
        arc = _arc(bx, 0, std.three_radius, a_mid - brk, a_mid + brk, 64)
        lines.append(np.vstack([[[base, -cd], [corner_x, -cd]], arc if side < 0 else arc[::-1], [[corner_x, cd], [base, cd]]]))
        lines.append(_arc(bx, 0, std.restricted_radius, a_mid - math.pi / 2, a_mid + math.pi / 2, 32))
        bbx = base + inward * std.backboard_from_baseline
        lines.append(np.array([[bbx, -std.backboard_width / 2], [bbx, std.backboard_width / 2]]))
        lines.append(_arc(bx, 0, std.rim_radius, 0, 2 * math.pi, 24))
    return lines


def landmarks(std: CourtStandard) -> dict[str, tuple[float, float]]:
    """Named floor points usable for calibration (L = negative-x half, R = positive-x)."""
    L2, W2 = std.length / 2.0, std.width / 2.0
    pts = {
        "center": (0.0, 0.0),
        "halfcourt_near": (0.0, -W2),
        "halfcourt_far": (0.0, W2),
    }
    for tag, side in (("L", -1), ("R", 1)):
        base = side * L2
        inward = -side
        lw = std.lane_width / 2.0
        ftx = base + inward * std.ft_line_from_baseline
        cx = base + inward * std.corner_three_len
        pts.update({
            f"{tag}_baseline_near_corner": (base, -W2),
            f"{tag}_baseline_far_corner": (base, W2),
            f"{tag}_lane_baseline_near": (base, -lw),
            f"{tag}_lane_baseline_far": (base, lw),
            f"{tag}_lane_ft_near": (ftx, -lw),
            f"{tag}_lane_ft_far": (ftx, lw),
            f"{tag}_ft_center": (ftx, 0.0),
            f"{tag}_three_baseline_near": (base, -std.corner_three_dist),
            f"{tag}_three_baseline_far": (base, std.corner_three_dist),
            f"{tag}_three_break_near": (cx, -std.corner_three_dist),
            f"{tag}_three_break_far": (cx, std.corner_three_dist),
            f"{tag}_three_top": (side * std.basket_x + inward * std.three_radius, 0.0),
            f"{tag}_basket_floor": (side * std.basket_x, 0.0),
        })
    return pts


# ------------------------------------------------------------- calibration
def fit_homography(court_pts, image_pts) -> tuple[np.ndarray, float]:
    import cv2

    court_pts = np.asarray(court_pts, dtype=np.float64)
    image_pts = np.asarray(image_pts, dtype=np.float64)
    if len(court_pts) < 4:
        raise ValueError("At least 4 point correspondences are required")
    H, _ = cv2.findHomography(court_pts, image_pts, 0)
    if H is None:
        raise ValueError("Calibration points are degenerate (collinear?)")
    proj = apply_homography(H, court_pts)
    rms = float(np.sqrt(np.mean(np.sum((proj - image_pts) ** 2, axis=1))))
    return H, rms


def parse_calibration_points(entry: dict, std: CourtStandard) -> tuple[list, list]:
    named = landmarks(std)
    court, image = [], []
    for p in entry["points"]:
        if "landmark" in p:
            if p["landmark"] not in named:
                raise ValueError(f"Unknown landmark '{p['landmark']}'. Known: {sorted(named)}")
            court.append(named[p["landmark"]])
        else:
            court.append(tuple(p["court"]))
        image.append(tuple(p["image"]))
    return court, image


def load_calibration_file(path: str | Path) -> dict:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Calibration file not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if "views" not in data:
        data = {"standard": data.get("standard"), "views": [data]}
    for v in data["views"]:
        if "frame" not in v or "points" not in v:
            raise ValueError("Each calibration view needs 'frame' and 'points'")
    return data


class CourtMapper:
    """Maps image points to court metres for any frame.

    Calibration views (court landmarks clicked on a frame) are converted to
    court->reference homographies through camera registration, so one
    calibration covers every frame of that camera. Without registration a
    calibration is applied as a static-camera calibration.
    """

    def __init__(self, std: CourtStandard, frames=None):
        self.std = std
        self.fi = frames
        self.court_to_ref: dict[int, np.ndarray] = {}
        self.ref_to_court: dict[int, np.ndarray] = {}
        self.static_court_to_img: np.ndarray | None = None
        self.views: list[dict] = []
        self._ref_points: dict[int, tuple[list, list]] = {}

    @property
    def available(self) -> bool:
        return bool(self.court_to_ref) or self.static_court_to_img is not None

    def add_view(self, frame: int, court_pts, image_pts) -> dict:
        """Add landmark correspondences clicked on ``frame``.

        All views of the same camera reference are pooled (in reference
        coordinates) into a single court->reference fit, so landmarks from
        both ends of a panning shot constrain one homography.
        """
        court_pts = np.asarray(court_pts, float)
        image_pts = np.asarray(image_pts, float)
        rms = None
        H_ci = None
        if len(court_pts) >= 4:
            H_ci, rms = fit_homography(court_pts, image_pts)
        info = {"frame": int(frame), "points": len(court_pts), "rms_px": None if rms is None else round(rms, 2), "mode": None}
        if self.fi is not None and self.fi.registered(frame):
            ref = self.fi.ref_of(frame)
            ref_pts = apply_homography(self.fi.H[int(frame)], image_pts)
            pool = self._ref_points.setdefault(ref, ([], []))
            pool[0].extend(map(tuple, court_pts))
            pool[1].extend(map(tuple, ref_pts))
            if len(pool[0]) >= 4:
                H, rms_all = fit_homography(pool[0], pool[1])
                self.court_to_ref[ref] = H
                self.ref_to_court[ref] = np.linalg.inv(H)
                info.update(pooled_rms_ref_px=round(rms_all, 2))
            info.update(mode="registered", ref=ref, pooled_points=len(pool[0]))
        else:
            if H_ci is None:
                raise ValueError(f"Calibration view at frame {frame} needs at least 4 points (frame not registered)")
            if self.static_court_to_img is None:
                self.static_court_to_img = H_ci
            info.update(mode="static")
        self.views.append(info)
        return info

    @classmethod
    def from_config(cls, court_cfg, frames) -> "CourtMapper":
        data = load_calibration_file(court_cfg.calibration)
        std = get_standard(data.get("standard") or court_cfg.standard)
        mapper = cls(std, frames)
        for view in data["views"]:
            court, image = parse_calibration_points(view, std)
            mapper.add_view(int(view["frame"]), court, image)
        return mapper

    def _H_img_to_court(self, frame: int) -> np.ndarray | None:
        if self.fi is not None and self.fi.registered(frame):
            ref = self.fi.ref_of(frame)
            if ref in self.ref_to_court:
                return self.ref_to_court[ref] @ self.fi.H[int(frame)]
            return None
        if self.static_court_to_img is not None and (self.fi is None or not self.fi.H):
            return np.linalg.inv(self.static_court_to_img)
        return None

    def covers(self, frame: int) -> bool:
        return self._H_img_to_court(frame) is not None

    def to_court(self, frame: int, pts) -> np.ndarray | None:
        H = self._H_img_to_court(frame)
        return None if H is None else apply_homography(H, pts)

    def to_image(self, frame: int, court_pts) -> np.ndarray | None:
        H = self._H_img_to_court(frame)
        return None if H is None else apply_homography(np.linalg.inv(H), court_pts)

    def to_dict(self) -> dict:
        return {"standard": self.std.name, "views": self.views,
                "camera_references_calibrated": sorted(int(r) for r in self.court_to_ref)}
