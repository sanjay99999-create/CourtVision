"""Pixel-colour detector for CourtVision's synthetic footage.

This backend exists so the complete pipeline (video in -> report out) can be
exercised and scored without neural-network weights. It relies on the
synthetic palette (``courtvision.synthetic.generator.PALETTE``) and is NOT a
substitute for the YOLO models on real footage.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from courtvision.detection.base import Detection
from courtvision.entities import BACKBOARD, BALL, HOOP, PERSON

K3 = np.ones((3, 3), np.uint8)


def _components(mask: np.ndarray, min_area: int):
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area >= min_area:
            yield int(x), int(y), int(w), int(h), int(area)


class SyntheticColorDetector:
    name = "color"
    provenance = {
        "ball": "synthetic colour detector (validation only)",
        "person": "synthetic colour detector (validation only)",
        "hoop": "synthetic colour detector (validation only)",
    }

    def __init__(self, *_args, **_kwargs):
        self.available = {BALL, PERSON, HOOP, BACKBOARD}

    def detect(self, frame: np.ndarray, labels: set[str]) -> list[Detection]:
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        out: list[Detection] = []
        if BALL in labels:
            out += self._balls(hsv)
        if PERSON in labels:
            out += self._people(frame, hsv)
        if labels & {HOOP, BACKBOARD}:
            out += self._hoops(hsv)
        return out

    @staticmethod
    def _balls(hsv) -> list[Detection]:
        mask = cv2.inRange(hsv, (8, 150, 150), (18, 255, 255))
        dets = []
        for x, y, w, h, area in _components(mask, 5):
            r = max(w, h) / 2.0
            fill = area / (math.pi * r * r)
            aspect = min(w, h) / max(w, h)
            if aspect < 0.45 or r > 40:
                continue
            conf = float(np.clip(0.35 + 0.4 * min(1.0, fill) + 0.25 * aspect, 0, 0.99))
            dets.append(Detection(BALL, x - 0.5, y - 0.5, x + w + 0.5, y + h + 0.5, conf, "color"))
        return dets

    @staticmethod
    def _people(frame, hsv) -> list[Detection]:
        b, g, r = cv2.split(frame)
        white = ((b > 212) & (g > 212) & (r > 212) & (hsv[..., 1] < 40)).astype(np.uint8) * 255
        red = cv2.inRange(hsv, (0, 160, 140), (6, 255, 230)) | cv2.inRange(hsv, (174, 160, 140), (180, 255, 230))
        navy = cv2.inRange(hsv, (100, 170, 80), (116, 255, 160))
        gray = cv2.inRange(hsv, (0, 0, 125), (180, 35, 175))
        white = cv2.morphologyEx(white, cv2.MORPH_OPEN, K3, iterations=2)
        red = cv2.morphologyEx(red, cv2.MORPH_OPEN, K3, iterations=2)
        navy = cv2.morphologyEx(navy, cv2.MORPH_OPEN, K3, iterations=1)
        gray = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, np.ones((3, 7), np.uint8))
        gray = cv2.morphologyEx(gray, cv2.MORPH_OPEN, K3, iterations=1)
        vert = np.ones((9, 3), np.uint8)
        dets = []
        for mask, frac in ((cv2.morphologyEx(white | red, cv2.MORPH_CLOSE, vert), 0.48),
                           (cv2.morphologyEx(navy, cv2.MORPH_CLOSE, vert), 0.48),
                           (gray, 0.32)):
            for x, y, w, h, area in _components(mask, 40):
                if h < 6 or w < 3 or w > 2.2 * h:
                    continue
                full_h = h / frac
                if full_h * 0.30 < w * 0.6:
                    full_h = w / 0.30 * 0.9
                top = y - 0.18 * full_h
                body_w = 0.30 * full_h
                cx = x + w / 2.0
                conf = float(np.clip(0.55 + 0.4 * area / max(1.0, w * h), 0, 0.97))
                dets.append(Detection(PERSON, cx - 0.625 * body_w, top, cx + 0.625 * body_w, top + full_h, conf, "color"))
        return dets

    @staticmethod
    def _hoops(hsv) -> list[Detection]:
        board = cv2.inRange(hsv, (0, 0, 175), (180, 45, 222))
        board = cv2.morphologyEx(board, cv2.MORPH_OPEN, K3, iterations=2)
        rim = cv2.inRange(hsv, (0, 170, 140), (6, 255, 235)) | cv2.inRange(hsv, (174, 170, 140), (180, 255, 235))
        dets = []
        for x, y, w, h, area in _components(board, 150):
            if not (0.5 <= w / max(1, h) <= 3.5) or area < 0.45 * w * h:
                continue
            dets.append(Detection(BACKBOARD, x, y, x + w, y + h, 0.85, "color"))
            sx1, sy1 = max(0, x - w // 2), y + int(0.4 * h)
            sx2, sy2 = min(hsv.shape[1], x + w + w // 2), min(hsv.shape[0], y + h + h)
            sub = rim[sy1:sy2, sx1:sx2]
            if sub.size == 0:
                continue
            best = None
            for rx, ry, rw, rh, rarea in _components(sub, 6):
                if rw < 6 or rw < 1.4 * rh * 0.5:
                    continue
                if best is None or rarea > best[4]:
                    best = (rx, ry, rw, rh, rarea)
            if best is None:
                continue
            rx, ry, rw, rh, _ = best
            x1, y1 = sx1 + rx, sy1 + ry
            dets.append(Detection(HOOP, x1, y1, x1 + rw, y1 + rh + 0.9 * rw, 0.8, "color"))
        return dets
