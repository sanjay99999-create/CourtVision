"""Image evidence computed on detector crops.

* Ball verification (``orange_support`` / ``shape_support``) is ported from
  detection_partB.py. It never creates a ball; it only scores detector
  candidates so the tracker can prefer ball-like ones.
* ``jersey_descriptor`` summarises torso colours for team clustering.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

ORANGE_LOW_1 = np.array([3, 55, 55])
ORANGE_HIGH_1 = np.array([28, 255, 255])
ORANGE_LOW_2 = np.array([0, 40, 40])
ORANGE_HIGH_2 = np.array([35, 255, 255])

JERSEY_DIM = 28


def _crop(frame: np.ndarray, x1: float, y1: float, x2: float, y2: float) -> np.ndarray:
    h, w = frame.shape[:2]
    x1 = max(0, min(w - 1, int(round(x1))))
    y1 = max(0, min(h - 1, int(round(y1))))
    x2 = max(x1 + 1, min(w, int(round(x2))))
    y2 = max(y1 + 1, min(h, int(round(y2))))
    return frame[y1:y2, x1:x2]


def _orange_mask(crop: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    return cv2.bitwise_or(cv2.inRange(hsv, ORANGE_LOW_1, ORANGE_HIGH_1), cv2.inRange(hsv, ORANGE_LOW_2, ORANGE_HIGH_2))


def orange_support(frame: np.ndarray, box) -> float:
    crop = _crop(frame, *box[:4])
    if crop.size == 0:
        return 0.0
    mask = _orange_mask(crop)
    return float(min(1.0, 3.0 * np.count_nonzero(mask) / max(1, mask.size)))


def shape_support(frame: np.ndarray, box) -> float:
    """Best circularity of orange regions inside the box (0..1)."""
    crop = _crop(frame, *box[:4])
    if crop.size == 0:
        return 0.0
    contours, _ = cv2.findContours(_orange_mask(crop), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best = 0.0
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < 2:
            continue
        perimeter = cv2.arcLength(contour, True)
        if perimeter <= 1e-6:
            continue
        best = max(best, min(1.0, 4.0 * math.pi * area / (perimeter * perimeter)))
    return float(best)


def size_support(radius: float, person_heights) -> float:
    """Plausibility of a ball radius given player box heights in the same frame.

    A basketball (0.24 m) is ~12% of a player's height (~2 m), so its radius is
    ~6% of the median player box height. Returns NaN without players.
    """
    if person_heights is None or len(person_heights) == 0:
        return float("nan")
    expected = 0.06 * float(np.median(person_heights))
    if expected <= 0 or radius <= 0:
        return float("nan")
    z = math.log(radius / expected) / 0.4
    return float(math.exp(-0.5 * z * z))


def torso_crop(frame: np.ndarray, box) -> np.ndarray:
    x1, y1, x2, y2 = box[:4]
    w, h = x2 - x1, y2 - y1
    return _crop(frame, x1 + 0.28 * w, y1 + 0.18 * h, x2 - 0.28 * w, y1 + 0.52 * h)


def jersey_descriptor(frame: np.ndarray, box) -> tuple[np.ndarray, np.ndarray] | None:
    """Return (28-bin colour histogram, median BGR colour) for the torso.

    Low-saturation pixels are binned by brightness (black..white jerseys);
    saturated pixels by hue x saturation. The histogram is L1-normalised.
    """
    crop = torso_crop(frame, box)
    if crop.size < 12 or crop.shape[0] < 3 or crop.shape[1] < 2:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(np.int32)
    hue, sat, val = hsv[:, 0], hsv[:, 1], hsv[:, 2]
    achromatic = (sat < 60) | (val < 45)
    feat = np.zeros(JERSEY_DIM, dtype=np.float32)
    if achromatic.any():
        vb = np.clip(val[achromatic] * 4 // 256, 0, 3)
        np.add.at(feat, vb, 1.0)
    chroma = ~achromatic
    if chroma.any():
        hb = np.clip(hue[chroma] * 12 // 180, 0, 11)
        sb = (sat[chroma] >= 150).astype(np.int32)
        np.add.at(feat, 4 + hb * 2 + sb, 1.0)
    total = feat.sum()
    if total <= 0:
        return None
    feat /= total
    color = np.median(crop.reshape(-1, 3), axis=0).astype(np.uint8)
    return feat, color
