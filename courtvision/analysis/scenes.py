"""Broadcast scene-cut detection (ported from make_miss_partB_v2.py).

A cut is declared when the down-sampled frame difference and the HSV
histogram correlation both cross their soft thresholds, or either crosses its
hard threshold. Camera pans move content but keep the colour histogram, so the
combined rule avoids flagging pans as cuts.
"""

from __future__ import annotations

import cv2
import numpy as np
import pandas as pd

from courtvision.config import SceneConfig


class SceneCutDetector:
    def __init__(self, cfg: SceneConfig):
        self.cfg = cfg
        self._prev = None

    @staticmethod
    def signature(frame: np.ndarray):
        small = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [32, 32], [0, 180, 0, 256])
        cv2.normalize(hist, hist)
        return small, hist

    def update(self, frame: np.ndarray) -> tuple[float, float, bool]:
        """Return (mean_abs_diff, hist_correlation, is_cut) versus the previous frame."""
        sig = self.signature(frame)
        prev, self._prev = self._prev, sig
        if prev is None:
            return 0.0, 1.0, False
        diff = float(np.mean(cv2.absdiff(prev[0], sig[0])))
        corr = float(cv2.compareHist(prev[1], sig[1], cv2.HISTCMP_CORREL))
        return diff, corr, self.is_cut(diff, corr)

    def is_cut(self, diff: float, corr: float) -> bool:
        c = self.cfg
        if not c.enabled:
            return False
        if diff >= c.hard_diff_threshold or corr <= c.hard_hist_threshold:
            return True
        return diff >= c.diff_threshold and corr <= c.hist_threshold

    def reset(self) -> None:
        self._prev = None


def assign_scenes(frames: pd.DataFrame, min_scene_frames: int) -> pd.Series:
    """Number scenes from the per-frame ``is_cut`` flags.

    Cuts closer together than ``min_scene_frames`` (flashes, graphic wipes)
    are merged into the following scene.
    """
    scene_ids = np.zeros(len(frames), dtype=int)
    scene = 0
    last_cut_row = -(10**9)
    cuts = frames["is_cut"].to_numpy(dtype=bool)
    for i in range(len(frames)):
        if i > 0 and cuts[i]:
            if i - last_cut_row >= min_scene_frames:
                scene += 1
            last_cut_row = i
        scene_ids[i] = scene
    return pd.Series(scene_ids, index=frames.index, name="scene")
