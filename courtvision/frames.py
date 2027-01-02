"""Per-frame scene and camera-registration lookup shared by later stages."""

from __future__ import annotations

import numpy as np
import pandas as pd

from courtvision.detection.store import H_COLUMNS
from courtvision.geometry import apply_homography


class FrameIndex:
    def __init__(self, frames: pd.DataFrame, fps: float):
        self.fps = fps
        self.df = frames.set_index("frame", drop=False).sort_index()
        self.frames = self.df["frame"].to_numpy()
        self.scene = dict(zip(self.frames, self.df["scene"].to_numpy()))
        self.H: dict[int, np.ndarray] = {}
        self.ref: dict[int, int] = {}
        if "reg_ok" in self.df.columns:
            ok = self.df["reg_ok"].astype(bool).to_numpy()
            hs = self.df[H_COLUMNS].to_numpy(dtype=float)
            refs = self.df["ref_id"].to_numpy()
            for f, good, h, r in zip(self.frames, ok, hs, refs):
                if good and np.all(np.isfinite(h)):
                    self.H[int(f)] = h.reshape(3, 3)
                    self.ref[int(f)] = int(r)
        self._Hinv: dict[int, np.ndarray] = {}

    @property
    def first(self) -> int:
        return int(self.frames[0])

    @property
    def last(self) -> int:
        return int(self.frames[-1])

    def time(self, frame: float) -> float:
        return float(frame) / self.fps

    def scene_of(self, frame: int) -> int:
        return int(self.scene.get(int(frame), -1))

    def registered(self, frame: int) -> bool:
        return int(frame) in self.H

    def ref_of(self, frame: int) -> int | None:
        return self.ref.get(int(frame))

    def H_inv(self, frame: int) -> np.ndarray | None:
        frame = int(frame)
        if frame not in self.H:
            return None
        if frame not in self._Hinv:
            self._Hinv[frame] = np.linalg.inv(self.H[frame])
        return self._Hinv[frame]

    def scale(self, frame: int) -> float:
        """Image-to-reference scale factor around the frame centre."""
        H = self.H.get(int(frame))
        if H is None:
            return 1.0
        a = H[:2, :2] / H[2, 2]
        return float(np.sqrt(abs(np.linalg.det(a))))

    def to_ref(self, frame: int, pts) -> np.ndarray | None:
        H = self.H.get(int(frame))
        return None if H is None else apply_homography(H, pts)

    def to_image(self, frame: int, pts_ref) -> np.ndarray | None:
        Hi = self.H_inv(frame)
        return None if Hi is None else apply_homography(Hi, pts_ref)

    def same_camera(self, a: int, b: int) -> bool:
        ra, rb = self.ref.get(int(a)), self.ref.get(int(b))
        return ra is not None and ra == rb

    def image_motion(self, src: int, dst: int) -> np.ndarray | None:
        """Homography mapping frame ``src`` pixels to frame ``dst`` pixels."""
        if not self.same_camera(src, dst):
            return None
        return self.H_inv(dst) @ self.H[int(src)]

    def scenes(self) -> list[tuple[int, int, int]]:
        """(scene_id, first_frame, last_frame) in order."""
        out = []
        for sid, grp in self.df.groupby("scene", sort=True):
            out.append((int(sid), int(grp["frame"].min()), int(grp["frame"].max())))
        return out
