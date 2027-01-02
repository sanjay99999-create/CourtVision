import numpy as np
import pandas as pd
import pytest

from courtvision.detection.store import H_COLUMNS
from courtvision.entities import VideoInfo
from courtvision.frames import FrameIndex


def make_frames(n: int, fps: float = 30.0, H_fn=None, scenes=None) -> FrameIndex:
    """FrameIndex with optional per-frame registration (H_fn(frame) -> 3x3 frame->ref)."""
    rows = []
    for f in range(n):
        rec = {"frame": f, "time": f / fps, "scene": scenes[f] if scenes is not None else 0}
        if H_fn is not None:
            H = H_fn(f)
            rec.update({"reg_ok": True, "ref_id": 0, **dict(zip(H_COLUMNS, np.asarray(H, float).reshape(-1)))})
        rows.append(rec)
    return FrameIndex(pd.DataFrame(rows), fps)


@pytest.fixture
def info():
    return VideoInfo("synthetic.mp4", 30.0, 300, 1280, 720)


def det_rows(rows):
    """rows: (frame, label, cx, cy, w, h, conf[, orange, shape, size])"""
    out = []
    for r in rows:
        f, label, cx, cy, w, h, conf = r[:7]
        extra = list(r[7:]) + [np.nan] * (3 - len(r[7:]))
        out.append((f, label, cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, conf, "test", *extra))
    return pd.DataFrame(out, columns=["frame", "label", "x1", "y1", "x2", "y2", "conf", "source", "orange", "shape", "size"])
