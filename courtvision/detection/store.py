"""On-disk formats for detection-stage outputs (CSV/NPZ, human-inspectable)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DET_COLUMNS = ["frame", "label", "x1", "y1", "x2", "y2", "conf", "source", "orange", "shape", "size"]
H_COLUMNS = [f"h{i}{j}" for i in range(3) for j in range(3)]

DETECTIONS_FILE = "detections.csv.gz"
FRAMES_FILE = "frames.csv.gz"
FEATURES_FILE = "person_features.npz"


def save_detections(df: pd.DataFrame, out_dir: Path) -> Path:
    path = Path(out_dir) / DETECTIONS_FILE
    df[DET_COLUMNS].to_csv(path, index=False, float_format="%.3f")
    return path


def load_detections(out_dir: Path) -> pd.DataFrame:
    path = Path(out_dir) / DETECTIONS_FILE
    df = pd.read_csv(path)
    for optional in ("orange", "shape", "size"):
        if optional not in df.columns:
            df[optional] = np.nan
    missing = set(DET_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"{path} is missing columns {sorted(missing)}")
    df["frame"] = df["frame"].astype(int)
    df["source"] = df["source"].astype(str)
    return df


def save_frames(df: pd.DataFrame, out_dir: Path) -> Path:
    path = Path(out_dir) / FRAMES_FILE
    df.to_csv(path, index=False, float_format="%.6g")
    return path


def load_frames(out_dir: Path) -> pd.DataFrame:
    df = pd.read_csv(Path(out_dir) / FRAMES_FILE)
    df["frame"] = df["frame"].astype(int)
    return df


def frame_homographies(frames: pd.DataFrame) -> dict[int, np.ndarray]:
    """frame -> 3x3 homography (frame pixels -> reference) for registered frames."""
    out: dict[int, np.ndarray] = {}
    if "reg_ok" not in frames.columns:
        return out
    ok = frames[frames["reg_ok"].astype(bool)]
    values = ok[H_COLUMNS].to_numpy(dtype=float)
    for f, h in zip(ok["frame"].to_numpy(), values):
        out[int(f)] = h.reshape(3, 3)
    return out


def save_features(out_dir: Path, rows: list[int], frames: list[int], feats: list[np.ndarray], colors: list[np.ndarray]) -> Path:
    path = Path(out_dir) / FEATURES_FILE
    np.savez_compressed(
        path,
        det_row=np.asarray(rows, dtype=np.int64),
        frame=np.asarray(frames, dtype=np.int64),
        feature=np.asarray(feats, dtype=np.float32).reshape(len(rows), -1),
        color=np.asarray(colors, dtype=np.uint8).reshape(len(rows), 3),
    )
    return path


def load_features(out_dir: Path) -> dict[str, np.ndarray]:
    path = Path(out_dir) / FEATURES_FILE
    if not path.exists():
        return {"det_row": np.zeros(0, int), "frame": np.zeros(0, int), "feature": np.zeros((0, 28)), "color": np.zeros((0, 3))}
    with np.load(path) as data:
        return {k: data[k] for k in data.files}
