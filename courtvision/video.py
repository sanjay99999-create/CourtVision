"""Video input/output with validation and graceful fallbacks."""

from __future__ import annotations

import logging
import shutil
import subprocess
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

from courtvision.entities import VideoInfo

log = logging.getLogger(__name__)

VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v", ".mpg", ".mpeg", ".wmv"}


class VideoError(RuntimeError):
    pass


def probe_video(path: str | Path, start_s: float | None = None, end_s: float | None = None) -> VideoInfo:
    """Open a video, validate it and return its metadata.

    ``start_s``/``end_s`` restrict analysis to a time window.
    """
    path = Path(path)
    if not path.exists():
        raise VideoError(f"Video not found: {path}")
    if path.is_dir():
        raise VideoError(f"Expected a video file but got a directory: {path}")
    if path.suffix.lower() not in VIDEO_EXTENSIONS:
        log.warning("Unusual video extension '%s'; attempting to open anyway", path.suffix)
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise VideoError(f"OpenCV could not open the video (unsupported codec or corrupt file): {path}")
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        ok, frame = cap.read()
        if not ok or frame is None:
            raise VideoError(f"Video contains no decodable frames: {path}")
        if width <= 0 or height <= 0:
            height, width = frame.shape[:2]
    finally:
        cap.release()
    if not (1.0 <= fps <= 480.0):
        log.warning("Video reports implausible FPS %.3f; assuming 30 FPS", fps)
        fps = 30.0
    if count <= 0:
        count = _count_frames(path)
    start = 0
    end = None
    if start_s is not None:
        start = max(0, int(round(start_s * fps)))
    if end_s is not None:
        end = max(start + 1, int(round(end_s * fps)))
    if count and start >= count:
        raise VideoError(f"Start time {start_s}s is beyond the end of the video ({count / fps:.1f}s)")
    return VideoInfo(str(path), fps, count, width, height, start, end)


def _count_frames(path: Path) -> int:
    cap = cv2.VideoCapture(str(path))
    n = 0
    while cap.grab():
        n += 1
    cap.release()
    return n


class FrameReader:
    """Sequential frame reader honouring the analysis window of a VideoInfo.

    Container frame counts can be wrong (e.g. truncated WebM), so iteration
    always stops at the first frame that fails to decode.
    """

    def __init__(self, info: VideoInfo):
        self.info = info

    def __iter__(self) -> Iterator[tuple[int, np.ndarray]]:
        cap = cv2.VideoCapture(self.info.path)
        if not cap.isOpened():
            raise VideoError(f"Could not open video: {self.info.path}")
        try:
            idx = _seek(cap, self.info.start_frame)
            end = self.info.end_frame
            while end is None or idx < end:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                yield idx, frame
                idx += 1
        finally:
            cap.release()


def _seek(cap: cv2.VideoCapture, frame: int) -> int:
    if frame <= 0:
        return 0
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
    pos = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
    if pos == frame:
        return frame
    # Imprecise seek support: rewind and skip sequentially.
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    idx = 0
    while idx < frame and cap.grab():
        idx += 1
    return idx


def read_frame(path: str, frame: int) -> np.ndarray | None:
    cap = cv2.VideoCapture(path)
    try:
        idx = _seek(cap, frame)
        if idx != frame:
            return None
        ok, img = cap.read()
        return img if ok else None
    finally:
        cap.release()


def read_frames(path: str | Path, frames) -> dict[int, np.ndarray]:
    """Read several frames by index (seeks for long hops, sequential reads for short ones)."""
    want = sorted({int(f) for f in frames})
    out: dict[int, np.ndarray] = {}
    if not want:
        return out
    cap = cv2.VideoCapture(str(path))
    try:
        nxt = None                                  # index returned by the next read()
        for f in want:
            if nxt is None or f < nxt or f - nxt > 90:
                nxt = _seek(cap, f)
            while nxt < f and cap.grab():
                nxt += 1
            if nxt != f:
                break
            ok, img = cap.read()
            if not ok:
                break
            out[f] = img
            nxt += 1
    finally:
        cap.release()
    return out


def _ffmpeg_exe() -> str | None:
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return shutil.which("ffmpeg")


class VideoWriter:
    """Writes BGR frames to MP4.

    Uses an ffmpeg binary (imageio-ffmpeg or system ffmpeg) to produce
    browser-friendly H.264 when available, else OpenCV's mp4v codec.
    """

    def __init__(self, path: str | Path, fps: float, size: tuple[int, int]):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.size = size
        self.codec = None
        self._proc = None
        self._cv = None
        exe = _ffmpeg_exe()
        if exe:
            cmd = [
                exe, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                "-s", f"{size[0]}x{size[1]}", "-r", f"{fps:.6f}", "-i", "-",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
                "-movflags", "+faststart", str(self.path),
            ]
            try:
                self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
                self.codec = "h264"
            except OSError:
                self._proc = None
        if self._proc is None:
            # Without an ffmpeg binary, mp4v is the codec OpenCV wheels always ship.
            for fourcc in ("mp4v", "MJPG"):
                writer = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*fourcc), fps, size)
                if writer.isOpened():
                    self._cv = writer
                    self.codec = fourcc
                    break
                writer.release()
        if self._proc is None and self._cv is None:
            raise VideoError(f"Could not create video writer for {self.path}")

    def write(self, frame: np.ndarray) -> None:
        if frame.shape[1] != self.size[0] or frame.shape[0] != self.size[1]:
            frame = cv2.resize(frame, self.size)
        if self._proc is not None:
            self._proc.stdin.write(np.ascontiguousarray(frame).tobytes())
        else:
            self._cv.write(frame)

    def close(self) -> None:
        if self._proc is not None:
            self._proc.stdin.close()
            err = self._proc.stderr.read().decode(errors="ignore")
            code = self._proc.wait()
            if code != 0:
                raise VideoError(f"ffmpeg failed writing {self.path}: {err.strip()[:300]}")
            self._proc = None
        if self._cv is not None:
            self._cv.release()
            self._cv = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
