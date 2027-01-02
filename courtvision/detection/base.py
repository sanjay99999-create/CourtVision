from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from courtvision.entities import BACKBOARD, BALL, HOOP, PERSON


@dataclass
class Detection:
    label: str
    x1: float
    y1: float
    x2: float
    y2: float
    conf: float
    source: str = ""
    orange: float = float("nan")
    shape: float = float("nan")
    size: float = float("nan")

    @property
    def cx(self) -> float:
        return (self.x1 + self.x2) / 2.0

    @property
    def cy(self) -> float:
        return (self.y1 + self.y2) / 2.0

    @property
    def w(self) -> float:
        return self.x2 - self.x1

    @property
    def h(self) -> float:
        return self.y2 - self.y1

    def box(self) -> np.ndarray:
        return np.array([self.x1, self.y1, self.x2, self.y2], dtype=float)


class Detector(Protocol):
    name: str

    def detect(self, frame: np.ndarray, labels: set[str]) -> list[Detection]:
        """Detect the requested canonical labels in one BGR frame."""


def canonical_label(name: str) -> str | None:
    """Map a model class name to a canonical CourtVision label."""
    n = name.lower().strip().replace("_", " ").replace("-", " ")
    if "made" in n:
        return None  # e.g. "Made Basket" in the Roboflow broadcast dataset
    if "backboard" in n or n == "board":
        return BACKBOARD
    if "hoop" in n or n in {"rim", "basket", "net", "basketball rim", "goal"}:
        return HOOP
    if n in {"sports ball", "ball", "basketball"} or n.endswith(" ball"):
        return BALL
    if n in {"person", "player", "players", "people", "referee"}:
        return PERSON
    return None
