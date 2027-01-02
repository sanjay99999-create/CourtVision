"""Shared data structures and vocabulary.

Status vocabulary used across all outputs so that confirmed observations are
never confused with inferred ones:

* ball point status: ``detected`` (a detector observation linked to the ball
  path) or ``interpolated`` (a short gap filled between two detections).
* event status: ``confirmed`` (strong direct evidence), ``probable`` (moderate
  evidence) or ``candidate`` (weak / unverified - not counted in statistics).
* shot outcome: ``made``, ``missed`` or ``unknown``.
* attribution source: ``observed``, ``inferred`` or ``unknown``.
* location source: ``calibrated``, ``estimated`` or ``unavailable``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

BALL = "ball"
PERSON = "person"
HOOP = "hoop"
BACKBOARD = "backboard"
LABELS = (BALL, PERSON, HOOP, BACKBOARD)

DETECTED = "detected"
INTERPOLATED = "interpolated"

CONFIRMED = "confirmed"
PROBABLE = "probable"
CANDIDATE = "candidate"

MADE = "made"
MISSED = "missed"
UNKNOWN = "unknown"

OBSERVED = "observed"
INFERRED = "inferred"

CALIBRATED = "calibrated"
ESTIMATED = "estimated"
UNAVAILABLE = "unavailable"

TEAM_A = "A"
TEAM_B = "B"
TEAM_OTHER = "other"


@dataclass(frozen=True)
class VideoInfo:
    path: str
    fps: float
    frame_count: int
    width: int
    height: int
    start_frame: int = 0
    end_frame: int | None = None   # exclusive

    @property
    def duration(self) -> float:
        return self.frame_count / self.fps if self.fps > 0 else 0.0

    @property
    def last_frame(self) -> int:
        return (self.end_frame if self.end_frame is not None else self.frame_count) - 1

    def time_of(self, frame: float) -> float:
        return float(frame) / self.fps if self.fps > 0 else 0.0

    def frames_for(self, seconds: float) -> int:
        return max(1, int(round(seconds * self.fps)))

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["duration"] = self.duration
        return d


@dataclass
class ShotLocation:
    image_x: float | None = None          # shooter foot point in the frame
    image_y: float | None = None
    court_x: float | None = None          # metres, court-centred coordinates
    court_y: float | None = None
    distance_m: float | None = None       # to the attacked basket
    zone: str | None = None
    source: str = UNAVAILABLE


@dataclass
class Shot:
    shot_id: int
    rim_frame: int                        # closest approach of the ball to the rim
    rim_time: float
    status: str
    confidence: float
    release_frame: int | None = None
    release_time: float | None = None
    apex_frame: int | None = None
    hoop_id: int | None = None
    shooter_track: int | None = None
    shooter_team: str | None = None
    team_source: str = UNKNOWN
    outcome: str = UNKNOWN
    outcome_confidence: float = 0.0
    outcome_reason: str = ""
    location: ShotLocation = field(default_factory=ShotLocation)
    value: int | None = None              # 2 or 3 when known
    value_source: str = UNAVAILABLE
    points: int = 0                       # points credited (made shots only)
    second_chance: bool = False
    period: str | None = None
    evidence: dict[str, Any] = field(default_factory=dict)

    @property
    def counted(self) -> bool:
        return self.status in (CONFIRMED, PROBABLE)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Rebound:
    rebound_id: int
    shot_id: int
    frame: int
    time: float
    player_track: int | None
    team: str | None
    kind: str                              # offensive | defensive | unknown
    confidence: float
    location: ShotLocation = field(default_factory=ShotLocation)
    evidence: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PossessionSegment:
    team: str | None
    start_frame: int
    end_frame: int
    start_time: float
    end_time: float
    holder_tracks: list[int] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
