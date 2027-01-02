"""Ultralytics YOLO detection backend.

Works with the project's checkpoints (custom ball model, three-class
backboard/ball/hoop model), COCO models (person + "sports ball") and
open-vocabulary YOLOE / YOLO-World models (text prompts). Model class names
are mapped to canonical labels automatically (see ``canonical_label``) and can
be overridden with ``models.class_map``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from courtvision.assets import resolve_model
from courtvision.config import Config
from courtvision.detection.base import Detection, canonical_label
from courtvision.entities import BACKBOARD, BALL, HOOP, PERSON

log = logging.getLogger(__name__)


@dataclass
class _Job:
    path: str
    labels: set[str]
    description: str
    model: object = None
    class_ids: dict[int, str] = field(default_factory=dict)
    open_vocab: bool = False


class UltralyticsBackend:
    name = "yolo"

    def __init__(self, cfg: Config):
        try:
            from ultralytics import YOLO  # noqa: F401
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise RuntimeError("ultralytics is not installed. Run: pip install -r requirements.txt") from exc
        self.cfg = cfg
        m = cfg.models
        ball = resolve_model("ball", m.ball)
        hoop = resolve_model("hoop", m.hoop)
        person = resolve_model("person", m.person)
        self.provenance = {"ball": ball.description, "hoop": hoop.description, "person": person.description}
        self.paths = {"ball": ball.path, "hoop": hoop.path, "person": person.path}

        jobs: dict[str, _Job] = {}

        def add(path: str | None, labels: set[str], desc: str) -> None:
            if not path:
                return
            key = str(Path(path).resolve()) if Path(path).exists() else path
            if key in jobs:
                jobs[key].labels |= labels
            else:
                jobs[key] = _Job(path=path, labels=set(labels), description=desc)

        add(person.path, {PERSON}, person.description)
        if ball.path:
            add(ball.path, {BALL}, ball.description)
        else:
            # detection_partB.py approach: COCO sports ball + visual verification.
            add(person.path, {BALL}, "COCO sports ball class")
            self.provenance["ball"] = "COCO 'sports ball' class of the person model + orange/shape verification"
        if hoop.path:
            add(hoop.path, {HOOP, BACKBOARD}, hoop.description)
        self.jobs = list(jobs.values())
        for job in self.jobs:
            self._load(job)
        self.available = {label for j in self.jobs for label in j.class_ids.values()}
        missing = {BALL, PERSON} - self.available
        if missing:
            raise RuntimeError(f"Configured models provide no {sorted(missing)} class; check models.* settings")

    def _load(self, job: _Job) -> None:
        from ultralytics import YOLO

        name = Path(job.path).name.lower()
        job.open_vocab = "yoloe" in name or "world" in name
        log.info("Loading model %s (%s) for %s", job.path, job.description, sorted(job.labels))
        if job.open_vocab:
            prompts: list[str] = []
            owners: list[str] = []
            for label in sorted(job.labels):
                for p in self.cfg.models.prompts.get(label, [label]):
                    prompts.append(p)
                    owners.append(label)
            if "yoloe" in name:
                from ultralytics import YOLOE

                job.model = YOLOE(job.path)
                job.model.set_classes(prompts, job.model.get_text_pe(prompts))
            else:
                job.model = YOLO(job.path)
                job.model.set_classes(prompts)
            job.class_ids = {i: owners[i] for i in range(len(prompts))}
            return
        job.model = YOLO(job.path)
        names = job.model.names if isinstance(job.model.names, dict) else dict(enumerate(job.model.names))
        overrides = {k.lower(): v for k, v in self.cfg.models.class_map.items()}
        for cid, cname in names.items():
            label = overrides.get(str(cname).lower()) or canonical_label(str(cname))
            if label in job.labels:
                job.class_ids[int(cid)] = label
        if not job.class_ids:
            log.warning("Model %s exposes none of %s (classes: %s)", job.path, sorted(job.labels), names)

    def _conf_for(self, label: str) -> float:
        m = self.cfg.models
        return {BALL: m.ball_conf, PERSON: m.person_conf, HOOP: m.hoop_conf, BACKBOARD: m.hoop_conf}[label]

    def detect(self, frame: np.ndarray, labels: set[str]) -> list[Detection]:
        out: list[Detection] = []
        m = self.cfg.models
        for job in self.jobs:
            wanted = {cid: lab for cid, lab in job.class_ids.items() if lab in labels}
            if not wanted:
                continue
            conf = min(self._conf_for(lab) for lab in wanted.values())
            kwargs = dict(imgsz=m.imgsz, conf=conf, device=m.device, verbose=False, max_det=100)
            if m.half:
                kwargs["half"] = True
            if not job.open_vocab:
                kwargs["classes"] = sorted(wanted)
            result = job.model.predict(frame, **kwargs)[0]
            boxes = result.boxes
            if boxes is None or len(boxes) == 0:
                continue
            xyxy = boxes.xyxy.cpu().numpy()
            confs = boxes.conf.cpu().numpy()
            clss = boxes.cls.cpu().numpy().astype(int)
            for (x1, y1, x2, y2), c, k in zip(xyxy, confs, clss):
                label = wanted.get(int(k))
                if label is None or c < self._conf_for(label):
                    continue
                out.append(Detection(label, float(x1), float(y1), float(x2), float(y2), float(c), Path(job.path).stem))
        return out


class SingleModelDetector(UltralyticsBackend):
    """One checkpoint used for a chosen set of labels (supplementary passes)."""

    def __init__(self, cfg: Config, path: str, labels: set[str]):
        try:
            from ultralytics import YOLO  # noqa: F401
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise RuntimeError("ultralytics is not installed. Run: pip install -r requirements.txt") from exc
        self.cfg = cfg
        self.jobs = [_Job(path=path, labels=set(labels), description=f"supplementary: {Path(path).name}")]
        self._load(self.jobs[0])
        self.available = set(self.jobs[0].class_ids.values())
        if not self.available:
            raise RuntimeError(f"{path} provides none of {sorted(labels)}")
        self.provenance = {lab: self.jobs[0].description for lab in self.available}
