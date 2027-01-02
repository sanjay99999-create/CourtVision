"""Locate model checkpoints and report environment readiness.

Model resolution order for ``"auto"``:

* ball:   models/ball.pt, then the best measured project checkpoint
          (courtvision_auto_candidate_v1finetune, see
          full_video_analyzer/audit_work/COURTVISION_AUTOMATED_FIX_REPORT.md),
          then V1, then V2. If none exist the COCO "sports ball" class of the
          person model is used with orange/shape verification
          (the detection_partB.py approach).
* hoop:   models/hoop.pt, then full_video_analyzer/runs/detect/train-2 (the
          three-class backboard/ball/hoop model used by hoop_detection.py).
* person: models/yolo11n.pt, ./yolo11n.pt, else Ultralytics auto-download.
"""

from __future__ import annotations

import importlib
import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FVA = PROJECT_ROOT / "full_video_analyzer"

BALL_CANDIDATES = [
    ("models/ball.pt", "user-provided ball model"),
    ("full_video_analyzer/runs/detect/ball_training/courtvision_auto_candidate_v1finetune/weights/best.pt",
     "CourtVision AUTO ball candidate (best measured: mAP50 0.29-0.43 on small broadcast test sets)"),
    ("full_video_analyzer/runs/detect/ball_training/courtvision_combined_v1/runs/detect/courtvision_broadcast_v1/weights/best.pt",
     "CourtVision ball V1"),
    ("full_video_analyzer/runs/detect/ball_training/courtvision_combined_v2/runs/detect/courtvision_broadcast_v2_finetune/weights/best.pt",
     "CourtVision ball V2 (known oversized-box issue)"),
]
HOOP_CANDIDATES = [
    ("models/hoop.pt", "user-provided hoop model"),
    ("full_video_analyzer/runs/detect/train-2/weights/best.pt", "CourtVision 3-class backboard/ball/hoop model"),
]
PERSON_CANDIDATES = [
    ("models/yolo11n.pt", "COCO YOLO11n"),
    ("yolo11n.pt", "COCO YOLO11n"),
]
DEFAULT_PERSON_MODEL = "yolo11n.pt"


@dataclass
class ResolvedModel:
    role: str
    path: str | None
    description: str
    exists: bool


def models_dir() -> Path:
    return Path(os.environ.get("COURTVISION_MODELS_DIR", PROJECT_ROOT / "models"))


def _search(candidates: list[tuple[str, str]]) -> tuple[str, str] | None:
    for rel, desc in candidates:
        p = Path(rel)
        if not p.is_absolute():
            if rel.startswith("models/"):
                p = models_dir() / rel.split("/", 1)[1]
            else:
                p = PROJECT_ROOT / rel
        if p.exists():
            return str(p), desc
    return None


def resolve_model(role: str, spec: str) -> ResolvedModel:
    """Resolve a model spec ("auto", "none", a path or an Ultralytics name)."""
    spec = (spec or "auto").strip()
    if spec.lower() == "none":
        return ResolvedModel(role, None, "disabled", False)
    if spec.lower() != "auto":
        p = Path(spec)
        if p.exists():
            return ResolvedModel(role, str(p), f"configured: {p.name}", True)
        # Ultralytics asset names (e.g. "yolo11s.pt") download on first use.
        if p.suffix == ".pt" and len(p.parts) == 1:
            target = models_dir() / p.name
            return ResolvedModel(role, str(target), f"Ultralytics asset {p.name} (auto-download)", target.exists())
        return ResolvedModel(role, str(p), f"configured path not found: {p}", False)
    table = {"ball": BALL_CANDIDATES, "hoop": HOOP_CANDIDATES, "person": PERSON_CANDIDATES}[role]
    found = _search(table)
    if found:
        return ResolvedModel(role, found[0], found[1], True)
    if role == "person":
        target = models_dir() / DEFAULT_PERSON_MODEL
        return ResolvedModel(role, str(target), "COCO YOLO11n (auto-download on first use)", False)
    if role == "ball":
        return ResolvedModel(role, None, "no custom ball model found; COCO 'sports ball' class + verification", False)
    return ResolvedModel(role, None, "no hoop model found", False)


def doctor_report(cfg=None) -> list[tuple[str, str, str]]:
    """Return (item, status, detail) rows describing readiness."""
    rows: list[tuple[str, str, str]] = []
    for mod, why in [
        ("cv2", "video I/O"), ("numpy", "core"), ("pandas", "tables"), ("scipy", "assignment/stats"),
        ("matplotlib", "charts"), ("ultralytics", "YOLO detection"), ("torch", "YOLO runtime"),
        ("imageio_ffmpeg", "H.264 video output (optional)"),
    ]:
        try:
            m = importlib.import_module(mod)
            rows.append((mod, "ok", f"{getattr(m, '__version__', '')} - {why}"))
        except Exception as exc:  # pragma: no cover - environment dependent
            level = "optional" if mod == "imageio_ffmpeg" else "MISSING"
            rows.append((mod, level, f"{why}: {exc.__class__.__name__}"))
    try:
        import torch

        dev = "cuda" if torch.cuda.is_available() else ("mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "cpu")
        rows.append(("compute device", "ok", dev))
    except Exception:
        pass
    specs = {"ball": "auto", "hoop": "auto", "person": "auto"}
    if cfg is not None:
        specs = {"ball": cfg.models.ball, "hoop": cfg.models.hoop, "person": cfg.models.person}
    for role, spec in specs.items():
        r = resolve_model(role, spec)
        status = "ok" if r.exists else ("fallback" if role in ("ball", "person") else "MISSING")
        if role == "person" and not r.exists:
            status = "download"
        rows.append((f"{role} model", status, f"{r.description}" + (f" [{r.path}]" if r.path else "")))
    return rows
