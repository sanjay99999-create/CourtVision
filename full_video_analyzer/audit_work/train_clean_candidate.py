from pathlib import Path
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "ball_training/courtvision_clean_v1/data.yaml"
BASE = ROOT / "yolo11n.pt"
RUNS = ROOT / "runs/detect/ball_training/courtvision_clean_v1"

model = YOLO(str(BASE))
model.train(
    data=str(DATA),
    epochs=30,
    patience=8,
    batch=8,
    imgsz=960,
    device="mps",
    workers=4,
    project=str(RUNS),
    name="candidate_clean_960",
    exist_ok=False,
    seed=0,
    deterministic=True,
    pretrained=True,
    close_mosaic=8,
    cache=False,
    plots=True,
)
