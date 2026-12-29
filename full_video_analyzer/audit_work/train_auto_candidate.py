from pathlib import Path
from ultralytics import YOLO

ROOT=Path(__file__).resolve().parents[1]
model=YOLO(str(ROOT/'runs/detect/ball_training/courtvision_combined_v1/runs/detect/courtvision_broadcast_v1/weights/best.pt'))
model.train(data=str(ROOT/'ball_training/courtvision_auto_clean_v2/data.yaml'),epochs=3,patience=3,batch=8,imgsz=640,device='mps',workers=2,project=str(ROOT/'runs/detect/ball_training'),name='courtvision_auto_candidate_v1finetune_repro',exist_ok=False,seed=0,deterministic=True,close_mosaic=1,cache=False,plots=True)
