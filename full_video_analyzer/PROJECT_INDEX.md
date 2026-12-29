# CourtVision project index

This folder contains the current runnable project assets. Historical previews,
frame dumps, superseded shot-result versions, and the unused one-class hoop
branch were moved to:

`/Users/sanjaypabbisetty/Desktop/Self_projects/Courtvision_spamm/from_full_video_analyzer/`

Nothing was deleted. The archive has `MOVE_MANIFEST.tsv` with the original and
new path for every moved item.

## Current components

- Ball data, checkpoints, clean data, pseudo-label workflow, and evaluation:
  `ball_training/`, `runs/detect/ball_training/`, and `audit_work/`
- Current ball candidate checkpoint:
  `runs/detect/ball_training/courtvision_auto_candidate_v1finetune/weights/best.pt`
- Original V1 and V2 checkpoints are preserved beside it under
  `runs/detect/ball_training/`.
- Hoop detection uses the three-class model at
  `runs/detect/train-2/weights/best.pt`, the dataset at
  `basketball_hoop_dataset/`, and `hoop_detection.py`.
- Player detection/tracking uses `full_players.py`, `full_player_tracking.py`,
  and their current CSV/report outputs.
- Shot analysis uses `shot_candidate_engine_v1.py` (the V4 logic despite the
  old filename), `validate_shot_canditates_v1.py`, and
  `shot_release_engine_v1.py`.

## Check the ball detector

Run this from this folder. It evaluates the preserved V1, V2, and automated
candidate on the same labeled broadcast test frames and writes a fresh CSV:

```bash
python audit_work/evaluate_models.py \
  --images ball_training/courtvision_broadcast_ball_dataset_v1.zip/test/images \
  --labels ball_training/courtvision_broadcast_ball_dataset_v1.zip/test/labels \
  --device cpu --imgsz 960 \
  --out audit_work/metrics_latest.csv \
  V1=runs/detect/ball_training/courtvision_combined_v1/runs/detect/courtvision_broadcast_v1/weights/best.pt \
  V2=runs/detect/ball_training/courtvision_combined_v2/runs/detect/courtvision_broadcast_v2_finetune/weights/best.pt \
  AUTO=runs/detect/ball_training/courtvision_auto_candidate_v1finetune/weights/best.pt
```

The measured comparison already completed is summarized in
`audit_work/COURTVISION_AUTOMATED_FIX_REPORT.md`. The automated candidate is
the current best measured option, but the report records the remaining
limitation: the broadcast labels are not a brand-new hand-audited set.

## Run the current full-video stages

The input video is one level above this folder. Existing full-video results
are retained so they do not need to be regenerated just to inspect them:

```bash
python full_players.py
python full_player_tracking.py
python full_tracking.py
python hoop_detection.py
```

The ball-specific audit/evaluation is the authoritative path for comparing the
trained ball checkpoints; `full_detection.py` is the older COCO baseline
stage and is kept for provenance.
