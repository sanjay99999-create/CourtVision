# CourtVision ball-detection audit (2026-11-13)

No existing checkpoint or original dataset was overwritten.

## Root causes found

- The 3,269-image base dataset has 626 cross-split duplicate-image groups by SHA-256: 416 train/test, 164 train/valid, 46 valid/test. The high V1/V2 internal scores are therefore contaminated.
- Both combined datasets contain 54 train, 3 valid, and 16 test labels with normalized width or height >= 0.8; several are exact full-frame boxes (`w=1,h=1`). These labels are incompatible with basketball localization and can produce oversized predictions.
- The same broadcast video appears in train/valid/test. This violates video-level separation.
- The existing 117-frame broadcast annotation queue has no labels. It remains untouched; predictions were not converted to ground truth.

## Existing run metrics (not trustworthy as independent metrics)

V1 logged best internal metrics: precision 0.96633, recall 0.91718, mAP50 0.94536, mAP50-95 0.60777.

V2 logged best internal metrics: precision 0.95268, recall 0.89362, mAP50 0.93630, mAP50-95 0.59999.

On the six existing broadcast-labeled test frames (these frames are already present in the training datasets, so this is only a diagnostic):

| model | mAP50 | mAP50-95 | median best IoU | oversized prediction rate |
|---|---:|---:|---:|---:|
| V1 | 0.3117 | 0.1645 | 0.6802 | 0.0% |
| V2 | 0.2887 | 0.0891 | 0.6820 | 0.0% |
| clean candidate, epoch 1 | 0.0000 | 0.0000 | 0.0618 | 72.1% |

The epoch-1 candidate was not promoted. Its checkpoint is retained only as an experiment:

`runs/detect/ball_training/courtvision_clean_v1/candidate_clean_960/weights/best.pt`

## New isolated artifacts

- Clean dataset: `ball_training/courtvision_clean_v1/`
  - 1,579 train images, 145 valid images, 733 test images after global image de-duplication and malformed-label filtering, plus the existing 30/9/4 broadcast labels.
  - Original V1/V2 datasets remain unchanged.
- Dataset builder: `audit_work/build_clean_dataset.py`
- Evaluator: `audit_work/evaluate_models.py`
- Candidate training entrypoint: `audit_work/train_clean_candidate.py`
- Diagnostic metrics: `audit_work/contaminated_broadcast_metrics.csv`

## Reproducible commands

```bash
/Users/sanjaypabbisetty/Documents/New\ project/.courtvision-py312/bin/python audit_work/build_clean_dataset.py
/Users/sanjaypabbisetty/Documents/New\ project/.courtvision-py312/bin/python audit_work/train_clean_candidate.py
/Users/sanjaypabbisetty/Documents/New\ project/.courtvision-py312/bin/python audit_work/evaluate_models.py \
  --images ball_training/courtvision_combined_v2/test/images \
  --labels ball_training/courtvision_combined_v2/test/labels \
  --pattern 'frame_*.jpg' \
  --out audit_work/contaminated_broadcast_metrics.csv \
  V1=runs/detect/ball_training/courtvision_combined_v1/runs/detect/courtvision_broadcast_v1/weights/best.pt \
  V2=runs/detect/ball_training/courtvision_combined_v2/runs/detect/courtvision_broadcast_v2_finetune/weights/best.pt \
  CLEAN_E1=runs/detect/ball_training/courtvision_clean_v1/candidate_clean_960/weights/best.pt
```

## Next required action

Human-label the 117 queued broadcast frames, preferably all of them, with one tight basketball box or an explicit empty label. Then create a video-separated train/validation/test split, retrain with a schedule long enough to converge, and rerun the same evaluator on that untouched ground truth. Until that is done, selecting V1, V2, or the epoch-1 candidate would be speculation.
