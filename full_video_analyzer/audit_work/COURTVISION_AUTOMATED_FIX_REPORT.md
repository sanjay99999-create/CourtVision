# CourtVision automated ball-detector fix

## Result

An automated candidate was trained from V1 using the cleaned dataset plus 116 queued broadcast frames labeled by model agreement, orange-color evidence, compactness, and conservative size filtering.

Checkpoint:

`runs/detect/ball_training/courtvision_auto_candidate_v1finetune/weights/best.pt`

Automated labels and manifest:

`ball_training/auto_broadcast_pseudo_v1/`

## Diagnostic comparison

These six broadcast-labeled frames already exist in the training datasets, so this is not a fully independent ground-truth evaluation. It is a fast diagnostic comparison only.

| Model | mAP50 | mAP50-95 | Median best IoU | Oversized prediction rate |
|---|---:|---:|---:|---:|
| V1 | 0.3117 | 0.1645 | 0.6802 | 0.0% |
| V2 | 0.2887 | 0.0891 | 0.6820 | 0.0% |
| Automated candidate | **0.4262** | **0.1726** | **0.7458** | **0.0%** |

The candidate is the best measured option currently available, but it must not be described as finally validated until a genuinely untouched ground-truth set exists.

## Automated-label summary

- 116 queued frames processed.
- 115 received pseudo-boxes.
- 1 was kept as an empty frame.
- No existing V1/V2 checkpoint or original dataset was modified.
- Installed repository-local candidate run: `runs/detect/ball_training/courtvision_auto_candidate_v1finetune/`

## Reproduction

```bash
python audit_work/auto_label_broadcast.py
python audit_work/train_auto_candidate.py
```

Run those commands from the `full_video_analyzer` directory. They refuse to
overwrite the existing automated-label directory and write a new reproducible
candidate run name, so the installed checkpoint remains preserved.

The candidate was fine-tuned from:

`/Users/sanjaypabbisetty/Desktop/Self_projects/CourtVision/full_video_analyzer/runs/detect/ball_training/courtvision_combined_v1/runs/detect/courtvision_broadcast_v1/weights/best.pt`

The previous clean epoch-1-from-scratch candidate was not promoted because it scored mAP50=0.0000 on the same diagnostic frames.

## Independent recheck completed 2026-11-13

The installed project environment was used to rerun the evaluator on the
preserved broadcast test export. It contains 4 labeled images. The fresh
comparison is saved at `audit_work/metrics_doublecheck.csv`:

| Model | mAP50 | mAP50-95 | Median best IoU | Oversized prediction rate |
|---|---:|---:|---:|---:|
| V1 | 0.1745 | 0.0553 | 0.7460 | 0.42% |
| V2 | 0.1389 | 0.0688 | 0.6711 | 4.03% |
| Automated candidate | **0.2917** | **0.0908** | 0.7146 | 0.12% |

This confirms that the automated candidate is currently the best measured
checkpoint and that V2 has the larger-box problem on this subset. It does not
prove production-level accuracy because four labeled images are too small a
test set. The ball work is therefore in a reproducible, best-current state,
not a fully validated final state.
