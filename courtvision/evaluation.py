"""Detector checkpoint comparison on YOLO-labelled images.

Port of full_video_analyzer/audit_work/evaluate_models.py (the evaluator
behind COURTVISION_AUTOMATED_FIX_REPORT.md), generalised to any image size
(the original normalised boxes by a fixed 1280x720).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


def _iou(a, b) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    inter = max(0, min(ax + aw / 2, bx + bw / 2) - max(ax - aw / 2, bx - bw / 2)) * \
        max(0, min(ay + ah / 2, by + bh / 2) - max(ay - ah / 2, by - bh / 2))
    return inter / (aw * ah + bw * bh - inter + 1e-12)


def _labels(path: Path) -> list[tuple]:
    if not path.exists():
        return []
    return [tuple(map(float, row.split()[1:5])) for row in path.read_text().splitlines() if row.strip()]


def average_precision(preds, gts, threshold: float) -> float:
    total = sum(len(x) for x in gts)
    used = [set() for _ in gts]
    tp, fp = [], []
    for image_idx, _score, box in sorted(preds, key=lambda x: -x[1]):
        best = (0.0, -1)
        for j, target in enumerate(gts[image_idx]):
            if j not in used[image_idx]:
                v = _iou(box, target)
                if v > best[0]:
                    best = (v, j)
        if best[0] >= threshold:
            used[image_idx].add(best[1])
            tp.append(1)
            fp.append(0)
        else:
            tp.append(0)
            fp.append(1)
    if not tp:
        return 0.0
    tp, fp = np.cumsum(tp), np.cumsum(fp)
    recall = tp / max(total, 1)
    precision = tp / np.maximum(tp + fp, 1)
    mr = np.r_[0, recall, 1]
    mp = np.r_[0, precision, 0]
    for j in range(len(mp) - 1, 0, -1):
        mp[j - 1] = max(mp[j - 1], mp[j])
    ix = np.where(mr[1:] != mr[:-1])[0]
    return float(np.sum((mr[ix + 1] - mr[ix]) * mp[ix + 1]))


def evaluate_detectors(images: Path, labels: Path, specs: list[str], imgsz: int = 960, device: str = "cpu",
                       pattern: str = "*.jpg") -> list[dict]:
    from ultralytics import YOLO

    files = sorted(Path(images).glob(pattern))
    if not files:
        raise FileNotFoundError(f"No images matching {pattern} in {images}")
    gts = [_labels(Path(labels) / f"{p.stem}.txt") for p in files]
    rows = []
    for spec in specs:
        name, ckpt = spec.split("=", 1)
        model = YOLO(ckpt)
        preds, best_ious, widths, heights = [], [], [], []
        results = model.predict([str(x) for x in files], imgsz=imgsz, conf=0.001, iou=0.7, device=device, verbose=False)
        for idx, res in enumerate(results):
            h, w = res.orig_shape
            local = []
            for (x1, y1, x2, y2), score in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy()):
                box = ((x1 + x2) / 2 / w, (y1 + y2) / 2 / h, (x2 - x1) / w, (y2 - y1) / h)
                local.append(box)
                preds.append((idx, float(score), box))
                widths.append(box[2])
                heights.append(box[3])
            best_ious.append(max((_iou(b, gts[idx][0]) for b in local), default=0.0) if gts[idx] else 0.0)
        aps = [average_precision(preds, gts, t / 100) for t in range(50, 100, 5)]
        rows.append({
            "model": name, "frames": len(files), "ground_truth": sum(map(len, gts)),
            "predictions_at_conf_0.001": len(preds), "mAP50": aps[0], "mAP50-95": sum(aps) / len(aps),
            "median_best_iou": float(np.median(best_ious)) if best_ious else 0.0,
            "median_pred_width": float(np.median(widths)) if widths else 0.0,
            "median_pred_height": float(np.median(heights)) if heights else 0.0,
            "oversized_pred_rate": float(np.mean([(a > 0.2 or b > 0.2) for a, b in zip(widths, heights)])) if widths else 0.0,
        })
    return rows
