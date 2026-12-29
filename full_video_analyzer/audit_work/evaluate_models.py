#!/usr/bin/env python3
"""Evaluate checkpoints on a fixed YOLO-labelled image set with AP diagnostics."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import numpy as np
from ultralytics import YOLO


def iou(a, b):
    ax, ay, aw, ah = a; bx, by, bw, bh = b
    al, ar = ax-aw/2, ax+aw/2; at, ab = ay-ah/2, ay+ah/2
    bl, br = bx-bw/2, bx+bw/2; bt, bb = by-bh/2, by+bh/2
    inter = max(0, min(ar, br)-max(al, bl))*max(0, min(ab, bb)-max(at, bt))
    return inter/(aw*ah+bw*bh-inter+1e-12)


def gt(label):
    return [tuple(map(float, row.split()[1:])) for row in label.read_text().splitlines() if row.strip()]


def average_precision(preds, gts, threshold):
    total = sum(len(x) for x in gts)
    used = [set() for _ in gts]
    tp, fp = [], []
    for image_idx, score, box in sorted(preds, key=lambda x: -x[1]):
        best = (0.0, -1)
        for j, target in enumerate(gts[image_idx]):
            if j not in used[image_idx]:
                value = iou(box, target)
                if value > best[0]: best = (value, j)
        if best[0] >= threshold:
            used[image_idx].add(best[1]); tp.append(1); fp.append(0)
        else:
            tp.append(0); fp.append(1)
    if not tp: return 0.0
    tp = np.cumsum(tp); fp = np.cumsum(fp)
    recall = tp / max(total, 1); precision = tp / np.maximum(tp + fp, 1)
    mr = np.r_[0, recall, 1]; mp = np.r_[0, precision, 0]
    for j in range(len(mp)-1, 0, -1): mp[j-1] = max(mp[j-1], mp[j])
    ix = np.where(mr[1:] != mr[:-1])[0]
    return float(np.sum((mr[ix+1]-mr[ix])*mp[ix+1]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pattern", default="*.jpg")
    ap.add_argument("models", nargs="+", help="NAME=CHECKPOINT")
    args = ap.parse_args()
    images = sorted(args.images.glob(args.pattern))
    gts = [gt(args.labels / f"{p.stem}.txt") for p in images]
    rows = []
    for spec in args.models:
        name, checkpoint = spec.split("=", 1)
        model = YOLO(checkpoint)
        preds, best_ious, widths, heights = [], [], [], []
        results = model.predict([str(x) for x in images], imgsz=args.imgsz, conf=0.001, iou=0.7, device=args.device, verbose=False)
        for idx, result in enumerate(results):
            local = []
            for box, score in zip(result.boxes.xyxy.cpu().numpy(), result.boxes.conf.cpu().numpy()):
                x1,y1,x2,y2 = box
                item = (((x1+x2)/2/1280, (y1+y2)/2/720, (x2-x1)/1280, (y2-y1)/720), float(score))
                local.append(item); preds.append((idx, item[1], item[0])); widths.append(item[0][2]); heights.append(item[0][3])
            best_ious.append(max((iou(x[0], gts[idx][0]) for x in local), default=0.0))
        aps = [average_precision(preds, gts, t/100) for t in range(50, 100, 5)]
        rows.append({"model":name,"frames":len(images),"ground_truth":sum(map(len,gts),),"predictions_at_conf_0.001":len(preds),"mAP50":aps[0],"mAP50-95":sum(aps)/len(aps),"median_best_iou":float(np.median(best_ious)),"median_pred_width":float(np.median(widths)) if widths else 0,"median_pred_height":float(np.median(heights)) if heights else 0,"oversized_pred_rate":float(np.mean([(w>.2 or h>.2) for w,h in zip(widths,heights)])) if widths else 0})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as f: csv.DictWriter(f, fieldnames=rows[0].keys()).writeheader(); csv.DictWriter(f, fieldnames=rows[0].keys()).writerows(rows)
    for row in rows: print(row)


if __name__ == "__main__": main()
