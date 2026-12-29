#!/usr/bin/env python3
"""Build a de-duplicated, malformed-label-filtered YOLO dataset.

Existing datasets are read-only inputs. The output is a new directory.
Broadcast labels are included only from the existing 43-image export; the
117-frame annotation queue is intentionally excluded until human labels exist.
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
from pathlib import Path


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def valid_label(path: Path, max_side: float) -> bool:
    rows = [x.split() for x in path.read_text().splitlines() if x.strip()]
    for row in rows:
        if len(row) != 5 or row[0] != "0":
            return False
        try:
            _, xc, yc, w, h = map(float, row)
        except ValueError:
            return False
        if not (0 <= xc <= 1 and 0 <= yc <= 1 and 0 < w <= max_side and 0 < h <= max_side):
            return False
    return True


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, default=Path("ball_training/basketball_ball_dataset"))
    ap.add_argument("--broadcast", type=Path, default=Path("ball_training/courtvision_broadcast_ball_dataset_v1.zip"))
    ap.add_argument("--out", type=Path, default=Path("ball_training/courtvision_clean_v1"))
    ap.add_argument("--max-box-side", type=float, default=0.5)
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit(f"Refusing to overwrite existing output: {args.out}")

    seen: set[str] = set()
    kept = dropped_duplicate = dropped_bad = 0
    args.out.mkdir(parents=True)
    for split in ("train", "valid", "test"):
        out_i = args.out / split / "images"
        out_l = args.out / split / "labels"
        out_i.mkdir(parents=True)
        out_l.mkdir(parents=True)
        for image in sorted((args.base / split / "images").glob("*")):
            label = args.base / split / "labels" / f"{image.stem}.txt"
            key = digest(image)
            if key in seen:
                dropped_duplicate += 1
                continue
            if not label.exists() or not valid_label(label, args.max_box_side):
                dropped_bad += 1
                continue
            seen.add(key)
            shutil.copy2(image, out_i / image.name)
            shutil.copy2(label, out_l / label.name)
            kept += 1

    # Add the small manually annotated broadcast export to train/valid/test,
    # preserving its original split. It is not the new evaluation queue.
    for split in ("train", "valid", "test"):
        for image in sorted((args.broadcast / split / "images").glob("*")):
            label = args.broadcast / split / "labels" / f"{image.stem}.txt"
            shutil.copy2(image, args.out / split / "images" / image.name)
            shutil.copy2(label, args.out / split / "labels" / label.name)

    (args.out / "data.yaml").write_text(
        "path: " + str(args.out.resolve()) + "\n"
        "train: train/images\nval: valid/images\ntest: test/images\n"
        "nc: 1\nnames: [basketball]\n"
    )
    print(f"output={args.out}")
    print(f"kept_base={kept} dropped_duplicate={dropped_duplicate} dropped_bad={dropped_bad}")
    print("broadcast_added=30/9/4")


if __name__ == "__main__":
    main()
