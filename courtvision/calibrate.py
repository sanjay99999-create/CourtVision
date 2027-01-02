"""Court calibration: map image pixels of one frame to court metres.

Interactive: ``courtvision calibrate game.mp4 --frame 1200 --out calib.json``
opens the frame; for each suggested landmark click its position (right-click
or 's' to skip, 'q' to finish). Non-interactive: pass ``--points pts.json``
with ``[{"landmark": "R_lane_ft_near", "image": [x, y]}, ...]``.

With camera registration enabled (default) one calibrated frame covers every
frame of the same camera, because frames are registered to a common reference.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from courtvision.analysis.court import court_polylines, fit_homography, get_standard, parse_calibration_points
from courtvision.geometry import apply_homography
from courtvision.video import read_frame

SUGGESTED = [
    "R_baseline_near_corner", "R_lane_baseline_near", "R_lane_baseline_far", "R_lane_ft_near", "R_lane_ft_far",
    "R_three_baseline_near", "R_three_baseline_far", "R_three_top", "R_baseline_far_corner",
    "halfcourt_near", "halfcourt_far", "center",
    "L_baseline_near_corner", "L_lane_baseline_near", "L_lane_baseline_far", "L_lane_ft_near", "L_lane_ft_far",
    "L_three_baseline_near", "L_three_baseline_far", "L_three_top", "L_baseline_far_corner",
]


def draw_court_overlay(img: np.ndarray, H_court_to_img: np.ndarray, std, color=(0, 255, 255)) -> np.ndarray:
    out = img.copy()
    for line in court_polylines(std):
        dense = []
        for a, b in zip(line[:-1], line[1:]):
            for t in np.linspace(0, 1, 6, endpoint=False):
                dense.append(a + (b - a) * t)
        dense.append(line[-1])
        uv = apply_homography(H_court_to_img, np.array(dense))
        ok = np.all(np.isfinite(uv), axis=1) & (np.abs(uv) < 1e5).all(axis=1)
        if ok.sum() >= 2:
            cv2.polylines(out, [np.round(uv[ok]).astype(np.int32)], False, color, 2, cv2.LINE_AA)
    return out


def _save(out: str, std_name: str, frame: int, points: list[dict]) -> dict:
    path = Path(out)
    data = {"standard": std_name, "views": []}
    if path.exists():
        data = json.loads(path.read_text())
        data.setdefault("views", [])
    data["views"] = [v for v in data["views"] if int(v["frame"]) != frame] + [{"frame": frame, "points": points}]
    path.write_text(json.dumps(data, indent=2))
    return data


def calibrate_from_points(video: str, frame: int, points: str, out: str, standard: str, preview: str | None) -> int:
    std = get_standard(standard)
    src = Path(points)
    pts = json.loads(src.read_text()) if src.exists() else json.loads(points)
    entry = {"frame": frame, "points": pts}
    court, image = parse_calibration_points(entry, std)
    H, rms = fit_homography(court, image)
    _save(out, standard, frame, pts)
    print(f"Calibration saved to {out}: {len(pts)} points, reprojection RMS {rms:.2f} px")
    if rms > 8:
        print("  warning: large reprojection error - check landmark names and click positions")
    if preview:
        img = read_frame(video, frame)
        if img is None:
            print(f"  warning: could not read frame {frame} for preview")
        else:
            vis = draw_court_overlay(img, H, std)
            for (u, v) in image:
                cv2.circle(vis, (int(u), int(v)), 5, (0, 0, 255), -1)
            cv2.imwrite(preview, vis)
            print(f"  preview: {preview}")
    return 0


def calibrate_interactive(video: str, frame: int, out: str, standard: str) -> int:
    std = get_standard(standard)
    img = read_frame(video, frame)
    if img is None:
        print(f"error: cannot read frame {frame} of {video}")
        return 2
    clicks: list[dict] = []
    state = {"pt": None, "skip": False}

    def on_mouse(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN:
            state["pt"] = (x, y)
        elif event == cv2.EVENT_RBUTTONDOWN:
            state["skip"] = True

    win = "CourtVision calibration"
    try:
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(win, on_mouse)
    except cv2.error:
        print("error: no display available. Use --points with a JSON list of landmark/image pairs.")
        return 2
    print("Click each landmark (right-click or 's' = not visible, 'q' = finish). Landmarks use court halves:"
          " L = left basket, R = right basket as seen on the court diagram.")
    for name in SUGGESTED:
        state.update(pt=None, skip=False)
        while state["pt"] is None and not state["skip"]:
            vis = img.copy()
            for c in clicks:
                cv2.circle(vis, tuple(map(int, c["image"])), 5, (0, 0, 255), -1)
                cv2.putText(vis, c["landmark"], (int(c["image"][0]) + 6, int(c["image"][1]) - 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)
            cv2.putText(vis, f"Click: {name}   (right-click/s = skip, q = finish)", (12, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            cv2.imshow(win, vis)
            key = cv2.waitKey(30) & 0xFF
            if key == ord("s"):
                state["skip"] = True
            if key == ord("q"):
                break
        if state["pt"] is not None:
            clicks.append({"landmark": name, "image": [float(state["pt"][0]), float(state["pt"][1])]})
            print(f"  {name}: {state['pt']}")
        if (cv2.waitKey(1) & 0xFF) == ord("q"):
            break
    cv2.destroyWindow(win)
    if len(clicks) < 4:
        print("error: at least 4 landmarks are needed")
        return 2
    court, image = parse_calibration_points({"points": clicks}, std)
    H, rms = fit_homography(court, image)
    _save(out, standard, frame, clicks)
    print(f"Calibration saved to {out} ({len(clicks)} points, RMS {rms:.2f} px)")
    preview = str(Path(out).with_suffix(".png"))
    cv2.imwrite(preview, draw_court_overlay(img, H, std))
    print(f"Preview: {preview}")
    return 0
