import cv2
import numpy as np

from courtvision.analysis.camera import CameraRegistrar, estimate_overlay_mask, link_references, link_samples
from courtvision.analysis.scenes import SceneCutDetector, assign_scenes
from courtvision.config import CameraConfig, SceneConfig
from courtvision.detection.motion import motion_candidates
from courtvision.detection.store import H_COLUMNS, frame_homographies
from courtvision.geometry import apply_homography

import pandas as pd


def textured_world(seed=0, size=(900, 2600), cell=12, blur=3):
    rng = np.random.default_rng(seed)
    img = cv2.resize(rng.integers(0, 255, (size[0] // cell, size[1] // cell, 3)).astype(np.uint8), (size[1], size[0]),
                     interpolation=cv2.INTER_NEAREST)
    return cv2.GaussianBlur(img, (blur, blur), 0)


def test_registration_tracks_a_pan_with_drift_control():
    world = textured_world()
    reg = CameraRegistrar(CameraConfig(proc_width=480), 640, 360)
    errors = []
    for f in range(80):
        x0 = 20 * f                           # camera pans 20 px / frame over a static scene
        frame = world[200:560, x0:x0 + 640].copy()
        res = reg.process(f, frame, [], scene_cut=False)
        assert res.ok
        est = apply_homography(res.H, [[100.0, 100.0]])[0]
        errors.append(abs(est[0] - (100.0 + x0)) + abs(est[1] - 100.0))
    assert max(errors) < 3.0
    assert reg.n_refs == 1


def test_registration_relocalises_after_a_cut_back_to_known_view():
    world = textured_world(1)
    other = textured_world(2)
    reg = CameraRegistrar(CameraConfig(proc_width=480), 640, 360)
    for f in range(10):
        assert reg.process(f, world[100:460, 10 * f:10 * f + 640], [], False).ok
    cut = reg.process(10, other[100:460, 0:640], [], True)
    assert cut.ref_id == 1                    # unknown view -> new reference
    back = reg.process(11, world[100:460, 50:690], [], True)
    assert back.ok and back.ref_id == 0 and back.source == "reloc"
    est = apply_homography(back.H, [[0.0, 0.0]])[0]
    assert abs(est[0] - 50.0) < 3 and abs(est[1]) < 3


def test_overlay_mask_finds_static_graphics():
    world = textured_world(3)
    frames = []
    for k in range(12):
        f = world[100:460, 37 * k:37 * k + 640].copy()   # shift not a multiple of the texture cell
        cv2.rectangle(f, (20, 300), (220, 350), (200, 120, 40), -1)
        cv2.putText(f, "HOME 12 AWAY 9", (28, 333), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        frames.append(f)
    mask = estimate_overlay_mask(frames, 640)
    assert mask is not None
    assert (mask[318:338, 30:200] == 0).mean() > 0.7      # the overlay text (where features would be) is masked
    assert (mask[0:200, :] == 255).mean() > 0.95           # the moving scene is kept


def test_scene_cuts_ignore_pans_but_catch_cuts():
    world = textured_world(4, cell=60, blur=41)   # broadcast-like smooth content
    det = SceneCutDetector(SceneConfig())
    flags = []
    for f in range(20):
        frame = world[100:460, 15 * f:15 * f + 640] if f < 10 else np.full((360, 640, 3), (30, 160, 40), np.uint8)
        flags.append(det.update(frame)[2])
    assert flags[10] and not any(flags[:10]) and not any(flags[11:])
    scenes = assign_scenes(pd.DataFrame({"is_cut": flags}), 8)
    assert list(scenes[:10]) == [0] * 10 and list(scenes[10:]) == [1] * 10


def _registered(frames_refs_offsets):
    rows = []
    for f, ref, dx in frames_refs_offsets:
        H = np.array([[1.0, 0, dx], [0, 1.0, 0], [0, 0, 1.0]])
        rows.append({"frame": f, "reg_ok": True, "ref_id": ref, "inliers": 200, **dict(zip(H_COLUMNS, H.reshape(-1)))})
    return pd.DataFrame(rows)


def test_reference_started_after_a_loss_is_linked_back():
    # Reference 0 pans over the world from x=0; after a registration loss, reference 1
    # restarts (identity) at world x=300. Linking must recover ref1 -> ref0 = +300 px.
    world = textured_world(5)
    spec = [(f, 0, 10 * f) for f in range(10)] + [(f, 1, 10 * (f - 10)) for f in range(10, 20)]
    images = {f: world[100:460, (dx if ref == 0 else 300 + dx):][:, :640].copy() for f, ref, dx in spec}
    frames = _registered(spec)
    samples = link_samples(frames, per_ref=5, min_frames=5)
    out, report = link_references(frames, samples, images, {}, CameraConfig(proc_width=480), 640, 360)
    assert report["root"] in (0, 1) and len(report["links"]) == 1 and not report["unlinked"]
    Hs = frame_homographies(out)
    p0 = apply_homography(Hs[3], [[100.0, 100.0]])[0]       # world x = 130
    p1 = apply_homography(Hs[15], [[100.0, 100.0]])[0]      # world x = 450
    assert set(out["ref_id"]) == {report["root"]}
    assert abs((p1[0] - p0[0]) - 320.0) < 3 and abs(p1[1] - p0[1]) < 3


def test_unrelated_reference_is_not_linked():
    world, other = textured_world(6), textured_world(7)
    spec = [(f, 0, 10 * f) for f in range(8)] + [(f, 1, 10 * (f - 8)) for f in range(8, 16)]
    images = {f: (world if ref == 0 else other)[100:460, dx:dx + 640].copy() for f, ref, dx in spec}
    frames = _registered(spec)
    out, report = link_references(frames, link_samples(frames, 4, 4), images, {}, CameraConfig(proc_width=480), 640, 360)
    assert report["links"] == [] and len(report["unlinked"]) == 1
    assert set(out["ref_id"]) == {0, 1}


def test_motion_candidates_find_a_flying_ball_but_not_the_panning_scene():
    world = textured_world(8, cell=40, blur=9)
    shots = {}
    for k, (pan, bx) in enumerate(((0, 200), (12, 230), (24, 260))):      # camera pans 12 px, ball flies 30 px
        img = world[100:460, pan:pan + 640].copy()
        cv2.circle(img, (bx - pan, 120), 6, (40, 110, 230), -1)          # ball position in this frame's pixels
        shots[k] = img
    to_cur = lambda dx: np.array([[1.0, 0, dx], [0, 1.0, 0], [0, 0, 1.0]])
    player = np.array([[400.0, 150.0, 440.0, 300.0]])
    cands = motion_candidates(shots[1], shots[0], shots[2], to_cur(-12), to_cur(12), player, None)
    assert len(cands) >= 1
    x1, y1, x2, y2, conf = cands[0]
    assert abs((x1 + x2) / 2 - (230 - 12)) < 3 and abs((y1 + y2) / 2 - 120) < 3
    assert all(abs((c[0] + c[2]) / 2 - 218) < 10 for c in cands)          # nothing from the static texture
