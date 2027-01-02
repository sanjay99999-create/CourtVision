"""Camera registration: map every frame into a stable per-camera reference.

For a camera that pans/tilts/zooms about a fixed position (typical gym and
broadcast cameras) frames are related by homographies. Each frame is matched
directly against the camera's *active keyframe* (whose homography to the
reference is known), so registration error accumulates only once per
keyframe hop, not once per frame. A new keyframe is created when the view
moves away from the active one; known keyframes are re-used when the camera
returns (loop closure). This yields ``H_t`` mapping frame ``t`` pixels into
the reference image of its camera, so static things (hoops, court lines) can
be located once and projected into every frame, and ball/player motion can
be stabilised for analysis.

Players and static broadcast graphics are masked out before feature
extraction. After a scene cut the frame is relocalised against all stored
keyframes; if that fails a new reference is started. After the pass,
``link_references`` joins references that view the same gym (e.g. started
after a fast pan) into one coordinate system.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import cv2
import numpy as np
import pandas as pd

from courtvision.config import CameraConfig
from courtvision.geometry import apply_homography, homography_is_sane, polygon_overlap

log = logging.getLogger(__name__)


@dataclass
class RegResult:
    ok: bool
    H: np.ndarray | None          # full-resolution frame -> reference
    ref_id: int
    inliers: int
    source: str                   # chain | keyframe | reloc | new_ref | fail
    linked_to_previous: bool      # frame registered relative to the previous frame


@dataclass
class _Keyframe:
    ref_id: int
    frame: int
    pts: np.ndarray
    des: np.ndarray
    H: np.ndarray                 # proc-scale frame -> reference (proc scale)


def estimate_overlay_mask(frames: list[np.ndarray], proc_width: int, min_presence: float = 0.8) -> np.ndarray | None:
    """Find static on-screen graphics (score bugs, logos) from sampled frames.

    Corner features that stay at the same pixel in nearly every sampled frame
    belong to overlays: scene corners move whenever the camera moves (unlike
    straight edges, which can look static along the direction of a pan).
    Returns a uint8 mask (255 = keep) at processing scale, or None when the
    camera barely moves (the mask would cover the scene itself).
    """
    if len(frames) < 6:
        return None
    h, w = frames[0].shape[:2]
    scale = proc_width / float(w)
    size = (proc_width, max(1, int(round(h * scale))))
    acc = np.zeros((size[1], size[0]), dtype=np.float32)
    for f in frames:
        gray = cv2.cvtColor(cv2.resize(f, size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        harris = cv2.cornerHarris(np.float32(gray), 2, 3, 0.04)
        corners = (harris > 0.01 * max(float(harris.max()), 1e-9)).astype(np.uint8)
        acc += cv2.dilate(corners, np.ones((5, 5), np.uint8)) > 0
    presence = acc / len(frames)
    static = (presence >= min_presence).astype(np.uint8) * 255
    if static.mean() / 255.0 > 0.15:
        return None
    static = cv2.dilate(static, np.ones((15, 15), np.uint8))
    return np.where(static > 0, 0, 255).astype(np.uint8)


class CameraRegistrar:
    def __init__(self, cfg: CameraConfig, width: int, height: int, overlay_mask: np.ndarray | None = None):
        self.cfg = cfg
        self.width = width
        self.height = height
        self.scale = cfg.proc_width / float(width)
        self.proc_size = (cfg.proc_width, max(1, int(round(height * self.scale))))
        S = np.diag([self.scale, self.scale, 1.0])
        self._S, self._S_inv = S, np.linalg.inv(S)
        self.overlay = overlay_mask
        if overlay_mask is not None and overlay_mask.shape[::-1] != self.proc_size:
            self.overlay = cv2.resize(overlay_mask, self.proc_size, interpolation=cv2.INTER_NEAREST)
        self.orb = cv2.ORB_create(nfeatures=cfg.max_features, scaleFactor=1.2, nlevels=8, fastThreshold=12)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        self.keyframes: list[_Keyframe] = []
        self.n_refs = 0
        self._prev = None            # (pts, des, H_proc, ref_id)
        self._active: _Keyframe | None = None
        self._fail_streak = 0

    # ------------------------------------------------------------------ utils
    def _features(self, frame: np.ndarray, person_boxes) -> tuple[np.ndarray, np.ndarray] | None:
        gray = cv2.cvtColor(cv2.resize(frame, self.proc_size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        mask = self.overlay.copy() if self.overlay is not None else np.full(gray.shape, 255, np.uint8)
        for box in person_boxes:
            x1, y1, x2, y2 = (np.asarray(box[:4], dtype=float) * self.scale)
            pw, ph = (x2 - x1) * 0.15, (y2 - y1) * 0.10
            cv2.rectangle(mask, (int(x1 - pw), int(y1 - ph)), (int(x2 + pw), int(y2 + ph)), 0, -1)
        kps, des = self.orb.detectAndCompute(gray, mask)
        if des is None or len(kps) < 25:
            return None
        pts = np.float32([k.pt for k in kps])
        return pts, des

    def _match(self, pts_a, des_a, pts_b, des_b, max_scale: float | None = None) -> tuple[np.ndarray | None, int, float]:
        """Homography mapping frame A (proc) -> frame B (proc)."""
        H, n_in, ratio, _ = self.match_inliers(pts_a, des_a, pts_b, des_b, max_scale)
        return H, n_in, ratio

    def match_inliers(self, pts_a, des_a, pts_b, des_b, max_scale: float | None = None):
        """Like ``_match`` but also returns the inlier points in frame B (proc scale)."""
        if len(des_a) < 8 or len(des_b) < 8:
            return None, 0, 0.0, None
        pairs = self.matcher.knnMatch(des_a, des_b, k=2)
        good = [m for m, *rest in (p for p in pairs if len(p) >= 1) if not rest or m.distance < 0.8 * rest[0].distance]
        if len(good) < self.cfg.min_inliers:
            return None, len(good), 0.0, None
        src = pts_a[[m.queryIdx for m in good]]
        dst = pts_b[[m.trainIdx for m in good]]
        method = getattr(cv2, "USAC_MAGSAC", cv2.RANSAC)
        H, inl = cv2.findHomography(src, dst, method, 2.5, maxIters=2000, confidence=0.995)
        if H is None or inl is None:
            return None, 0, 0.0, None
        mask = inl.ravel().astype(bool)
        n_in = int(mask.sum())
        ratio = n_in / float(len(good))
        if n_in < self.cfg.min_inliers or ratio < self.cfg.min_inlier_ratio:
            return None, n_in, ratio, None
        if not homography_is_sane(H, max_scale or self.cfg.max_scale_change):
            return None, n_in, ratio, None
        return H, n_in, ratio, dst[mask]

    def spread_ok(self, inlier_pts: np.ndarray | None, min_w: float = 0.25, min_h: float = 0.12) -> bool:
        """Inliers cover a real part of the view, not one small repeated pattern (e.g. a logo)."""
        if inlier_pts is None or len(inlier_pts) == 0:
            return False
        span = inlier_pts.max(axis=0) - inlier_pts.min(axis=0)
        return span[0] >= min_w * self.proc_size[0] and span[1] >= min_h * self.proc_size[1]

    def _to_full(self, H_proc: np.ndarray) -> np.ndarray:
        H = self._S_inv @ H_proc @ self._S
        return H / H[2, 2]

    def _overlap(self, Ha, Hb) -> float:
        return polygon_overlap(Ha, Hb, self.proc_size[0], self.proc_size[1])

    def _add_keyframe(self, frame_idx, pts, des, H, ref_id) -> _Keyframe:
        kf = _Keyframe(ref_id, frame_idx, pts, des, H.copy())
        self.keyframes.append(kf)
        return kf

    def _new_reference(self, frame_idx, pts, des) -> RegResult:
        ref_id = self.n_refs
        self.n_refs += 1
        H = np.eye(3)
        self._active = self._add_keyframe(frame_idx, pts, des, H, ref_id)
        self._prev = (pts, des, H, ref_id)
        self._fail_streak = 0
        return RegResult(True, np.eye(3), ref_id, len(pts), "new_ref", False)

    def _best_keyframe_match(self, pts, des, candidates: list[_Keyframe]):
        best = None
        for kf in candidates:
            H_cur_kf, n_in, _ = self._match(pts, des, kf.pts, kf.des)
            if H_cur_kf is None:
                continue
            if best is None or n_in > best[1]:
                best = (kf, n_in, kf.H @ H_cur_kf)
        return best

    # ------------------------------------------------------------- main step
    def process(self, frame_idx: int, frame: np.ndarray, person_boxes, scene_cut: bool) -> RegResult:
        """Register one frame.

        Frames are matched directly against the *active keyframe* of the
        current camera, so error only accumulates once per keyframe hop rather
        than once per frame. The previous frame is a fallback when the
        keyframe match fails (fast motion), and relocalisation against all
        keyframes handles cuts and recoveries.
        """
        feats = self._features(frame, person_boxes)
        if feats is None:
            self._fail_streak += 1
            ref = self._prev[3] if self._prev else -1
            if scene_cut:
                self._prev = None
                self._active = None
            return RegResult(False, None, ref, 0, "fail", False)
        pts, des = feats
        if not self.keyframes:
            return self._new_reference(frame_idx, pts, des)

        def strong(H, n_in, ratio):
            return H is not None and (not scene_cut or (ratio > 0.5 and n_in >= 2 * self.cfg.min_inliers))

        # 1) the active keyframe (direct, drift-free within this keyframe's span)
        kf = self._active
        if kf is not None and self._prev is not None:
            H_cur_kf, n_in, ratio = self._match(pts, des, kf.pts, kf.des)
            if strong(H_cur_kf, n_in, ratio):
                H = kf.H @ H_cur_kf
                H /= H[2, 2]
                self._maybe_new_keyframe(frame_idx, pts, des, H, kf, n_in)
                self._prev = (pts, des, H, kf.ref_id)
                self._fail_streak = 0
                return RegResult(True, self._to_full(H), kf.ref_id, n_in, "keyframe", True)

        # 2) fallback: chain from the previous frame, then promote this frame to a keyframe
        if self._prev is not None:
            p_pts, p_des, p_H, p_ref = self._prev
            H_cur_prev, n_in, ratio = self._match(pts, des, p_pts, p_des)
            if strong(H_cur_prev, n_in, ratio):
                H = p_H @ H_cur_prev
                H /= H[2, 2]
                new = self._add_keyframe(frame_idx, pts, des, H, p_ref)
                self._active = new
                self._prev = (pts, des, H, p_ref)
                self._fail_streak = 0
                return RegResult(True, self._to_full(H), p_ref, n_in, "chain", True)

        # 3) relocalise (after a cut or a tracking failure).
        if scene_cut or self._fail_streak % 5 == 0:
            best = self._best_keyframe_match(pts, des, self._reloc_candidates())
            if best is not None:
                kf, n_in, H = best
                H = H / H[2, 2]
                self._prev = (pts, des, H, kf.ref_id)
                self._active = kf
                self._fail_streak = 0
                return RegResult(True, self._to_full(H), kf.ref_id, n_in, "reloc", False)
        self._fail_streak += 1
        if scene_cut or self._fail_streak > 30:
            return self._new_reference(frame_idx, pts, des)
        self._prev = None
        return RegResult(False, None, -1, 0, "fail", False)

    def _maybe_new_keyframe(self, frame_idx, pts, des, H, active: _Keyframe, n_in: int) -> None:
        """Switch to a better-overlapping existing keyframe, or create a new one
        when the view has moved away from the active keyframe."""
        ov = self._overlap(H, active.H)
        if ov >= self.cfg.new_keyframe_overlap and n_in >= 3 * self.cfg.min_inliers:
            return
        same_ref = [k for k in self.keyframes if k.ref_id == active.ref_id and k is not active]
        ranked = sorted(same_ref, key=lambda k: -self._overlap(H, k.H))[:2]
        for k in ranked:
            if self._overlap(H, k.H) <= ov:
                break
            H_cur_k, n_k, _ = self._match(pts, des, k.pts, k.des)
            if H_cur_k is not None and n_k >= n_in:
                self._active = k              # revisiting a known view: re-anchor (loop closure)
                return
        self._active = self._add_keyframe(frame_idx, pts, des, H, active.ref_id)

    def _reloc_candidates(self) -> list[_Keyframe]:
        # Newest keyframes first; cap the work done per relocalisation.
        return list(reversed(self.keyframes))[:24]


# ------------------------------------------------------------ reference linking
def link_samples(frames: pd.DataFrame, per_ref: int, min_frames: int) -> dict[int, list[int]]:
    """Frames used to link each sizeable reference: spread over its time span,
    the best-registered frame (most inliers) of each time bin."""
    ok = frames[frames["reg_ok"].astype(bool) & (frames["ref_id"] >= 0)]
    out: dict[int, list[int]] = {}
    for ref, g in ok.groupby("ref_id"):
        if len(g) < min_frames:
            continue
        g = g.sort_values("frame")
        bins = np.array_split(np.arange(len(g)), min(per_ref, len(g)))
        out[int(ref)] = [int(g["frame"].iloc[b[np.argmax(g["inliers"].to_numpy()[b])]]) for b in bins if len(b)]
    return out


def link_references(frames: pd.DataFrame, samples: dict[int, list[int]], images: dict[int, np.ndarray],
                    person_boxes: dict[int, list], cfg: CameraConfig, width: int, height: int,
                    overlay_mask: np.ndarray | None = None) -> tuple[pd.DataFrame, dict]:
    """Express separately started camera references in one coordinate system.

    Registration starts a new reference when it loses track (fast pan, heavy
    zoom). Frames of different references that view the same part of the gym
    are matched; ``H_BA`` (reference B -> reference A) follows from the two
    frames' own homographies. A link is accepted only when a second,
    independent frame pair (both frames different) gives the same mapping, so
    repetitive or mirror-like structures (the two ends of a court) cannot
    produce a false link. References are joined to the largest one along the
    strongest links; unlinked references keep their own coordinates.
    """
    from courtvision.detection.store import H_COLUMNS, frame_homographies

    report: dict = {"references": {int(r): len(v) for r, v in samples.items()}, "links": [], "root": None,
                    "unlinked": []}
    if len(samples) < 2:
        return frames, report
    reg = CameraRegistrar(cfg, width, height, overlay_mask)
    feats = {}
    for f, img in images.items():
        res = reg._features(img, person_boxes.get(f, []))
        if res is not None:
            feats[f] = res
    Hs = frame_homographies(frames)
    sizes = frames[frames["reg_ok"].astype(bool)]["ref_id"].value_counts()
    refs = sorted(samples, key=lambda r: -int(sizes.get(r, 0)))
    corners = np.array([[0, 0], [width, 0], [width, height], [0, height]], dtype=float)
    tol = 0.03 * width
    min_in = max(cfg.min_inliers, cfg.link_min_inliers)
    links: dict[tuple[int, int], dict] = {}
    for i, A in enumerate(refs):
        for B in refs[i + 1:]:
            cands = []
            for fa in samples[A]:
                if fa not in feats or fa not in Hs:
                    continue
                for fb in samples[B]:
                    if fb not in feats or fb not in Hs:
                        continue
                    H, n_in, _, inl = reg.match_inliers(*feats[fb], *feats[fa], max_scale=cfg.link_max_scale)
                    if H is None or n_in < min_in or not reg.spread_ok(inl):
                        continue
                    H_BA = Hs[fa] @ reg._to_full(H) @ np.linalg.inv(Hs[fb])
                    cands.append((n_in, H_BA / H_BA[2, 2], fa, fb))
            cands.sort(key=lambda c: -c[0])
            for n_in, H_BA, fa, fb in cands:
                P = apply_homography(Hs[fb], corners)        # frame fb's footprint in reference B
                Q = apply_homography(H_BA, P)
                support = [d for d in cands if d[2] != fa and d[3] != fb
                           and np.max(np.linalg.norm(apply_homography(d[1], P) - Q, axis=1)) <= tol]
                if support:
                    links[(A, B)] = {"inliers": n_in, "H": H_BA, "frames": [fa, fb], "support": len(support)}
                    break
    root = refs[0]
    to_root = {root: np.eye(3)}
    while True:
        best = None
        for (A, B), L in links.items():
            if (A in to_root) != (B in to_root) and (best is None or L["inliers"] > best[1]["inliers"]):
                best = ((A, B), L)
        if best is None:
            break
        (A, B), L = best
        new, old = (B, A) if A in to_root else (A, B)
        if A in to_root:
            to_root[B] = to_root[A] @ L["H"]
        else:
            to_root[A] = to_root[B] @ np.linalg.inv(L["H"])
        report["links"].append({"ref": int(new), "joined_to": int(old), "inliers": int(L["inliers"]),
                                "frames": [int(x) for x in L["frames"]], "agreeing_pairs": int(L["support"])})
    out = frames.copy()
    for ref, T in to_root.items():
        if ref == root:
            continue
        sel = (out["ref_id"] == ref).to_numpy()
        reg_sel = sel & out["reg_ok"].astype(bool).to_numpy()
        if reg_sel.any():
            H = out.loc[reg_sel, H_COLUMNS].to_numpy(float).reshape(-1, 3, 3)
            Hn = T[None] @ H
            Hn /= Hn[:, 2:3, 2:3]
            out.loc[reg_sel, H_COLUMNS] = Hn.reshape(-1, 9)
        out.loc[sel, "ref_id"] = root
    report["root"] = int(root)
    report["unlinked"] = [int(r) for r in refs if r not in to_root]
    return out, report
