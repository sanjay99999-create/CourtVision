"""Team assignment from jersey colours, and player-track stitching.

Each sampled player detection carries a torso colour histogram (weighted by
how visible the torso is: samples partly hidden behind a player in front
count less). Histograms
are Hellinger-transformed and clustered with weighted k-means (default k=3:
two teams plus referees/others). The two clusters covering the most
track-time are the teams. Every track is labelled by a majority vote of its
own samples, so a track that mixes two jersey colours (an identity switch)
is reported as uncertain rather than forced into a team.

Stitching then joins fragments of the same player (same team, compatible
appearance, physically reachable position across the gap).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from courtvision.config import PlayerTrackConfig, TeamConfig
from courtvision.entities import TEAM_A, TEAM_B, TEAM_OTHER, UNKNOWN, VideoInfo
from courtvision.frames import FrameIndex
from courtvision.geometry import apply_homography, torso_occlusion

log = logging.getLogger(__name__)


@dataclass
class TeamModel:
    centroids: np.ndarray            # (k, d) in Hellinger space
    cluster_team: dict[int, str]     # cluster index -> "A" | "B" | "other"
    colors: dict[str, list[int]]     # team -> representative BGR colour
    separation: float                # distance between the two team centroids
    reliable: bool
    names: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "cluster_team": {int(k): v for k, v in self.cluster_team.items()},
            "colors_bgr": self.colors,
            "separation": round(self.separation, 4),
            "reliable": self.reliable,
            "names": self.names,
        }


def weighted_kmeans(X: np.ndarray, w: np.ndarray, k: int, seed: int = 0, restarts: int = 8, iters: int = 60):
    rng = np.random.default_rng(seed)
    n = len(X)
    k = min(k, n)
    best = None
    for _ in range(restarts):
        idx = [int(rng.choice(n, p=w / w.sum()))]
        for _ in range(1, k):
            d2 = np.min(((X[:, None, :] - X[idx][None, :, :]) ** 2).sum(-1), axis=1) * w
            if d2.sum() <= 0:
                idx.append(int(rng.integers(n)))
            else:
                idx.append(int(rng.choice(n, p=d2 / d2.sum())))
        C = X[idx].copy()
        for _ in range(iters):
            d = ((X[:, None, :] - C[None, :, :]) ** 2).sum(-1)
            lab = d.argmin(1)
            newC = np.array([np.average(X[lab == j], axis=0, weights=w[lab == j]) if np.any(lab == j) else C[j]
                             for j in range(k)])
            if np.allclose(newC, C, atol=1e-6):
                break
            C = newC
        inertia = float((d[np.arange(n), lab] * w).sum())
        if best is None or inertia < best[0]:
            best = (inertia, C, lab)
    return best[1], best[2]


def _hex_to_bgr(h: str) -> np.ndarray:
    h = h.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return np.array([b, g, r], dtype=float)


def track_samples(tracks: pd.DataFrame, features: dict[str, np.ndarray]) -> pd.DataFrame:
    """Join sampled jersey features onto tracks (one row per sample).

    Each sample gets a weight ``w = (1 - occlusion)^2`` from how much of its
    torso is covered by a player standing in front: covered pixels may show
    the occluder's jersey. Boxes are wider than bodies, so occluded samples are
    down-weighted rather than dropped.
    """
    if len(features.get("det_row", [])) == 0 or tracks.empty:
        return pd.DataFrame(columns=["track_id", "frame", "fi", "w"])
    row_to_feat = {int(r): i for i, r in enumerate(features["det_row"])}
    sel = []
    for f, g in tracks.groupby("frame", sort=False):
        occ = torso_occlusion(g[["x1", "y1", "x2", "y2"]].to_numpy(float))
        for (t, r), o in zip(g[["track_id", "det_row"]].itertuples(index=False), occ):
            i = row_to_feat.get(int(r))
            if i is not None:
                sel.append((int(t), int(f), i, max(0.01, (1.0 - float(o)) ** 2)))
    return pd.DataFrame(sel, columns=["track_id", "frame", "fi", "w"])


def _weights(samples: pd.DataFrame) -> np.ndarray:
    return samples["w"].to_numpy(float) if "w" in samples else np.ones(len(samples))


def fit_team_model(tracks: pd.DataFrame, features: dict[str, np.ndarray], cfg: TeamConfig) -> tuple[TeamModel | None, pd.DataFrame]:
    samples = track_samples(tracks, features)
    if samples.empty:
        return None, samples
    H = np.sqrt(np.clip(features["feature"], 0, None))
    counts = samples.groupby("track_id").size()
    good = counts[counts >= cfg.min_track_samples].index
    if len(good) < 2:
        return None, samples
    sub = samples[samples["track_id"].isin(good)].assign(_w=lambda d: _weights(d))
    per_track = sub.groupby("track_id")["fi"].apply(list)
    per_w = sub.groupby("track_id")["_w"].apply(list)
    X = np.array([np.average(H[idx], axis=0, weights=per_w[t]) for t, idx in per_track.items()])
    w = np.array([sum(per_w[t]) for t in per_track.index], dtype=float)
    k = int(min(cfg.n_clusters, len(X)))
    C, lab = weighted_kmeans(X, w, k)
    mass = np.array([w[lab == j].sum() for j in range(k)])
    order = np.argsort(-mass)
    team_clusters = order[:2]
    colors_bgr = features["color"].astype(float)
    cluster_color = {}
    for j in range(k):
        idx = np.concatenate([per_track.iloc[i] for i in np.nonzero(lab == j)[0]]) if np.any(lab == j) else np.array([], int)
        cluster_color[j] = np.median(colors_bgr[idx], axis=0) if len(idx) else np.array([128, 128, 128.0])
    a, b = team_clusters if len(team_clusters) == 2 else (team_clusters[0], team_clusters[0])
    if cfg.colors.get(TEAM_A) and cfg.colors.get(TEAM_B):
        ca, cb = _hex_to_bgr(cfg.colors[TEAM_A]), _hex_to_bgr(cfg.colors[TEAM_B])
        cost_keep = np.linalg.norm(cluster_color[a] - ca) + np.linalg.norm(cluster_color[b] - cb)
        cost_swap = np.linalg.norm(cluster_color[a] - cb) + np.linalg.norm(cluster_color[b] - ca)
        if cost_swap < cost_keep:
            a, b = b, a
    elif cluster_color[b].mean() > cluster_color[a].mean():
        a, b = b, a                       # convention: lighter jersey = Team A
    cluster_team = {j: TEAM_OTHER for j in range(k)}
    cluster_team[int(a)] = TEAM_A
    if b != a:
        cluster_team[int(b)] = TEAM_B
    separation = float(np.linalg.norm(C[a] - C[b])) if b != a else 0.0
    model = TeamModel(C, cluster_team, {TEAM_A: cluster_color[a].astype(int).tolist(), TEAM_B: cluster_color[b].astype(int).tolist()},
                      separation, reliable=separation >= 0.25 and len(X) >= 4)
    model.names = {TEAM_A: cfg.names.get(TEAM_A, "Team A"), TEAM_B: cfg.names.get(TEAM_B, "Team B")}
    return model, samples


def assign_teams(tracks: pd.DataFrame, features: dict[str, np.ndarray], model: TeamModel | None,
                 samples: pd.DataFrame) -> pd.DataFrame:
    """Per-track team label with (visibility-weighted) vote share. One row per track."""
    rows = []
    track_ids = tracks["track_id"].unique() if len(tracks) else []
    if model is None:
        return pd.DataFrame([(int(t), UNKNOWN, 0.0, 0) for t in track_ids], columns=["track_id", "team", "team_conf", "samples"])
    H = np.sqrt(np.clip(features["feature"], 0, None))
    sub = samples.assign(_w=_weights(samples))
    by_track = {int(t): (g["fi"].to_numpy(), g["_w"].to_numpy()) for t, g in sub.groupby("track_id")}
    for t in track_ids:
        idx, w = by_track.get(int(t), ([], None))
        if len(idx) == 0:
            rows.append((int(t), UNKNOWN, 0.0, 0))
            continue
        d = ((H[idx][:, None, :] - model.centroids[None, :, :]) ** 2).sum(-1)
        votes: dict[str, float] = {}
        for j, wk in zip(d.argmin(1), w):
            team = model.cluster_team[int(j)]
            votes[team] = votes.get(team, 0.0) + float(wk)
        best = max(votes, key=votes.get)
        share = votes[best] / sum(votes.values())
        team = best if share >= 0.6 else UNKNOWN
        rows.append((int(t), team, round(share, 3), len(idx)))
    return pd.DataFrame(rows, columns=["track_id", "team", "team_conf", "samples"])


def sample_teams(features: dict[str, np.ndarray], model: TeamModel | None, samples: pd.DataFrame) -> pd.DataFrame:
    """Team label of every individual jersey sample (track_id, frame, team, w)."""
    if model is None or samples.empty:
        return pd.DataFrame(columns=["track_id", "frame", "team", "w"])
    H = np.sqrt(np.clip(features["feature"], 0, None))
    X = H[samples["fi"].to_numpy()]
    d = ((X[:, None, :] - model.centroids[None, :, :]) ** 2).sum(-1)
    teams = [model.cluster_team[int(j)] for j in d.argmin(1)]
    return pd.DataFrame({"track_id": samples["track_id"].to_numpy(), "frame": samples["frame"].to_numpy(), "team": teams,
                         "w": np.round(_weights(samples), 3)})


class TeamResolver:
    """Team of a track *at a given time*.

    Uses jersey samples of that track within a window around the moment
    (robust to identity switches inside a track), weighted by visibility,
    falling back to the track's overall majority label.
    """

    def __init__(self, track_teams: dict[int, str], samples: pd.DataFrame, fps: float, window_s: float = 1.0,
                 min_weight: float = 1.5):
        self.track_teams = track_teams
        self.window = int(round(window_s * fps))
        self.min_weight = min_weight
        samples = samples.assign(_w=_weights(samples)) if len(samples) else samples
        self.by_track = {int(t): (g["frame"].to_numpy(), g["team"].to_numpy(), g["_w"].to_numpy())
                         for t, g in samples.groupby("track_id")} if len(samples) else {}

    def team_at(self, track_id: int | None, frame: int) -> str | None:
        if track_id is None:
            return None
        local = self.by_track.get(int(track_id))
        if local is not None:
            frames, teams, w = local
            near = np.abs(frames - frame) <= self.window
            votes: dict[str, float] = {}
            for t, wk in zip(teams[near], w[near]):
                if t in (TEAM_A, TEAM_B, TEAM_OTHER):
                    votes[t] = votes.get(t, 0.0) + float(wk)
            total = sum(votes.values())
            if total >= self.min_weight:
                best = max(votes, key=votes.get)
                if votes[best] / total >= 0.7:
                    return best if best in (TEAM_A, TEAM_B) else None
        team = self.track_teams.get(int(track_id))
        return team if team in (TEAM_A, TEAM_B) else None


def stitch_tracks(tracks: pd.DataFrame, teams: pd.DataFrame, features: dict[str, np.ndarray], samples: pd.DataFrame,
                  cfg: PlayerTrackConfig, info: VideoInfo, fi: FrameIndex) -> tuple[pd.DataFrame, dict[int, int]]:
    """Join fragments of the same player. Returns (tracks with new ids, old->new id map)."""
    if tracks.empty or not cfg.stitch:
        return tracks, {}
    team_of = dict(zip(teams["track_id"], teams["team"]))
    H = np.sqrt(np.clip(features["feature"], 0, None)) if len(features.get("feature", [])) else None
    app = {}
    if H is not None and not samples.empty:
        sub = samples.assign(_w=_weights(samples))
        for t, g in sub.groupby("track_id"):
            app[int(t)] = np.average(H[g["fi"].to_numpy()], axis=0, weights=g["_w"].to_numpy())
    g = tracks.groupby("track_id")
    first = g.head(1).set_index("track_id")
    last = g.tail(1).set_index("track_id")
    tail = g.tail(6)
    max_gap = int(round(cfg.stitch_max_gap_s * info.fps))
    vel = {}
    for t, grp in tail.groupby("track_id"):
        if len(grp) >= 2 and grp["frame"].iloc[-1] > grp["frame"].iloc[0]:
            dfm = grp["frame"].iloc[-1] - grp["frame"].iloc[0]
            fx = ((grp["x1"] + grp["x2"]) / 2).to_numpy()
            vel[int(t)] = np.array([(fx[-1] - fx[0]) / dfm, (grp["y2"].iloc[-1] - grp["y2"].iloc[0]) / dfm])
    candidates: dict[int, list] = {}
    for a in first.index:
        ta = team_of.get(a, UNKNOWN)
        if ta not in (TEAM_A, TEAM_B):
            continue
        la = last.loc[a]
        h = float(la.y2 - la.y1)
        for b in first.index:
            if a == b or team_of.get(b) != ta:
                continue
            fb = first.loc[b]
            gap = int(fb["frame"] - la["frame"])
            if gap <= 0 or gap > max_gap or fi.scene_of(int(fb["frame"])) != fi.scene_of(int(la["frame"])):
                continue
            pa = np.array([(la.x1 + la.x2) / 2, la.y2])
            A = fi.image_motion(int(la["frame"]), int(fb["frame"]))
            if A is not None:
                pa = apply_homography(A, [pa])[0]
            pa = pa + vel.get(int(a), np.zeros(2)) * min(gap, int(0.5 * info.fps))
            pb = np.array([(fb.x1 + fb.x2) / 2, fb.y2])
            dist = float(np.linalg.norm(pa - pb))
            reach = 0.3 * h + cfg.stitch_max_speed_bh_per_s * h * gap / info.fps
            size_ratio = (fb.y2 - fb.y1) / max(h, 1.0)
            if dist > reach or not (0.7 <= size_ratio <= 1.4):
                continue
            ad = float(np.linalg.norm(app[a] - app[b])) if a in app and b in app else 0.3
            candidates.setdefault(a, []).append((dist / reach + 1.5 * ad + 0.3 * gap / max_gap, a, b))
    # Keep only unambiguous joins: the best option must clearly beat the runner-up
    # for both the ending fragment and the starting fragment.
    by_start: dict[int, list] = {}
    for opts in candidates.values():
        for c in opts:
            by_start.setdefault(c[2], []).append(c)
    pairs = []
    for a, opts in candidates.items():
        opts.sort()
        best = opts[0]
        if len(opts) > 1 and opts[1][0] < 1.5 * best[0] + 0.05:
            continue
        rivals = sorted(by_start[best[2]])
        if rivals[0][1] != a or (len(rivals) > 1 and rivals[1][0] < 1.5 * rivals[0][0] + 0.05):
            continue
        pairs.append(best)
    pairs.sort()
    ids = list(first.index)
    used_end, used_start, mapping = set(), set(), {}
    for _, a, b in pairs:
        if a in used_end or b in used_start:
            continue
        used_end.add(a)
        used_start.add(b)
        mapping[b] = a

    def root(t):
        while t in mapping:
            t = mapping[t]
        return t

    remap = {int(t): int(root(t)) for t in ids}
    out = tracks.copy()
    out["track_id"] = out["track_id"].map(remap)
    out = out.sort_values(["frame", "track_id"]).drop_duplicates(["frame", "track_id"]).reset_index(drop=True)
    return out, remap
