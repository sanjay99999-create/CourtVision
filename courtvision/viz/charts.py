"""Matplotlib charts for the report (all functions write PNG files)."""

from __future__ import annotations

import logging
import math
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from courtvision.analysis.court import ZONE_LABELS, ZONES, basket_relative, court_polylines  # noqa: E402
from courtvision.entities import CALIBRATED, DETECTED, MADE, MISSED, TEAM_A, TEAM_B  # noqa: E402
from courtvision.stats.movement import heatmap  # noqa: E402

log = logging.getLogger(__name__)

FALLBACK = {TEAM_A: "#1f77b4", TEAM_B: "#d62728"}


def team_colors(stats: dict) -> dict[str, str]:
    """Display colours: the learned jersey colour unless it is too light/dark to read."""
    out = {}
    for T in (TEAM_A, TEAM_B):
        bgr = stats["teams"][T].get("jersey_bgr")
        if bgr:
            b, g, r = bgr
            lum = 0.299 * r + 0.587 * g + 0.114 * b
            if 40 < lum < 200:
                out[T] = f"#{r:02x}{g:02x}{b:02x}"
                continue
        out[T] = FALLBACK[T]
    if out[TEAM_A] == out[TEAM_B]:
        out = dict(FALLBACK)
    return out


def draw_court(ax, std, half: bool = False, color: str = "#555", lw: float = 1.2) -> None:
    for line in court_polylines(std):
        ax.plot(line[:, 0], line[:, 1], color=color, lw=lw, zorder=1)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_facecolor("#f3e7d3")
    pad = 0.8
    ax.set_xlim(-std.length / 2 - pad, std.length / 2 + pad)
    ax.set_ylim(-std.width / 2 - pad, std.width / 2 + pad)


def draw_half_court(ax, std) -> None:
    """Half court in basket-relative coordinates: x = lateral, y = metres from baseline."""
    for line in court_polylines(std):
        sel = line[:, 0] >= -0.01
        if not sel.any():
            continue
        pts = line[sel]
        u, v = basket_relative(std, pts[:, 0], pts[:, 1], 1)
        ax.plot(v, u + std.basket_from_baseline, color="#555", lw=1.2, zorder=1)
    ax.set_aspect("equal")
    ax.set_xlim(-std.width / 2 - 0.5, std.width / 2 + 0.5)
    ax.set_ylim(-0.5, std.length / 2 + 0.5)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_facecolor("#f3e7d3")


def _save(fig, path: Path) -> str:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)     # tight layout may not fit sparse charts; harmless
        fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return str(path)


def shot_chart(path: Path, shots, std, names, colors) -> str | None:
    located = [s for s in shots if s.counted and s.location.source == CALIBRATED and s.location.court_x is not None]
    if not located:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(11, 6.2))
    for ax, T in zip(axes, (TEAM_A, TEAM_B)):
        draw_half_court(ax, std)
        mine = [s for s in located if s.shooter_team == T]
        for s in mine:
            basket = 1 if s.location.court_x >= 0 else 0
            u, v = basket_relative(std, s.location.court_x, s.location.court_y, basket)
            if basket == 0:
                v = -v  # rotate the left half by 180 degrees so both baskets share one chart
            x, y = v, u + std.basket_from_baseline
            if s.outcome == MADE:
                ax.scatter(x, y, s=70, c=colors[T], edgecolors="k", zorder=3)
            elif s.outcome == MISSED:
                ax.scatter(x, y, s=70, marker="x", c=colors[T], linewidths=2, zorder=3)
            else:
                ax.scatter(x, y, s=70, facecolors="none", edgecolors="#666", linestyle="--", zorder=3)
        made = sum(1 for s in mine if s.outcome == MADE)
        ax.set_title(f"{names[T]}: {made}/{len(mine)} located FGM/FGA")
    fig.suptitle("Shot chart (o made, x missed, dashed = outcome unknown)")
    return _save(fig, path)


def distance_chart(path: Path, shots, names, colors) -> str | None:
    est = [s for s in shots if s.counted and s.location.distance_m is not None]
    if not est:
        return None
    bins = [0, 1.5, 3, 4.5, 6, 7.5, 9, 30]
    labels = ["0-1.5", "1.5-3", "3-4.5", "4.5-6", "6-7.5", "7.5-9", "9+"]
    fig, ax = plt.subplots(figsize=(9, 4))
    width = 0.38
    for k, T in enumerate((TEAM_A, TEAM_B)):
        d = [s for s in est if s.shooter_team == T]
        att = np.histogram([s.location.distance_m for s in d], bins=bins)[0]
        mk = np.histogram([s.location.distance_m for s in d if s.outcome == MADE], bins=bins)[0]
        x = np.arange(len(labels)) + (k - 0.5) * width
        ax.bar(x, att, width, color=colors[T], alpha=0.35, label=f"{names[T]} attempts")
        ax.bar(x, mk, width, color=colors[T], label=f"{names[T]} makes")
    ax.set_xticks(np.arange(len(labels)), labels)
    ax.set_xlabel("Shot distance (m)" + (" - ESTIMATED" if any(s.location.source != CALIBRATED for s in est) else ""))
    ax.set_ylabel("Shots")
    ax.legend(fontsize=8)
    ax.set_title("Shots by distance")
    return _save(fig, path)


def zone_chart(path: Path, stats, names, colors) -> str | None:
    if not any(stats["teams"][T]["zones"][z]["attempts"] for T in (TEAM_A, TEAM_B) for z in ZONES):
        return None
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    x = np.arange(len(ZONES))
    width = 0.38
    for k, T in enumerate((TEAM_A, TEAM_B)):
        z = stats["teams"][T]["zones"]
        att = [z[n]["attempts"] for n in ZONES]
        mk = [z[n]["made"] for n in ZONES]
        pts = [z[n]["points"] for n in ZONES]
        axes[0].bar(x + (k - 0.5) * width, att, width, color=colors[T], alpha=0.35, label=f"{names[T]} FGA")
        axes[0].bar(x + (k - 0.5) * width, mk, width, color=colors[T], label=f"{names[T]} FGM")
        axes[1].bar(x + (k - 0.5) * width, pts, width, color=colors[T], label=names[T])
    for ax, title in zip(axes, ("Attempts and makes by zone", "Points by zone")):
        ax.set_xticks(x, [ZONE_LABELS[z].replace(" ", "\n", 1) for z in ZONES], fontsize=8)
        ax.set_title(title)
        ax.legend(fontsize=8)
    return _save(fig, path)


def scoring_timeline(path: Path, flow, names, colors, start_t: float, end_t: float) -> str | None:
    tl = flow["timeline"]
    if not tl:
        return None
    fig, axes = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True, gridspec_kw={"height_ratios": [3, 2]})
    a0, b0 = flow["initial_score"][TEAM_A], flow["initial_score"][TEAM_B]
    times = [start_t] + [t["time"] for t in tl] + [end_t]
    sa = [a0] + [t["score_A"] for t in tl] + [tl[-1]["score_A"]]
    sb = [b0] + [t["score_B"] for t in tl] + [tl[-1]["score_B"]]
    axes[0].step(times, sa, where="post", color=colors[TEAM_A], lw=2, label=names[TEAM_A])
    axes[0].step(times, sb, where="post", color=colors[TEAM_B], lw=2, label=names[TEAM_B])
    for t in tl:
        axes[0].annotate(f"+{t['points']}", (t["time"], t["score_A"] if t["team"] == TEAM_A else t["score_B"]),
                         textcoords="offset points", xytext=(2, 4), fontsize=7, color=colors[t["team"]])
    axes[0].set_ylabel("Video-derived score")
    axes[0].legend()
    axes[0].set_title("Scoring progression")
    margin = [a - b for a, b in zip(sa, sb)]
    axes[1].step(times, margin, where="post", color="k", lw=1)
    axes[1].fill_between(times, margin, 0, step="post", where=[m > 0 for m in margin], color=colors[TEAM_A], alpha=0.4)
    axes[1].fill_between(times, margin, 0, step="post", where=[m < 0 for m in margin], color=colors[TEAM_B], alpha=0.4)
    axes[1].axhline(0, color="#888", lw=0.8)
    axes[1].set_ylabel(f"Margin (+{names[TEAM_A]})")
    axes[1].set_xlabel("Video time (s)")
    axes[1].set_title(f"Lead changes: {flow['lead_changes']}   Times tied: {flow['times_tied']}")
    for p in flow["points_by_period"]:
        if flow["periods_supplied"]:
            for ax in axes:
                ax.axvline(p["start"], color="#aaa", ls=":", lw=0.8)
    return _save(fig, path)


def team_dashboard(path: Path, stats, names, colors) -> str:
    keys = [("points", "Points"), ("fga", "FGA"), ("fgm", "FGM"), ("three_pa", "3PA"), ("three_pm", "3PM"),
            ("paint_points", "Paint pts"), ("second_chance_points", "2nd-chance pts"), ("oreb", "OREB"),
            ("dreb", "DREB"), ("corner_three_attempts", "Corner 3PA")]
    A, B = stats["teams"][TEAM_A], stats["teams"][TEAM_B]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw={"width_ratios": [3, 2]})
    y = np.arange(len(keys))
    axes[0].barh(y - 0.2, [A[k] for k, _ in keys], 0.4, color=colors[TEAM_A], label=names[TEAM_A])
    axes[0].barh(y + 0.2, [B[k] for k, _ in keys], 0.4, color=colors[TEAM_B], label=names[TEAM_B])
    axes[0].set_yticks(y, [lab for _, lab in keys])
    axes[0].invert_yaxis()
    axes[0].legend()
    axes[0].set_title("Team comparison (counts)")
    pk = [("fg_pct", "FG%"), ("three_pct", "3P%"), ("oreb_pct", "OREB%"), ("dreb_pct", "DREB%"), ("possession_share_pct", "Possession %")]
    y2 = np.arange(len(pk))
    va = [A[k] or 0 for k, _ in pk]
    vb = [B[k] or 0 for k, _ in pk]
    axes[1].barh(y2 - 0.2, va, 0.4, color=colors[TEAM_A])
    axes[1].barh(y2 + 0.2, vb, 0.4, color=colors[TEAM_B])
    for yy, (k, _) in zip(y2, pk):
        for off, T in ((-0.2, A), (0.2, B)):
            axes[1].text((T[k] or 0) + 1, yy + off, "n/a" if T[k] is None else f"{T[k]:.0f}", va="center", fontsize=8)
    axes[1].set_yticks(y2, [lab for _, lab in pk])
    axes[1].invert_yaxis()
    axes[1].set_xlim(0, 110)
    axes[1].set_title("Percentages")
    return _save(fig, path)


def period_chart(path: Path, flow, names, colors) -> str | None:
    per = flow["points_by_period"]
    if not per:
        return None
    fig, ax = plt.subplots(figsize=(7, 3.6))
    x = np.arange(len(per))
    ax.bar(x - 0.2, [p[TEAM_A] for p in per], 0.4, color=colors[TEAM_A], label=names[TEAM_A])
    ax.bar(x + 0.2, [p[TEAM_B] for p in per], 0.4, color=colors[TEAM_B], label=names[TEAM_B])
    for xi, p in zip(x, per):
        ax.text(xi, max(p[TEAM_A], p[TEAM_B]) + 0.3, f"{p['differential_A']:+d}", ha="center", fontsize=8)
    ax.set_xticks(x, [p["period"] for p in per])
    ax.set_ylabel("Points")
    ax.legend()
    ax.set_title("Points by period (label: differential for " + names[TEAM_A] + ")")
    return _save(fig, path)


def rebound_map(path: Path, rebounds, std, names, colors) -> str | None:
    pts = [r for r in rebounds if r.location.source == CALIBRATED and r.location.court_x is not None]
    if not pts:
        return None
    fig, ax = plt.subplots(figsize=(9, 5))
    draw_court(ax, std)
    for r in pts:
        T = r.team if r.team in (TEAM_A, TEAM_B) else None
        marker = "^" if r.kind == "offensive" else ("v" if r.kind == "defensive" else "o")
        ax.scatter(r.location.court_x, r.location.court_y, s=80, marker=marker,
                   c=colors[T] if T else "#888", edgecolors="k", zorder=3)
    ax.set_title("Rebound locations (^ offensive, v defensive)")
    return _save(fig, path)


def heatmaps(path: Path, positions, std, names, colors) -> str | None:
    if positions is None or positions.empty:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))
    for ax, T in zip(axes, (TEAM_A, TEAM_B)):
        H, xb, yb = heatmap(positions[positions["team"] == T], std)
        ax.imshow(np.log1p(H.T), origin="lower", extent=[xb[0], xb[-1], yb[0], yb[-1]], cmap="magma", alpha=0.85)
        draw_court(ax, std, color="#ddd")
        ax.set_title(f"{names[T]}: player-location heatmap")
    return _save(fig, path)


def trajectories(path: Path, positions, std, names, colors, top: int = 6) -> str | None:
    if positions is None or positions.empty:
        return None
    fig, ax = plt.subplots(figsize=(10, 5.4))
    draw_court(ax, std)
    longest = positions.groupby("track_id").size().sort_values(ascending=False).index[:top]
    for tid in longest:
        g = positions[positions["track_id"] == tid].sort_values("frame")
        T = g["team"].iloc[0]
        ax.plot(g["cx"].rolling(9, center=True, min_periods=1).median(), g["cy"].rolling(9, center=True, min_periods=1).median(),
                lw=1.2, color=colors.get(T, "#777"), alpha=0.8)
        ax.text(g["cx"].iloc[-1], g["cy"].iloc[-1], f"P{tid}", fontsize=7)
    ax.set_title(f"Movement of the {len(longest)} longest-tracked players")
    return _save(fig, path)


def shot_paths(path: Path, shots, analyzer_rel, fps: float, max_shots: int = 12) -> str | None:
    """Rim-relative ball paths around each attempt: the evidence behind make/miss."""
    counted = [s for s in shots if s.counted][:max_shots]
    if not counted:
        return None
    n = len(counted)
    cols = min(4, n)
    rows = math.ceil(n / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.2 * rows), squeeze=False)
    for ax, s in zip(axes.ravel(), counted):
        pts = []
        for f in range(s.rim_frame - int(1.2 * fps), s.rim_frame + int(1.2 * fps)):
            r = analyzer_rel(s.hoop_id, f)
            if r is not None and abs(r[0]) < 6 and -6 < r[1] < 8:
                pts.append((f, r[0], r[1], r[2]))
        theta = np.linspace(0, 2 * np.pi, 40)
        ax.plot(0.5 * np.cos(theta), 0.12 * np.sin(theta), color="orange", lw=2)
        ax.plot([-0.4, -0.28, 0.28, 0.4], [0, 0.95, 0.95, 0], color="#bbb", lw=1)
        for f, u, v, st in pts:
            col = "tab:blue" if f <= s.rim_frame else "tab:red"
            ax.scatter(u, v, s=10, c=col, marker="o" if st == DETECTED else "x", alpha=0.8)
        ax.invert_yaxis()
        ax.set_xlim(-4, 4)
        ax.set_ylim(6, -5)
        ax.set_title(f"#{s.shot_id} {s.outcome} ({s.outcome_confidence:.2f})", fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    fig.suptitle("Ball path relative to the rim (blue before / red after the rim moment; x = interpolated)", fontsize=10)
    return _save(fig, path)


def make_charts(out_dir: Path, cfg, info, r: dict) -> dict[str, str]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stats = r["stats"]
    names = stats["team_names"]
    colors = team_colors(stats)
    std = r["std"]
    shots, rebounds = r["shots"], r["rebounds"]
    flow = stats["game_flow"]
    fi = r["fi"]
    charts = {}

    def add(name, fn, *args):
        try:
            res = fn(out_dir / f"{name}.png", *args)
            if res:
                charts[name] = res
        except Exception as exc:  # a failing chart must not fail the analysis
            log.warning("Chart %s failed: %s", name, exc)

    add("shot_chart", shot_chart, shots, std, names, colors)
    add("shot_distance", distance_chart, shots, names, colors)
    add("zones", zone_chart, stats, names, colors)
    add("scoring_timeline", scoring_timeline, flow, names, colors, info.time_of(info.start_frame), fi.time(fi.last))
    add("team_dashboard", team_dashboard, stats, names, colors)
    add("periods", period_chart, flow, names, colors)
    add("rebounds", rebound_map, rebounds, std, names, colors)
    add("heatmaps", heatmaps, r.get("court_positions"), std, names, colors)
    add("trajectories", trajectories, r.get("court_positions"), std, names, colors)
    if r.get("rel_fn") is not None:
        add("shot_paths", shot_paths, shots, r["rel_fn"], info.fps)
    return charts
