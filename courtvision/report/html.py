"""Self-contained HTML analytical report."""

from __future__ import annotations

import base64
import html
import json
import time
from pathlib import Path

from courtvision import __version__
from courtvision.analysis.court import ZONE_LABELS, ZONES
from courtvision.entities import TEAM_A, TEAM_B

CSS = """
body{font-family:Segoe UI,Helvetica,Arial,sans-serif;margin:0;background:#f4f5f7;color:#222}
header{background:#1b2a41;color:#fff;padding:18px 28px}
header h1{margin:0;font-size:24px} header p{margin:4px 0 0;color:#c9d3e0;font-size:13px}
main{padding:18px 28px;max-width:1280px}
section{background:#fff;border-radius:8px;padding:14px 18px;margin:14px 0;box-shadow:0 1px 3px rgba(0,0,0,.08)}
h2{font-size:18px;margin:4px 0 10px;color:#1b2a41}
table{border-collapse:collapse;font-size:13px;width:100%}
th,td{border-bottom:1px solid #e3e6ea;padding:5px 7px;text-align:right}
th:first-child,td:first-child{text-align:left}
th{background:#f0f2f5;position:sticky;top:0}
.score{display:flex;gap:28px;align-items:center;font-size:30px;font-weight:600}
.swatch{display:inline-block;width:14px;height:14px;border-radius:3px;margin-right:6px;vertical-align:middle;border:1px solid #999}
.muted{color:#6b7480;font-size:12px}
.tag{display:inline-block;padding:1px 6px;border-radius:9px;font-size:11px;color:#fff}
.made{background:#2e9d4b}.missed{background:#c9372c}.unknown{background:#e09b1a}
.confirmed{background:#2b6cb0}.probable{background:#7a8ea8}.candidate{background:#aaa}
.warn li{margin:4px 0}
img{max-width:100%;border:1px solid #e3e6ea;border-radius:6px;margin:6px 0}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:12px}
.kv td{text-align:left}
"""


def _img(path: str | None) -> str:
    if not path or not Path(path).exists():
        return ""
    data = base64.b64encode(Path(path).read_bytes()).decode()
    return f'<img src="data:image/png;base64,{data}" alt="{html.escape(Path(path).stem)}">'


def _fmt(v, nd=1):
    if v is None:
        return "n/a"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return html.escape(str(v))


def _swatch(bgr) -> str:
    if not bgr:
        return ""
    b, g, r = bgr
    return f'<span class="swatch" style="background:#{r:02x}{g:02x}{b:02x}"></span>'


def _table(headers: list[str], rows: list[list]) -> str:
    h = "".join(f"<th>{html.escape(x)}</th>" for x in headers)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>" for row in rows)
    return f"<table><thead><tr>{h}</tr></thead><tbody>{body}</tbody></table>"


def build_report(out_dir: Path, cfg, info, r: dict, manifest: dict) -> Path:
    out_dir = Path(out_dir)
    stats = r["stats"]
    names = stats["team_names"]
    T = stats["teams"]
    flow = stats["game_flow"]
    charts = {p.stem: str(p) for p in (out_dir / "charts").glob("*.png")} if (out_dir / "charts").exists() else {}
    det_summary = manifest.get("detect", {}).get("summary", {})
    models = det_summary.get("models", {})
    parts = []

    final = flow["final_score"]
    parts.append(f"""<section><h2>Video-derived score</h2>
<div class="score"><div>{_swatch(T[TEAM_A].get('jersey_bgr'))}{html.escape(names[TEAM_A])} {final[TEAM_A]}</div>
<div>-</div><div>{final[TEAM_B]} {_swatch(T[TEAM_B].get('jersey_bgr'))}{html.escape(names[TEAM_B])}</div></div>
<p class="muted">Field goals detected in the footage only (no free throws). Initial score {flow['initial_score'][TEAM_A]}-{flow['initial_score'][TEAM_B]}.
Lead changes: {flow['lead_changes']} &middot; times tied: {flow['times_tied']} &middot;
largest lead {html.escape(names[TEAM_A])}: {flow['largest_lead'][TEAM_A]['lead']} &middot; {html.escape(names[TEAM_B])}: {flow['largest_lead'][TEAM_B]['lead']}</p></section>""")

    rows_def = [("Points", "points"), ("FGM / FGA", None), ("FG%", "fg_pct"), ("Outcome unknown", "fg_outcome_unknown"),
                ("2PM / 2PA", None), ("3PM / 3PA", None), ("3P%", "three_pct"), ("Paint points", "paint_points"),
                ("Mid-range points", "mid_range_points"), ("Three-point points", "three_point_points"),
                ("Corner 3PM / 3PA", None), ("Second-chance points", "second_chance_points"),
                ("Offensive rebounds", "oreb"), ("Defensive rebounds", "dreb"), ("OREB%", "oreb_pct"),
                ("DREB%", "dreb_pct"), ("Possession share %", "possession_share_pct")]
    trs = []
    for label, key in rows_def:
        vals = []
        for X in (TEAM_A, TEAM_B):
            t = T[X]
            if label == "FGM / FGA":
                vals.append(f"{t['fgm']} / {t['fga']}")
            elif label == "2PM / 2PA":
                vals.append(f"{t['two_pm']} / {t['two_pa']}")
            elif label == "3PM / 3PA":
                vals.append(f"{t['three_pm']} / {t['three_pa']}")
            elif label == "Corner 3PM / 3PA":
                vals.append(f"{t['corner_three_made']} / {t['corner_three_attempts']}")
            else:
                vals.append(_fmt(t.get(key)))
        trs.append([html.escape(label)] + vals)
    parts.append("<section><h2>Team statistics</h2>" + _table(["", names[TEAM_A], names[TEAM_B]], trs)
                 + "<p class='muted'>FG% = made / (made + missed); attempts whose outcome could not be determined are excluded.</p></section>")

    zrows = []
    for z in ZONES:
        row = [ZONE_LABELS[z]]
        for X in (TEAM_A, TEAM_B):
            d = T[X]["zones"][z]
            share = T[X]["shot_distribution_pct"].get(z) if T[X]["shot_distribution_pct"] else None
            row += [f"{d['made']}/{d['attempts']}", _fmt(d["fg_pct"]), str(d["points"]), _fmt(share)]
        zrows.append(row)
    src = {X: T[X]["location_source"] for X in (TEAM_A, TEAM_B)}
    parts.append("<section><h2>Shooting by court zone</h2>" + _table(
        ["Zone", f"{names[TEAM_A]} FGM/FGA", "FG%", "Pts", "% of shots", f"{names[TEAM_B]} FGM/FGA", "FG%", "Pts", "% of shots"], zrows)
        + f"<p class='muted'>Location sources: {html.escape(json.dumps(src))}. 'calibrated' = court homography; "
          "'estimated' = rough hoop-size estimate; 'unavailable' = no location.</p>"
        + _img(charts.get("shot_chart")) + _img(charts.get("zones")) + _img(charts.get("shot_distance")) + "</section>")

    parts.append("<section><h2>Game flow</h2>" + _img(charts.get("scoring_timeline")) + _img(charts.get("periods")))
    tl = flow["time_leading"]
    parts.append(_table(["", "Leading (s)", "Trailing (s)", "Tied (s)", "Largest lead", "Largest run"], [
        [html.escape(names[X]), _fmt(tl[X]["leading_s"]), _fmt(tl[X]["trailing_s"]), _fmt(tl[X]["tied_s"]),
         str(flow["largest_lead"][X]["lead"]),
         (f"{flow['largest_run'][X]['points']}-0 ({flow['largest_run'][X]['start_time']:.0f}s-{flow['largest_run'][X]['end_time']:.0f}s)"
          if flow["largest_run"][X] else "n/a")] for X in (TEAM_A, TEAM_B)]))
    if flow["scoring_runs"]:
        parts.append("<p>Scoring runs of at least " + str(cfg.game.min_run_points) + " unanswered points: " + ", ".join(
            f"{html.escape(names[x['team']])} {x['points']}-0 ({x['start_time']:.0f}s-{x['end_time']:.0f}s)" for x in flow["scoring_runs"]) + "</p>")
    parts.append(_table(["Period", names[TEAM_A], names[TEAM_B], f"Differential ({names[TEAM_A]})"],
                        [[html.escape(p["period"]), str(p[TEAM_A]), str(p[TEAM_B]), f"{p['differential_A']:+d}"] for p in flow["points_by_period"]]))
    parts.append("</section>")

    srows = []
    for s in r["shots"]:
        who = f"P{s.shooter_track}" if s.shooter_track is not None else "-"
        team = names.get(s.shooter_team, "-") if s.shooter_team else "-"
        srows.append([str(s.shot_id), f"{s.rim_time:.2f}", f'<span class="tag {s.status}">{s.status}</span>',
                      html.escape(team) + (" (inferred)" if s.team_source == "inferred" else ""), who,
                      f'<span class="tag {s.outcome}">{s.outcome}</span> {s.outcome_confidence:.2f}',
                      html.escape(ZONE_LABELS.get(s.location.zone, "-") if s.location.zone else "-") + f" <span class='muted'>({s.location.source})</span>",
                      _fmt(s.location.distance_m), str(s.value or "-"), str(s.points), "yes" if s.second_chance else "",
                      html.escape(s.outcome_reason)])
    parts.append("<section><h2>Shot log</h2>" + _table(
        ["#", "Time (s)", "Status", "Team", "Shooter", "Outcome", "Zone", "Dist (m)", "Value", "Pts", "2nd chance", "Evidence"], srows)
        + "<p class='muted'>Only 'confirmed' and 'probable' attempts are counted. Shooter IDs are tracking identities.</p>"
        + _img(charts.get("shot_paths")) + "</section>")

    rrows = [[str(x.rebound_id), f"{x.time:.2f}", str(x.shot_id), html.escape(names.get(x.team, "-") if x.team else "-"),
              f"P{x.player_track}" if x.player_track is not None else "-", x.kind, f"{x.confidence:.2f}",
              html.escape(ZONE_LABELS.get(x.location.zone, "-") if x.location.zone else "-"), _fmt(x.location.distance_m),
              html.escape(x.evidence.get("how", ""))] for x in r["rebounds"]]
    parts.append("<section><h2>Rebounds</h2>" + (_table(["#", "Time (s)", "Shot", "Team", "Player", "Type", "Conf", "Zone", "Dist to rim (m)", "How"], rrows)
                                                if rrows else "<p>No rebounds were attributed.</p>")
                 + _img(charts.get("rebounds")) + "</section>")

    prow = []
    for p in stats["players"]:
        if p["team"] not in (TEAM_A, TEAM_B) or (p["fga"] == 0 and p["reb"] == 0 and p["touches"] == 0):
            continue
        prow.append([p["player"], html.escape(names.get(p["team"], p["team"])), f"{p['fgm']}/{p['fga']}", _fmt(p["fg_pct"]),
                     str(p["points"]), f"{p['three_pm']}/{p['three_pa']}", str(p["oreb"]), str(p["dreb"]), str(p["touches"]),
                     _fmt(p["possession_s"]), _fmt(p.get("distance_m")), _fmt(p.get("avg_speed_ms"), 2), _fmt(p.get("max_speed_ms"), 2)])
    parts.append("<section><h2>Players (tracking identities)</h2>" + (_table(
        ["Player", "Team", "FGM/FGA", "FG%", "Pts", "3PM/3PA", "OREB", "DREB", "Touches", "Ball time (s)", "Distance (m)", "Avg speed (m/s)", "Max speed (m/s)"], prow)
        if prow else "<p>No player was involved in a detected event.</p>")
        + "<p class='muted'>Distance and speed need court calibration. Full per-track table: player_stats.csv.</p>"
        + _img(charts.get("heatmaps")) + _img(charts.get("trajectories")) + "</section>")

    parts.append("<section><h2>Team comparison</h2>" + _img(charts.get("team_dashboard")) + "</section>")

    q = stats["data_quality"]
    ball_q = q.get("ball") or {}
    trk = manifest.get("detect", {}).get("summary", {})
    kv = [
        ("Frames analysed", trk.get("frames_processed")), ("Processing speed (fps)", trk.get("processing_fps")),
        ("Scenes (camera cuts + 1)", trk.get("scenes")), ("Camera registration rate", _fmt(trk.get("registration_rate"), 3)),
        ("Ball visible (detected) in frames", f"{ball_q.get('detected_frames', 'n/a')} ({_fmt((ball_q.get('detected_coverage') or 0) * 100)}%)"),
        ("Ball gap frames filled (flagged interpolated)", ball_q.get("interpolated_frames")),
        ("Static clutter suppressed", ball_q.get("static_suppressed")),
        ("Player tracks", q["player_tracks"]), ("Shot attempts counted", q["shots_counted"]),
        ("Shot candidates not counted", q["shot_candidates_not_counted"]), ("Attempts with unknown outcome", q["outcome_unknown"]),
        ("Rebounds attributed / unresolved", f"{q['rebounds']} / {q['rebounds_unresolved']}"),
        ("Court calibration", "yes" if q["court_calibrated"] else "no"),
    ]
    parts.append("<section><h2>Data quality</h2><table class='kv'>" + "".join(
        f"<tr><td>{html.escape(k)}</td><td>{_fmt(v, 2)}</td></tr>" for k, v in kv) + "</table>"
        + "<h2>Models</h2><table class='kv'>" + "".join(
            f"<tr><td>{html.escape(k)}</td><td>{html.escape(str(v))}</td></tr>" for k, v in models.items()) + "</table></section>")

    parts.append("<section class='warn'><h2>Caveats and limitations</h2><ul>" + "".join(
        f"<li>{html.escape(c)}</li>" for c in stats["caveats"]) + "</ul></section>")

    files = sorted(p.name for p in out_dir.iterdir() if p.is_file())
    parts.append("<section><h2>Output files</h2><p class='muted'>" + " &middot; ".join(
        f'<a href="{html.escape(f)}">{html.escape(f)}</a>' for f in files) + "</p></section>")

    head = f"""<!doctype html><html><head><meta charset="utf-8"><title>CourtVision report - {html.escape(Path(info.path).name)}</title>
<style>{CSS}</style></head><body><header><h1>CourtVision analytical report</h1>
<p>{html.escape(Path(info.path).name)} &middot; {info.width}x{info.height} @ {info.fps:.2f} fps &middot;
analysed {info.time_of(info.start_frame):.1f}s-{r['fi'].time(r['fi'].last):.1f}s &middot; CourtVision {__version__} &middot;
generated {time.strftime('%Y-%m-%d %H:%M')}</p></header><main>"""
    page = head + "".join(parts) + "</main></body></html>"
    path = out_dir / "report.html"
    path.write_text(page, encoding="utf-8")
    (out_dir / "summary.md").write_text(markdown_summary(stats, names, info), encoding="utf-8")
    return path


def markdown_summary(stats: dict, names: dict, info) -> str:
    T = stats["teams"]
    f = stats["game_flow"]
    lines = [f"# CourtVision summary: {Path(info.path).name}", "",
             f"**Video-derived score:** {names[TEAM_A]} {f['final_score'][TEAM_A]} - {f['final_score'][TEAM_B]} {names[TEAM_B]}", "",
             "| | " + names[TEAM_A] + " | " + names[TEAM_B] + " |", "|---|---:|---:|"]
    for label, key in [("Points", "points"), ("FGM", "fgm"), ("FGA", "fga"), ("FG%", "fg_pct"), ("3PM", "three_pm"),
                       ("3PA", "three_pa"), ("Paint points", "paint_points"), ("Second-chance points", "second_chance_points"),
                       ("OREB", "oreb"), ("DREB", "dreb")]:
        lines.append(f"| {label} | {_fmt(T[TEAM_A][key])} | {_fmt(T[TEAM_B][key])} |")
    lines += ["", f"Lead changes: {f['lead_changes']}, times tied: {f['times_tied']}.", "", "## Caveats", ""]
    lines += [f"- {c}" for c in stats["caveats"]]
    return "\n".join(lines) + "\n"
