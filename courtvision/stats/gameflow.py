"""Score progression and game-flow metrics from confirmed scoring events."""

from __future__ import annotations

from courtvision.entities import MADE, TEAM_A, TEAM_B


def scoring_events(shots) -> list[dict]:
    events = []
    for s in sorted(shots, key=lambda s: s.rim_time):
        if s.counted and s.outcome == MADE and s.shooter_team in (TEAM_A, TEAM_B) and s.points > 0:
            events.append({"time": s.rim_time, "team": s.shooter_team, "points": s.points, "shot_id": s.shot_id,
                           "value_source": s.value_source, "period": s.period})
    return events


def score_timeline(events: list[dict], initial: dict[str, int]) -> list[dict]:
    a, b = int(initial.get(TEAM_A, 0)), int(initial.get(TEAM_B, 0))
    out = []
    for e in events:
        if e["team"] == TEAM_A:
            a += e["points"]
        else:
            b += e["points"]
        out.append({**e, "score_A": a, "score_B": b, "margin": a - b,
                    "leader": TEAM_A if a > b else (TEAM_B if b > a else "tied")})
    return out


def game_flow(events: list[dict], initial: dict[str, int], start_time: float, end_time: float,
              periods: list[dict], min_run: int) -> dict:
    timeline = score_timeline(events, initial)
    a0, b0 = int(initial.get(TEAM_A, 0)), int(initial.get(TEAM_B, 0))
    lead_changes = 0
    times_tied = 0
    last_leader = TEAM_A if a0 > b0 else (TEAM_B if b0 > a0 else None)
    largest = {TEAM_A: {"lead": 0, "time": None}, TEAM_B: {"lead": 0, "time": None}}
    for t in timeline:
        if t["leader"] == "tied":
            times_tied += 1
        else:
            if last_leader is not None and t["leader"] != last_leader:
                lead_changes += 1
            last_leader = t["leader"]
        if t["margin"] > largest[TEAM_A]["lead"]:
            largest[TEAM_A] = {"lead": t["margin"], "time": t["time"]}
        if -t["margin"] > largest[TEAM_B]["lead"]:
            largest[TEAM_B] = {"lead": -t["margin"], "time": t["time"]}

    # Time leading / trailing / tied (video seconds between scoring events).
    state_time = {TEAM_A: 0.0, TEAM_B: 0.0, "tied": 0.0}
    cur = TEAM_A if a0 > b0 else (TEAM_B if b0 > a0 else "tied")
    prev_t = start_time
    for t in timeline:
        state_time[cur] += max(0.0, t["time"] - prev_t)
        cur, prev_t = t["leader"], t["time"]
    state_time[cur] += max(0.0, end_time - prev_t)
    time_leading = {
        TEAM_A: {"leading_s": round(state_time[TEAM_A], 1), "trailing_s": round(state_time[TEAM_B], 1), "tied_s": round(state_time["tied"], 1)},
        TEAM_B: {"leading_s": round(state_time[TEAM_B], 1), "trailing_s": round(state_time[TEAM_A], 1), "tied_s": round(state_time["tied"], 1)},
    }

    # Scoring runs: consecutive points by one team without the opponent scoring.
    runs = []
    cur_run = None
    for e in events:
        if cur_run and cur_run["team"] == e["team"]:
            cur_run["points"] += e["points"]
            cur_run["end_time"] = e["time"]
            cur_run["events"] += 1
        else:
            if cur_run:
                runs.append(cur_run)
            cur_run = {"team": e["team"], "points": e["points"], "start_time": e["time"], "end_time": e["time"], "events": 1}
    if cur_run:
        runs.append(cur_run)
    notable = [r for r in runs if r["points"] >= min_run]
    best_run = {T: max((r for r in runs if r["team"] == T), key=lambda r: r["points"], default=None) for T in (TEAM_A, TEAM_B)}

    # Points by period and differential.
    if periods:
        plist = [{"name": p["name"], "start": float(p["start"]), "end": float(p["end"])} for p in periods]
    else:
        plist = [{"name": "Full video", "start": start_time, "end": end_time}]
    by_period = []
    for p in plist:
        pa = sum(e["points"] for e in events if e["team"] == TEAM_A and p["start"] <= e["time"] < p["end"])
        pb = sum(e["points"] for e in events if e["team"] == TEAM_B and p["start"] <= e["time"] < p["end"])
        by_period.append({"period": p["name"], "start": p["start"], "end": p["end"], TEAM_A: pa, TEAM_B: pb, "differential_A": pa - pb})

    final = {TEAM_A: (timeline[-1]["score_A"] if timeline else a0), TEAM_B: (timeline[-1]["score_B"] if timeline else b0)}
    return {
        "initial_score": {TEAM_A: a0, TEAM_B: b0},
        "final_score": final,
        "timeline": timeline,
        "lead_changes": lead_changes,
        "times_tied": times_tied,
        "largest_lead": largest,
        "time_leading": time_leading,
        "scoring_runs": notable,
        "largest_run": best_run,
        "points_by_period": by_period,
        "periods_supplied": bool(periods),
    }
