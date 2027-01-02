# CourtVision 🏀
### Turning Basketball Footage into Data-Driven Game Intelligence

CourtVision takes a basketball game video and produces tracked players, ball
and hoops, detected shot attempts with make/miss decisions, rebounds and
possessions, team and player statistics, game-flow analytics, charts, an
annotated video and a self-contained HTML report.

Every number is traceable to evidence. Observations and inferences are kept
apart (`detected` vs `interpolated` ball points, `confirmed`/`probable`/
`candidate` shots, `made`/`missed`/`unknown` outcomes, `calibrated`/
`estimated` locations), and each report lists the caveats that apply to it.

---

## Quick start

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e .

courtvision doctor                                   # check dependencies and model files
courtvision analyze game.mp4 --out results/game      # full analysis
```

Open `results/game/report.html`. `python -m courtvision ...` works too.

No footage or models at hand? Render a synthetic game with ground truth and
analyse it end to end (no neural networks needed):

```bash
courtvision synth samples/demo --seconds 60 --analyze
```

### Common options

```bash
courtvision analyze game.mp4 --out results/game \
    --calibration calib.json            # court mapping: zones, shot charts, heatmaps, distances
    --team-names "A=Hazen,B=Harwood"    # A = lighter jersey colour by default
    --periods "Q1:0-720,Q2:720-1500"    # quarter boundaries in video seconds
    --initial-score 10:7                # score when the analysed window starts
    --start 470 --end 1100              # analyse a time window (seconds)
    --device cuda                       # or cpu, mps, intel:gpu (OpenVINO models)
    --stride 2                          # detect every 2nd frame (fine at 50-60 fps)
    --hoop-seed 22200:502,209,526,238   # manual hoop box if no hoop model (FRAME:x1,y1,x2,y2, rim + net; repeat per hoop)
    --clips                             # also write a short review clip per shot
    --config configs/example.yaml       # every setting (see courtvision/config.py)
```

Detection is cached in the output folder. Re-running analysis with different
settings takes seconds:

```bash
courtvision report results/game --config tuned.yaml      # re-track, re-detect events, re-render
courtvision add-detections results/game --model models/hoop.pt --labels hoop,backboard --stride 10
```

---

## What you get

| File | Contents |
|---|---|
| `report.html` | Self-contained report: score, box score, zone shooting, game flow, shot log with evidence, rebounds, players, charts, data quality, model provenance, caveats |
| `annotated.mp4` | Team-coloured player boxes with IDs, ball (solid = detected, dashed = interpolated) and trail, hoops, live video-derived scoreboard, SHOT / MADE / MISSED / REBOUND banners |
| `charts/` | Shot chart, shots by distance, zone attempts/points, scoring progression with margin and lead changes, team dashboard, points by period, rebound map, team heatmaps, player trajectories, rim-relative ball path of every attempt |
| `stats.json`, `team_stats.csv`, `player_stats.csv`, `score_timeline.csv` | All statistics |
| `shots.csv`, `rebounds.csv`, `possessions.csv`, `events.json` | Event logs with timestamps, confidence and evidence |
| `ball_track.csv`, `player_tracks.csv`, `hoop_track.csv`, `teams.json` | Per-frame tracking data |
| `detections.csv.gz`, `frames.csv.gz`, `manifest.json` | Cached detections, scene cuts and camera registration (plus `frames_raw.csv.gz`, `hoop_seed_matches.csv`, `motion_ball.csv.gz`: cached post-processing) |
| `clips/` (with `--clips`) | One annotated clip per shot attempt for human review |

---

## Statistics

| Area | Metrics | Needs |
|---|---|---|
| Shooting | FGA, FGM, FG% (made / decided), 2PA/2PM, 3PA/3PM, 3P%, attempts with unknown outcome | ball + hoop |
| Zones | Attempts, makes, FG% and points by zone (restricted area, paint, mid-range, corner three, above-the-break three, backcourt); paint points; corner-three attempts; shot distribution | court calibration (rough estimate without) |
| Rebounding | OREB, DREB, OREB%, DREB%, rebound locations, second-chance points | team colours |
| Game flow | Score progression, lead changes, times tied, largest lead per team, time leading/trailing/tied, scoring runs (>= `game.min_run_points` unanswered), points and differential by period | made shots with team |
| Possession | Ball-holder timeline, possession share, touches and ball time per player | player tracks |
| Movement | Distance covered, average and peak speed, zone occupancy, team heatmaps, trajectories | court calibration |
| Players | Per tracking identity: FGA/FGM/FG%, points, 3PA/3PM, OREB/DREB, touches, ball time, movement | player tracks |

Scores are **video-derived from field goals only**: free throws and baskets
not visible on camera are not counted. Player IDs are tracking identities,
not named players.

---

## How it works

```
video ─► detect (cached) ─► track ─► events ─► stats ─► render
          │                  │         │
          │ YOLO ball /      │ ball:   │ shots: rim approach after an arc whose apex
          │ person / hoop,   │ Viterbi │ is above the rim; release = start of the
          │ scene cuts,      │ path    │ ballistic arc; shooter = holder before it
          │ camera           │ players:│ make/miss: rim-cylinder evidence, else unknown
          │ registration,    │ ByteTrack│ rebounds: first sustained holder after a miss
          │ jersey colours   │ + CMC   │ possession, second chances
          │                  │ hoops:  │
          │                  │ cluster │
          │                  │ in ref. │
```

Key ideas (details in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)):

* **Camera registration** maps every frame of a panning/zooming camera into a
  common reference image (ORB keyframes, players and on-screen graphics
  masked). Hoops and court lines then need locating only once, and ball and
  player motion are camera-compensated. When registration is lost (a fast
  pan or zoom) and restarts, the new reference is linked back to the old
  ones by matching views of the same part of the gym, confirmed by a second
  independent frame pair so mirror-like ends of a court cannot be confused.
* **Manual hoop seeds** (for footage without a hoop model) are found again
  every 0.25 s by matching each frame directly against the seed frame, and
  each frame takes its hoop from the nearest such sighting. This stays
  accurate when the camera pans basket to basket, where long registration
  chains drift.
* **Ball tracking** picks the single most plausible ball path per scene with a
  Viterbi search over all candidates, after suppressing static clutter
  (orange logos, the rim itself). Short gaps are filled and flagged
  `interpolated`.
* **Shot geometry is rim-relative** (ball minus rim centre, in rim widths),
  so pan and zoom cancel out.
* **Unknown beats guessing**: a make or miss needs positive evidence; a
  broadcast cut right after the rim moment always yields `unknown`.

---

## Models and assets

CourtVision uses Ultralytics YOLO checkpoints and maps their class names
automatically (`ball`/`basketball`/`sports ball`, `hoop`/`rim`/`basket`,
`backboard`, `person`). `models.<role>: auto` resolves in this order:

| Role | Search order |
|---|---|
| Ball | `models/ball.pt` → `full_video_analyzer/runs/detect/ball_training/courtvision_auto_candidate_v1finetune/weights/best.pt` (best measured checkpoint, see `full_video_analyzer/audit_work/COURTVISION_AUTOMATED_FIX_REPORT.md`) → V1 → V2 → **fallback**: COCO "sports ball" with orange/shape verification |
| Hoop | `models/hoop.pt` → `full_video_analyzer/runs/detect/train-2/weights/best.pt` (3-class backboard/ball/hoop model) → none |
| Person | `models/yolo11n.pt` → `./yolo11n.pt` → auto-download of COCO YOLO11n |

`courtvision doctor` shows what was found. Without any hoop model, give one
manual seed per hoop (`--hoop-seed FRAME:x1,y1,x2,y2`, a box around rim and
net in a frame where the hoop is clearly visible); the seed is found again
across the video by image matching. A hoop model obtained later can be added
to a cached run with `courtvision add-detections`.

Experimental: `ball.motion_candidates: on` adds camera-compensated motion
candidates for a ball in flight (small compact blobs moving against the
registered background, off the players). On synthetic games they cover 93%
of flight frames, but they are slow on CPU (about 2x real time at 480p) and
did not make shots detectable on the real test clip, so they are off by
default.

**Assets that are not in this repository** (large files are git-ignored) and
were not available while building this version:

* the original footage (`basketball_partB.mp4`, `basketball.mp4`);
* the trained checkpoints above (ball AUTO/V1/V2, hoop `train-2`);
* dataset images. The Roboflow sources are listed in the `data.yaml` files
  under `full_video_analyzer/`; downloading them needs a Roboflow API key.

Put the checkpoints back in their original paths (or in `models/`) and
`auto` picks them up. The COCO fallback detects persons well but misses many
small, fast basketballs; the trained ball and hoop checkpoints matter for
shot statistics on real broadcast footage.

**Speed.** On a laptop CPU (Intel Core Ultra 5) YOLO11n at 960 px runs about
9 frames/s. Exporting to OpenVINO and running on the Intel iGPU gave 55 ms per
1280 px frame:

```bash
yolo export model=models/yolo11n.pt format=openvino imgsz=1280
courtvision analyze game.mp4 --person-model models/yolo11n_openvino_model --device intel:gpu --imgsz 1280
```

Detection checkpoints can be compared on labelled images with
`courtvision eval-detector --images ... --labels ... NAME=weights.pt` (port of
the project's `audit_work/evaluate_models.py`, now independent of image size).

---

## Court calibration

Court coordinates unlock zones, shot charts, rebound maps, heatmaps,
distances and speeds. Calibrate once per camera:

```bash
courtvision calibrate game.mp4 --frame 1200 --out calib.json --standard nfhs   # click landmarks
courtvision calibrate game.mp4 --frame 1200 --out calib.json --points pts.json --preview check.png
```

`pts.json` lists landmark/pixel pairs, e.g.
`[{"landmark": "R_lane_ft_near", "image": [612, 344]}, ...]` (names in
`courtvision/analysis/court.py::landmarks`; or give `"court": [x, y]` in
metres from centre court). Calibration views from several frames of the same
camera are pooled through the registration, which works for moderate pans
(as in the synthetic games); for a camera that turns basket to basket see
Limitations: wide pans. Standards: `nba`, `fiba`, `ncaa`, `nfhs` (US high
school). Without calibration, zones and 2/3-point values are rough estimates
from the hoop size and flagged `estimated`.

---

## Validation

### Synthetic games with exact ground truth

`courtvision synth` renders a 3-D game (panning camera, perspective court,
crowd, hoops with nets, two teams and a referee, ballistic shots, rim
bounces, rebounds, putbacks, turnovers, score overlay) and scores every
stage. These runs use the colour detector, so they validate tracking,
registration and event logic, not the neural detectors.

Four 90-second games (1280×720, 30 fps). Seed 11 was used while developing
the event logic; seeds 3, 21 and 42 were only used for evaluation.

| Metric | Seed 11 (dev) | Seed 3 | Seed 21 | Seed 42 | Unseen total |
|---|---|---|---|---|---|
| Shot attempts found / false | 10/10, 0 | 10/10, 0 | 9/9, 0 | 10/10, 0 | **29/29, 0 false** |
| Make/miss correct (decided) | 10/10 | 9/9 | 9/9 | 9/9 | **27/27** |
| Outcome `unknown` | 0 | 1 | 0 | 1 | 2/29 (7%) |
| Shooting team correct | 10/10 | 9/10 | 9/9 | 9/10 | 27/29 (93%) |
| Shooter track correct | 9/10 | 8/10 | 6/9 | 7/10 | 21/29 (72%) |
| Zone and 2/3-pt value correct | 10/10 | 9/10 | 9/9 | 9/10 | 27/29 (93%) |
| Rebounds found | 4/4 | 4/5 | 4/4 | 4/5 | 12/14 |
| Rebound offensive/defensive correct | 3/4 | 2/4 | 4/4 | 4/4 | 10/12 (83%) |
| Final score (detected vs truth) | 8–5 = 8–5 | 4–7 = 4–7 | 4–7 = 4–7 | 8–2 vs 7–4 | 2 of 3 exact |
| Ball: frames with correct detection | 89% | 92% | 94% | 90% | |
| Ball: precision of detected points | 98.7% | 98.5% | 99.4% | 95.5% | |
| Players: recall / precision / ID purity | 0.80 / 0.91 / 0.90 | 0.80 / 0.91 / 0.92 | 0.81 / 0.94 / 0.86 | 0.86 / 0.95 / 0.87 | |
| Hoops: frames located / median error | 100% / 3.7 px | 100% / 3.6 px | 100% / 3.7 px | 100% / 3.7 px | |

What the remaining errors are:

* Both `unknown` outcomes are misses where the ball bounced on the rim and
  then dropped close to the rim's centre line. From one camera that is
  indistinguishable from a roll-in, so the system declines to decide.
* Shooter/team errors come from heavy overlap: a defender standing directly
  behind the ball handler, two players side by side with the ball between
  them, and one shot whose early flight the ball tracker missed while it
  followed a static false detection above a player's head (which also put
  the shot in the wrong zone).
* Missed rebounds follow the two `unknown` outcomes (rebounds are only
  searched after confirmed misses). One rebounder was completely hidden
  behind the shooter, so the shooter was credited.
* Player tracks fragment (3–14 tracks per player over 90 s): stitching is
  deliberately conservative, so per-player statistics are per tracking
  identity.

Camera registration (seed 11, 1600 px pan): maximum reference drift 1.45 px.

Reproduce: `courtvision synth samples/synth_seed3 --seconds 90 --seed 3 --analyze`
(writes `analysis/ground_truth_scores.json`).

### Real footage

Test clip: 10.5 minutes of live play from "Boys Varsity Basketball v.
Harwood" (CC BY 4.0; 854×480, 60 fps; one gym camera that pans basket to
basket and zooms; broadcast score bug). Models: COCO YOLO11n exported to
OpenVINO (Intel iGPU, 1280 px, every 2nd frame) and two manual hoop seeds.
The project's trained ball and hoop checkpoints were not available. Truth
from the score bug: Hazen 17, Harwood 9 (12 field goals, 1 free throw).

| Component | Result on the real clip |
|---|---|
| Detection | 65 min for 37,620 frames (9.6 frames/s on a laptop CPU + Intel iGPU); 564,879 person boxes, 17,839 ball candidates |
| Camera registration | 98.3% of frames registered, no false scene cuts. The 4 references started after fast pans were joined automatically (261–810 inlier matches, confirmed by independent frame pairs) |
| Hoops | 2 seeds re-found in 1,071 and 773 of ~2,500 sampled frames; hoops located in 29,556 frames (79%; most of the rest are views without a hoop); checked visually on frames from every camera reference |
| Teams | Jersey clusters separate Hazen (light) from Harwood (dark), separation 0.58 ("reliable"). Bench players, coaches and spectators near the court are tracked too: without a court calibration there is no court mask |
| Players | 2,462 track fragments (heavy occlusion at 480p), so per-player figures would be per fragment |
| Ball | The COCO "sports ball" class finds the ball mostly in a player's hands and almost never in flight: ball path in 0.07% of frames, 50 detections near either rim in 10.5 minutes |
| Shots | **0 attempts detected** although 12 field goals were scored. The report, CLI and annotated video say prominently that the ball was detected in only 0.1% of frames and that zero does not mean no shots, instead of presenting a 0–0 game |

So on this footage, registration, hoop localisation, player tracking and
team separation work. Shot, outcome, rebound and scoring statistics need a
ball detector that sees the ball in flight at this resolution: the
project's trained checkpoint (see Models and assets), a model trained on
similar footage, or higher-resolution video. Run time on cached detections:
3 min tracking (plus one-off 2.3 min hoop-seed matching and 1 min reference
linking), 13 s events, 4.5 min annotated video.

The run configuration (models and hoop seeds) is in `samples/harwood.yaml`
and the score-bug truth in `samples/harwood_score_truth.json`; the video
itself is not included.

### Tests

```bash
python -m pytest -m "not slow"     # unit tests (about 20 s)
python -m pytest -m slow           # end-to-end: render, analyse and score a synthetic game (about 2 min)
ruff check courtvision tests       # lint (rules in pyproject.toml)
```

---

## Limitations

* **Detectors are the ceiling.** Shot, outcome and rebound statistics need
  the ball near the rim and the hoop location. The COCO ball fallback finds
  a held ball but almost never a ball in flight in 480p broadcast footage:
  on the real test clip it led to zero detected attempts (flagged as such).
  Use the project's trained ball checkpoint (or retrain on the cleaned
  dataset in `full_video_analyzer/ball_training/`). Without a hoop model,
  hoops need a manual seed.
* **Off-court people.** Without a court calibration there is no court mask,
  so bench players, coaches and nearby spectators are tracked as well; they
  join a team when their clothing resembles that team's jersey colour,
  otherwise the "other" cluster.
* **Single view.** Make/miss is judged in 2-D; a ball passing just in front of
  or behind the rim can be ambiguous. Ambiguity yields `unknown`.
* **Replays** in broadcast footage are not detected and could be counted
  again; analyse live segments or cut replays out.
* **Identity.** Player IDs fragment after occlusions (stitching is
  conservative); jersey numbers are not read.
* **Free throws, fouls, assists, turnovers, steals and blocks** are not
  detected.
* **Game clock** is not read; times are video time and periods must be
  supplied.
* **Court-space metrics** (zones, heatmaps, distance, speed) need a
  calibration. Very large zoom changes or fast blurry pans can break
  registration for a few frames (frames are then marked unregistered).
* **Wide pans.** A single planar reference image is ill-conditioned for a
  camera that turns basket to basket from mid-court: far from the
  calibration view, mapped court positions drift. Hoops are protected (they
  are re-found locally from the seeds), but a court calibration is reliable
  only near the views it was made on; check `--preview` images from both
  ends. A rotation-based (spherical) registration would remove this
  limitation.

---

## Project layout

```
courtvision/              the application
  cli.py, pipeline.py     entry point and stage orchestration (with caching)
  config.py               every tunable parameter (YAML/JSON overridable)
  detection/              YOLO backend, verification features, motion candidates, storage, synthetic colour detector
  tracking/               ball (Viterbi), players (ByteTrack + CMC), hoops (registration clusters, seed matching)
  analysis/               scenes, camera registration, court, teams, shots, possession
  stats/                  team/player statistics, game flow, movement
  viz/, report/           charts, annotated video, HTML report
  synthetic/              synthetic game renderer and ground-truth scoring
  calibrate.py, evaluation.py
configs/example.yaml      documented configuration
docs/ARCHITECTURE.md      technical design
docs/ORIGINAL_VISION.md   the original project description
tests/                    unit and end-to-end tests
full_video_analyzer/, *.py at the root
                          earlier experiments, kept unchanged for provenance
```

How the earlier experiments map into the application:

| Legacy script | Now |
|---|---|
| `detection_partB.py` (YOLO-first ball detection, orange/shape verification) | `detection/verification.py`, ball candidate scoring |
| `tracking_partB_*.py`, `full_tracking.py` (greedy real-only ball tracks) | `tracking/ball.py` (global Viterbi path, flagged gap filling) |
| `full_player_tracking.py` (YOLO + ByteTrack) | `tracking/players.py` (ByteTrack-style + camera compensation, offline on cached detections) |
| `hoop_detection.py` (backboard/hoop pairing, temporal tracker) | `tracking/hoop.py` (pairing weight + registration clustering + temporal fallback) |
| `shot_candidate_engine_v1.py` (V4 apex shape), `shot_release_engine_v1.py` | `analysis/shots.py` (apex above rim, ballistic release, shooter vote) |
| `make_miss_partB_v2.py` (rim cylinder, scene cut, conservative UNKNOWN) | `analysis/shots.py::classify_outcome` |
| `audit_work/evaluate_models.py` | `courtvision eval-detector` |
| `trajectory.py` (single hard-coded shot) | superseded |

---

## Original vision

The original project description is kept unchanged in
[docs/ORIGINAL_VISION.md](docs/ORIGINAL_VISION.md). In short:

CourtVision set out to watch basketball footage and understand it: detect
the ball, players and hoop; track them over time; reconstruct ball
trajectories; recognise shots and decide makes and misses; turn events into
team and player statistics (field goals, rebounds, zones, scoring
progression, lead changes, shooting efficiency, involvement, movement); and
present them as shot charts, timelines, dashboards, tracking visualisations,
annotated footage and reports. Metrics that cannot be extracted reliably
should be flagged as estimates or left unavailable.

The application above implements that pipeline end to end. Its accuracy on
a given video is bounded by the detection models supplied; the report states
which parts of each analysis are confirmed, estimated or unavailable.

**From watching the game to understanding the game.**

---

Validation footage credit: "Boys Varsity Basketball v. Harwood - January 22,
2026", Hardwick Community Television (HCTV), CC BY 4.0, via Wikimedia
Commons. Used locally for testing only; not redistributed.
