# CourtVision technical design

This document explains how each stage works, why it was designed that way,
and which legacy experiment it builds on. For installation and usage see the
[README](../README.md).

## Pipeline

```
video ──► detect ──► track ──► events ──► stats ──► render
          (cached)
```

| Stage | Module(s) | Inputs → outputs |
|---|---|---|
| detect | `detection/runner.py`, `detection/yolo.py`, `analysis/scenes.py`, `analysis/camera.py` | video → `detections.csv.gz`, `frames.csv.gz` (scene id, cut scores, frame→reference homography), `person_features.npz` (jersey colours) |
| track | `tracking/ball.py`, `tracking/players.py`, `tracking/hoop.py`, `analysis/teams.py` | detections → `ball_track.csv`, `player_tracks.csv`, `hoop_track.csv`, `teams.json`, `team_samples.csv` |
| events | `analysis/shots.py`, `analysis/possession.py`, `analysis/court.py` | tracks → `shots.csv`, `rebounds.csv`, `possessions.csv`, `ball_holders.csv`, `events.json` |
| stats | `stats/compute.py`, `stats/gameflow.py`, `stats/movement.py` | events → `stats.json`, `team_stats.csv`, `player_stats.csv`, `score_timeline.csv` |
| render | `viz/charts.py`, `viz/annotate.py`, `report/html.py` | everything → `charts/*.png`, `annotated.mp4`, `clips/`, `report.html`, `summary.md` |

Detection is the only expensive stage. `manifest.json` stores a fingerprint of
the video and a hash of the detection-relevant configuration (`models`,
`detection`, `scene`, `camera`, time window); later runs reuse the cache, so
every other parameter can be tuned and re-run in seconds
(`courtvision report <results>`). `courtvision add-detections` appends an
extra model's detections (e.g. a hoop model obtained later) to a cached run.

## Evidence vocabulary

All outputs distinguish observation from inference:

* Ball points: `detected` (a detector observation on the chosen ball path) or
  `interpolated` (a gap of at most `ball.interp_max_gap_s` filled between
  detections; drawn dashed, never the primary make/miss evidence).
* Shots: `confirmed`, `probable` (both counted) or `candidate` (not counted).
* Outcomes: `made`, `missed` or `unknown` with a confidence and a plain-text
  reason; `unknown` is the default whenever positive evidence is missing.
* Attribution: `observed`, `inferred` or `unknown`; locations: `calibrated`,
  `estimated` or `unavailable`.
* `stats.caveats` lists, for every run, which numbers rest on assumptions.
  Data-quality failures come first and in capitals: no hoop located, or the
  ball detected in under 10% of frames ("zero does not mean no shots"); the
  CLI repeats them as warnings.

This keeps the strict "real observations only" spirit of the legacy
evidence contracts (`make_miss_partB_v2.py` and friends) while allowing
short, explicitly flagged gap filling.

## Detection

* `UltralyticsBackend` loads the configured checkpoints and maps their class
  names to canonical labels (`ball`, `person`, `hoop`, `backboard`) by name, so
  the project's custom ball model, the three-class backboard/ball/hoop model,
  COCO models (`person`, `sports ball`) and open-vocabulary YOLOE/YOLO-World
  models (text prompts) all work unchanged. Any Ultralytics-loadable format
  is accepted, including OpenVINO exports (`device: intel:gpu`).
* Ball candidates keep the legacy verification evidence from
  `detection_partB.py` (orange support, shape circularity) plus a scale
  prior: a basketball's radius is ~6% of a nearby player's box height.
* Jersey descriptors: a 28-bin torso histogram (brightness bins for
  black/white kit, hue x saturation bins for colours).

## Camera registration (`analysis/camera.py`)

Gym and broadcast cameras mostly rotate/zoom about a fixed point, so frames
are related by homographies. Each frame's ORB features (players and static
broadcast graphics masked out) are matched against the camera's *active
keyframe*, so error accumulates once per keyframe hop rather than per frame
(on a 1,600 px test pan: 1.5 px maximum error versus 18.5 px for
frame-to-frame chaining). New keyframes are created when the view moves away,
existing ones are re-used when the camera returns, and after a scene cut the
frame is relocalised against all keyframes or starts a new reference. A
flagged scene cut is overruled when the frame still registers strongly to the
previous one (fast pans, flashes).

Static overlays are found by **corner persistence** across sampled frames:
corners of scene content move with the camera, whereas straight scene edges
can look static along the direction of a pan.

Registration gives every frame a homography `H_t` into its camera's
reference image, so static objects need locating only once.

**Reference linking** (post-processing, cached; `frames_raw.csv.gz` keeps the
unlinked result). When tracking is lost for more than ~0.5 s (fast pan or
zoom) a new reference starts. Afterwards, frames sampled from each sizeable
reference are matched against frames of the others; a link `H_BA` follows
from the matched pair and the two frames' own homographies. A link is kept
only if a second frame pair with *both* frames different gives the same
mapping (within 3% of the frame width) and the inliers span a real part of
the view (not one repeated logo or banner). References are joined to the
largest one along the strongest links. On the real test clip all four
references were joined.

**Limitation: wide pans.** A planar reference is ill-conditioned when the
camera turns far from the reference view (basket to basket from mid-court):
composed homographies acquire large perspective terms and positions far
from where something was observed drift (hundreds to thousands of pixels on
the real clip). Short-range mappings between nearby frames stay accurate.
Hoop seeds therefore use local matching (below); a court calibration is only
reliable near its calibration views. A rotation-based registration (camera
orientation and focal length per frame, with a central virtual reference)
would remove this limitation.

## Motion candidates for the ball (`detection/motion.py`, experimental)

Optional (`ball.motion_candidates: on`), cached post-processing. For each
registered frame the previous and next frames (±0.05 s) are warped onto it;
a pixel is moving if it differs from *both* (no ghost at the old position).
The threshold rises with the edge strength of the warped background, since
misregistration makes static edges differ by about gradient × misalignment.
Compact blobs of ball size, off the players and outside on-screen graphics,
become `ball` candidates with source `motion`; the tracker normalises
confidence per source. On synthetic games they cover 93% of flight frames
(about 1.7 candidates per frame), but on the real 480p clip they produced
only ~150 candidates near either rim in 10 minutes, so they are off by
default.

## Ball tracking (`tracking/ball.py`)

1. Score candidates: confidence normalised per video and per source (90th
   percentile), verification evidence and the scale prior.
2. Suppress clutter: (a) a reference-space location occupied in at least 30%
   of the frames in which it is visible, over at least 3 s; (b) any candidate
   that is motionless (camera-compensated) and untouched by a player for
   0.4 s. A live ball is never motionless and untouched for that long; a rim
   edge, logo or light reflection is.
3. Viterbi over all candidates of a scene: edges between candidates up to
   `max_gap_s` apart are allowed when consistent with a constant-velocity
   prediction carried along the best path (in reference coordinates, i.e.
   camera-compensated); restart edges with a penalty allow re-acquisition.
   Each point contributes `score - chain_min_score`, so weak candidates only
   survive when they continue a strong path. This replaced a greedy
   tracklet-chaining design that committed to clutter: frames with a correct
   detected ball on the synthetic benchmark rose from 60% to 86%, then to 89%
   with clutter rule 2b.
4. Gaps inside continuous segments are filled with a quadratic-in-time fit
   (ballistic) when it explains the neighbouring points, else linearly.

## Player tracking and teams

* `PlayerTracker`: ByteTrack-style two-stage association (high- then
  low-confidence detections by IoU, Hungarian assignment), a Kalman filter on
  (cx, cy, aspect, height), and camera-motion compensation of predicted boxes
  from the registration homographies. Only matched frames are output.
* Teams: weighted k-means (k=3) on Hellinger-transformed jersey histograms;
  the two clusters covering most track-time are the teams, the rest are
  referees/others. Each jersey sample is weighted by torso visibility,
  `(1 - occlusion)^2`, where occlusion is the share of its torso region
  covered by a box standing in front (feet lower): a partly hidden player's
  crop may show the occluder's jersey, but boxes are wider than bodies, so
  occluded samples count less instead of being dropped. Each track is
  labelled by its own weighted sample majority (below 60% agreement →
  `unknown`). `TeamResolver` answers "which team was this track at this
  moment" from weighted jersey samples near that time, which is robust to
  identity switches inside a track.
* Conservative stitching joins fragments of the same team when the end of
  one fragment can physically reach the start of the next (body heights per
  second, velocity extrapolation, size consistency) and no rival fragment is
  comparably plausible.

## Hoops (`tracking/hoop.py`)

With registration, every hoop detection is mapped into reference
coordinates as points (rim centre, rim ends, box corners) and clustered;
clusters with enough support are projected back into every frame.
Detections only confirm presence (`detected` vs `projected`), so rim geometry
is stable frame to frame even with a sparse or intermittent detector.
Backboard/hoop pairing (ported from `full_video_analyzer/hoop_detection.py`)
adds weight to hoops below a detected backboard. Without registration, a
confirmed per-frame track bridges short gaps.

**Manual seeds** (no hoop model) use a local scheme instead of the global
reference, which drifts on wide pans: every 0.25 s the frame is matched
directly against each seed frame (one homography between two views of the
same end of the gym; inliers must span the view and the hoop must lie near
them, so a repeated logo at the other end cannot produce a match). Seeds
found at the same place are merged into one hoop. Each frame then takes the
hoop from the nearest sighting within 5 s through the short-range
registration between the two frames (`matched` / `projected`), dropping a
sighting that both neighbours contradict. On the real clip two seeds were
re-found in 1,071 and 773 sampled frames and located the hoops in 79% of all
frames, checked visually in frames from every camera reference.

## Shots and outcomes (`analysis/shots.py`)

Geometry is computed in **rim-relative coordinates** (ball position minus the
rim centre, divided by rim width, per frame), so camera pan and zoom cancel.

* Approach: the ball within `near_rim_widths` of a rim. Runs are split when a
  player holds the ball in between (rebound then putback = two attempts).
* Flight: the apex must be above the rim and is searched only after the ball
  last left a player's hands. The release is the start of the ballistic arc
  (fit grown backwards from the apex); the shooter is the majority holder
  just before it, with a depth-consistency term (ball radius vs the player's
  height) and an occlusion-order term (see possession) to resolve
  overlapping players.
* Status: `confirmed` (apex above rim, clear rise, enough detected flight
  points), `probable`, or `candidate`.
* Outcome cues (adapted from `make_miss_partB_v2.py`), evaluated in this
  order:
  1. *Bounce*: once the ball centre reaches rim height, any clear rise (0.3
     rim widths) is rim contact; a make never goes back up.
  2. *Make cues*, using only observations before any bounce and within
     0.5 s of the rim moment (net drag included, a make is about one rim
     width below the rim by then; a bounce-and-drop miss is not): the ball
     inside the cylinder below the rim plane, a clean descending entry, the
     ball continuing down, or (without a bounce) emerging below the net
     centred and falling.
  3. *Miss cues*: the bounce, deflection beside the rim, dropping outside
     the cylinder, never reaching the cylinder.

  A bounce followed by a drop near the rim's centre line is a roll-in *or* a
  bounce out in front of/behind the rim; one camera cannot tell them apart,
  so both cues fire and the outcome stays `unknown`. A decision needs
  confidence ≥ 0.6 and a 0.25 margin over the other side. Points locked to
  the rim (static in rim coordinates for ≥ 0.25 s, e.g. the orange rim
  itself detected as a ball) are discarded; a free ball cannot stay that
  still, even at the top of a bounce, so slow bounce apexes are kept. A
  scene cut within 0.25 s of the rim moment, or too few observations, gives
  `unknown`.
* Location: the shooter's foot point at release mapped through the court
  calibration (`calibrated`), else a rough hoop-size estimate (`estimated`).

## Possession, rebounds, second chances (`analysis/possession.py`)

* Holder per frame: ball inside a slightly expanded player box, outside shot
  flights, ranked with depth consistency (ball radius ≈ 6% of the holder's
  height) and occlusion order: a *visible* ball over the torso of the
  front-most player covering it cannot be held by someone standing behind
  that player (their hands would be hidden), unless the ball is much smaller
  than it would look at the front player's depth. Holder labels are then
  mode-filtered. Team possession segments merge consecutive holder runs of
  the same team.
* Rebound: only after a *missed* attempt; the first player to keep the ball
  for `rebound_min_hold_s`, or the next attempt's shooter (putback), within
  `rebound_window_s`. Offensive when the rebounder's team is the shooter's.
* Second-chance points: the first make by the rebounding team after an
  offensive rebound, before the opponent regains possession, within one
  shot clock.

## Court model (`analysis/court.py`)

NBA, FIBA, NCAA and NFHS dimensions; zones `restricted_area`, `paint`,
`mid_range`, `corner_three`, `above_break_three`, `backcourt`; named landmarks
for calibration. `CourtMapper` pools calibration views of the same camera in
reference coordinates (landmarks from both ends of a panning shot constrain
one homography) and maps any registered frame to court metres.

## Synthetic benchmark (`synthetic/`)

`generator.py` renders a scripted game from a panning pinhole camera:
perspective court, crowd wall, hoops with nets, two teams and a referee,
ballistic shots with rim bounces, rebounds, turnovers and putbacks, and a
score overlay. It writes exact ground truth (boxes, ball, hoops,
homographies, shots, rebounds, score) and a landmark calibration.
`evaluate.py` scores every stage. The `color` detector backend reads the
synthetic palette so the whole pipeline (video in, report out) can run
without neural networks; it is not meant for real footage.
