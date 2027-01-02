# CourtVision 🏀
### Turning Basketball Footage into Data-Driven Game Intelligence

CourtVision is an ambitious basketball computer-vision project designed to transform real basketball game footage into meaningful basketball analytics.

The goal is to build an end-to-end system that can watch basketball footage, understand what is happening on the court, track the movement of the ball and players, identify shot attempts, determine their outcomes, and convert these observations into useful statistics and visual insights.

Rather than relying entirely on manually recorded box scores, CourtVision aims to extract basketball information directly from video using computer vision, object detection, tracking, and analytical models.

## 🎯 Original Vision

The ultimate objective is to develop a system capable of understanding a basketball game through its video footage.

Given a basketball broadcast or game recording, CourtVision aims to:

1. Detect the basketball, players, and basketball hoop.
2. Track the basketball across consecutive frames.
3. Identify and maintain individual player tracks.
4. Reconstruct the basketball's movement and trajectory.
5. Recognize shot attempts and determine whether they result in a make or a miss.
6. Extract meaningful team and player statistics.
7. Present the results through visualizations, annotated footage, and analytical reports.

The broader ambition is to move beyond basic object detection and develop a system that can interpret actual basketball activity.

## 🔍 Core Components

### 1. Basketball Detection and Tracking

Detect the basketball in broadcast footage, including challenging situations where the ball is small, blurred, partially occluded, or moving rapidly.

The intended system includes:
- Basketball detection using trained YOLO models.
- Frame-by-frame ball localization.
- Temporal tracking across consecutive frames.
- Ball trajectory reconstruction.
- Confidence-based detection and recovery.
- Visual overlays showing the detected ball and its movement.

The system should avoid presenting uncertain detections as confirmed ball positions.

### 2. Player Detection and Tracking

Identify players on the court and maintain individual tracking identities across video frames.

Intended capabilities include:
- Player detection using computer vision.
- Multi-object tracking.
- Individual track identification.
- Player movement analysis.
- Tracking continuity and trajectory visualization.
- Player-position information where reliable.

The objective is to understand player movement throughout the game rather than simply detect players independently in each frame.

### 3. Hoop Detection

Identify the basketball hoop and use its location to provide spatial context for ball movement and shot analysis.

This component is important for understanding the relationship between the basketball's trajectory and the basket.

### 4. Ball Trajectory Reconstruction

Reconstruct the basketball's movement over time using detected positions and temporal information.

The system aims to:
- Visualize the ball's path.
- Identify movement toward and around the basket.
- Analyze potential shot trajectories.
- Handle temporary detection losses.
- Distinguish reliable trajectories from uncertain observations.

### 5. Shot Detection and Make/Miss Classification

One of the central ambitions of CourtVision is to recognize actual shot attempts from game footage.

The intended workflow is to identify potential shots, analyze the ball's movement in relation to the hoop, and determine the outcome.

Planned capabilities include:
- Shot candidate identification.
- Shot-release detection.
- Trajectory-based shot analysis.
- Hoop-relative movement analysis.
- Make/miss classification.
- Shot-event records with relevant timestamps.

The objective is to distinguish genuine shot attempts from ordinary ball movement, passes, and other events.

## 📊 Basketball Analytics

The long-term goal is to convert detected game events into meaningful basketball statistics.

### Team Statistics

CourtVision aims to extract and calculate:

- Field-goal attempts and field-goal percentage.
- Made and missed shots.
- Offensive and defensive rebounds.
- Rebound distribution.
- Shot attempts by court location or zone.
- Team scoring progression.
- Lead changes and scoring timeline.

### Player Statistics

Where player identification and event attribution are sufficiently reliable, the system aims to support individual player analytics, including:

- Shot attempts and makes.
- Shooting efficiency.
- Player involvement in tracked events.
- Movement and positioning.
- Individual contributions to team performance.

### Visual Analytics

The extracted information should be presented through:
- Shot charts.
- Scoring progression graphs.
- Shot-location distributions.
- Team-statistic comparisons.
- Player tracking visualizations.
- Annotated basketball footage.
- Analytical summaries and reports.

## ⚙️ Intended System Workflow

The original end-to-end concept follows this pipeline:

```text
             BASKETBALL GAME FOOTAGE
                       |
                       v
              VIDEO FRAME EXTRACTION
                       |
                       v
              OBJECT DETECTION
          /            |            \
         v             v             v
    BASKETBALL       PLAYERS        HOOP
         |             |             |
         v             v             |
    BALL TRACKING  PLAYER TRACKING   |
         |             |             |
         v             |             |
   TRAJECTORY           |             |
   RECONSTRUCTION       |             |
         |              |             |
         +--------------+-------------+
                       |
                       v
               SHOT DETECTION
                       |
                       v
              MAKE / MISS ANALYSIS
                       |
                       v
                EVENT EXTRACTION
                       |
                       v
              BASKETBALL ANALYTICS
                       |
                       v
             VISUALIZATIONS & REPORTS
```

## 🛠️ Technology

The project uses or is built around:

- **Python** – Core development and processing.
- **YOLO / Ultralytics** – Object detection and trained basketball-specific models.
- **OpenCV** – Video processing and frame manipulation.
- **PyTorch** – Deep-learning model execution.
- **NumPy and Pandas** – Data processing and analysis.
- **SciPy** – Numerical and analytical operations.
- **Matplotlib** – Statistical visualizations.

## 📁 Project Structure

The repository contains the project's source code, scripts, and documentation.

The full development environment also includes locally retained assets such as:
- Basketball broadcast footage.
- Training and evaluation datasets.
- Trained model checkpoints.
- Intermediate detection and tracking results.
- Experimental shot-analysis outputs.

Large video files, datasets, and model weights are intentionally excluded from the GitHub repository.

## 🚧 Development Status

CourtVision is being developed incrementally, with individual components tested and improved before being brought together into a complete pipeline.

Work has included:
- Training and evaluating basketball-specific ball detection models.
- Developing broadcast-oriented ball detection workflows.
- Building player detection and tracking pipelines.
- Developing hoop detection.
- Investigating ball trajectory reconstruction.
- Building shot-candidate and shot-release analysis systems.
- Exploring automated basketball event extraction and analytics.

The complete original vision remains an end-to-end system that can interpret basketball footage and produce reliable game statistics.

Not every planned capability is fully implemented or integrated yet. Detection, tracking, event recognition, and statistical attribution each have their own accuracy challenges, particularly in real broadcast footage.

## 🌟 Long-Term Goal

CourtVision aims to bridge the gap between raw basketball footage and meaningful basketball intelligence.

The ultimate ambition is a system that can take a basketball game recording as input and automatically produce an analytical breakdown of the game — including what happened, where it happened, how the ball and players moved, and what the resulting statistics reveal.

### Additional Game Analytics

CourtVision also aims to provide additional statistics that offer a deeper understanding of team performance and game progression.

**Shooting Analytics**
- Points scored by court zone.
- Paint points.
- Mid-range and three-point attempts.
- Corner-three attempts.
- Shot distribution by court zone.
- Made shots by shooting zone.

**Rebounding Analytics**
- Rebound locations.
- Offensive and defensive rebound percentages.
- Second-chance points.

**Game Flow Analytics**
- Largest lead for each team.
- Time spent leading, trailing and tied.
- Scoring runs.
- Points scored by quarter.
- Quarter-by-quarter scoring differential.

**Player Movement Analytics**
- Estimated distance covered.
- Average movement speed.
- Court-zone occupancy.
- Player movement heatmaps.

These additional metrics should be calculated from validated video events and tracking data wherever possible. Metrics requiring information that cannot reliably be extracted from footage should be clearly identified as estimates or left unavailable.

**From watching the game to understanding the game.**

That's the vision behind CourtVision.
