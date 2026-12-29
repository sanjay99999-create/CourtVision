import csv
import os

import cv2


# ============================================================
# COURTVISION
# SHOT CANDIDATE VISUAL VALIDATOR V1
# ============================================================
#
# Takes candidates discovered by:
#
#     shot_candidate_engine_v4.py
#
# and creates short clips from the ORIGINAL video.
#
# PURPOSE:
#   Human verification of automatically discovered candidates.
#
# IMPORTANT:
#   The original video is not modified.
#   No trajectory points are created.
#   No interpolation.
#   No prediction.
#   No Kalman filtering.
#   No Make/Miss.
#
# ============================================================


VIDEO_PATH = "../basketball_partB.mp4"

CANDIDATE_CSV = "shot_candidates_v4.csv"

OUTPUT_DIR = "candidate_previews_v1"

# Seconds before candidate start.
PRE_ROLL_SECONDS = 0.8

# Seconds after candidate end.
POST_ROLL_SECONDS = 1.2


def main():

    print()
    print("=" * 70)
    print("COURTVISION — SHOT CANDIDATE VISUAL VALIDATOR V1")
    print("=" * 70)
    print()

    if not os.path.exists(VIDEO_PATH):

        raise FileNotFoundError(
            f"Video not found: {VIDEO_PATH}"
        )

    if not os.path.exists(CANDIDATE_CSV):

        raise FileNotFoundError(
            f"Candidate CSV not found: {CANDIDATE_CSV}"
        )

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )

    # --------------------------------------------------------
    # Load candidates
    # --------------------------------------------------------

    candidates = []

    with open(
        CANDIDATE_CSV,
        "r",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        for row in reader:

            candidates.append({

                "candidate_id":
                    int(row["candidate_id"]),

                "start_frame":
                    int(row["start_frame"]),

                "end_frame":
                    int(row["end_frame"]),

                "apex_frame":
                    int(row["apex_frame"]),

                "structural_score":
                    float(
                        row["structural_score"]
                    )
            })

    print(
        f"Candidates loaded: {len(candidates)}"
    )

    # --------------------------------------------------------
    # Open original video
    # --------------------------------------------------------

    cap = cv2.VideoCapture(
        VIDEO_PATH
    )

    if not cap.isOpened():

        raise RuntimeError(
            "Could not open original video."
        )

    fps = cap.get(
        cv2.CAP_PROP_FPS
    )

    total_frames = int(
        cap.get(
            cv2.CAP_PROP_FRAME_COUNT
        )
    )

    width = int(
        cap.get(
            cv2.CAP_PROP_FRAME_WIDTH
        )
    )

    height = int(
        cap.get(
            cv2.CAP_PROP_FRAME_HEIGHT
        )
    )

    print(
        f"FPS: {fps:.6f}"
    )

    print(
        f"Resolution: {width}x{height}"
    )

    print(
        f"Total frames: {total_frames}"
    )

    print()

    # --------------------------------------------------------
    # Create each preview
    # --------------------------------------------------------

    for candidate in candidates:

        candidate_id = candidate[
            "candidate_id"
        ]

        start_frame = candidate[
            "start_frame"
        ]

        end_frame = candidate[
            "end_frame"
        ]

        apex_frame = candidate[
            "apex_frame"
        ]

        score = candidate[
            "structural_score"
        ]

        pre_roll_frames = int(
            PRE_ROLL_SECONDS * fps
        )

        post_roll_frames = int(
            POST_ROLL_SECONDS * fps
        )

        preview_start = max(
            0,
            start_frame - pre_roll_frames
        )

        preview_end = min(
            total_frames - 1,
            end_frame + post_roll_frames
        )

        output_path = os.path.join(
            OUTPUT_DIR,
            f"candidate_{candidate_id:02d}.mp4"
        )

        fourcc = cv2.VideoWriter_fourcc(
            *"mp4v"
        )

        writer = cv2.VideoWriter(
            output_path,
            fourcc,
            fps,
            (width, height)
        )

        if not writer.isOpened():

            raise RuntimeError(
                f"Could not create: {output_path}"
            )

        cap.set(
            cv2.CAP_PROP_POS_FRAMES,
            preview_start
        )

        current_frame = preview_start

        while current_frame <= preview_end:

            ret, frame = cap.read()

            if not ret:
                break

            # ------------------------------------------------
            # Candidate information overlay.
            #
            # This is ONLY a visualization.
            # ------------------------------------------------

            lines = [

                f"Candidate {candidate_id}",

                f"Frame: {current_frame}",

                f"Candidate: "
                f"{start_frame} -> {end_frame}",

                f"Apex: {apex_frame}",

                f"Score: {score:.3f}"
            ]

            y_position = 35

            for line in lines:

                cv2.putText(
                    frame,
                    line,
                    (20, y_position),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA
                )

                y_position += 32

            # ------------------------------------------------
            # Mark candidate boundaries.
            # ------------------------------------------------

            if (
                current_frame
                == start_frame
            ):

                cv2.putText(
                    frame,
                    "SHOT CANDIDATE START",
                    (20, height - 70),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA
                )

            if (
                current_frame
                == apex_frame
            ):

                cv2.putText(
                    frame,
                    "DETECTED APEX",
                    (20, height - 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA
                )

            writer.write(
                frame
            )

            current_frame += 1

        writer.release()

        print(
            f"Candidate {candidate_id}: "
            f"{preview_start} -> "
            f"{preview_end} "
            f"saved"
        )

    cap.release()

    print()
    print("=" * 70)
    print("VISUAL VALIDATION CLIPS COMPLETE")
    print("=" * 70)
    print()

    print(
        f"Output directory: {OUTPUT_DIR}/"
    )

    print(
        f"Clips created: {len(candidates)}"
    )

    print()


if __name__ == "__main__":
    main()