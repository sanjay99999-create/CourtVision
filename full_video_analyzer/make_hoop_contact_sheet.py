import cv2
import math
from pathlib import Path

video_path = Path("runs/detect/predict/basketball_partB.mp4")
output_path = Path("hoop_contact_sheet.jpg")

cap = cv2.VideoCapture(str(video_path))

if not cap.isOpened():
    raise RuntimeError(f"Could not open video: {video_path}")

total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

# Select 25 evenly spaced frames
frame_indices = [
    round(i * (total_frames - 1) / 24)
    for i in range(25)
]

frames = []

for frame_index in frame_indices:
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    success, frame = cap.read()

    if not success:
        continue

    # Resize each frame for the contact sheet
    height, width = frame.shape[:2]
    scale = 320 / width
    frame = cv2.resize(
        frame,
        (320, int(height * scale))
    )

    # Add frame number
    cv2.putText(
        frame,
        f"Frame {frame_index}",
        (8, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )

    frames.append(frame)

cap.release()

if not frames:
    raise RuntimeError("No frames were extracted.")

columns = 5
rows = math.ceil(len(frames) / columns)

frame_height = frames[0].shape[0]
frame_width = frames[0].shape[1]

sheet = cv2.copyMakeBorder(
    frames[0],
    0,
    0,
    0,
    0,
    cv2.BORDER_CONSTANT
)

sheet = cv2.resize(
    sheet,
    (frame_width * columns, frame_height * rows)
)

for i, frame in enumerate(frames):
    x = (i % columns) * frame_width
    y = (i // columns) * frame_height

    sheet[y:y + frame_height, x:x + frame_width] = frame

cv2.imwrite(str(output_path), sheet)

print(f"Saved contact sheet to: {output_path}")
print(f"Frames included: {len(frames)}")