"""Show live camera image in a window. Press r to start/stop recording, q to quit"""

import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from tracking.drawing import draw_hand
from tracking.mediapipe_tracker import MediaPipeTracker
from tracking.recording import save_recording
from tracking.types import Frame, HandObservation

RECORDINGS_DIR = Path(__file__).resolve().parent.parent / "recordings"


def save(name: str, timestamps: list[float], observations: list[HandObservation | None]) -> None:
    if not observations:
        print("Nothing recorded")
        return
    path = RECORDINGS_DIR / f"{name}.npz"
    save_recording(path, timestamps, observations)
    print(f"Saved {len(observations)} frames to {path}")


cap = cv2.VideoCapture(0)  # 0 = built-in camera
if not cap.isOpened():
    raise RuntimeError("Could not open the camera")

tracker = MediaPipeTracker()  # loads the model once

recording = False
rec_name = ""
rec_timestamps: list[float] = []
rec_observations: list[HandObservation | None] = []

while True:
    ok, image = cap.read()  # grab one picture

    if not ok:
        print("Could not read from the camera")
        continue

    rgb = np.asarray(
        cv2.cvtColor(image, cv2.COLOR_BGR2RGB), dtype=np.uint8
    )  # OpenCV stores colors as BGR, MediaPipe wants RGB
    # convert to what is defined by frame layer
    frame = Frame(image=rgb, timestamp=time.monotonic())
    obs = tracker.process(frame)  # HandObservation, or None when there is no hand

    if recording:
        rec_timestamps.append(frame.timestamp)
        rec_observations.append(obs)

    if obs is not None:
        # draw on image (OpenCV's own BGR copy), not on frame.image, which is read-only
        draw_hand(image, obs)
        label = f"{obs.handedness} {obs.confidence:.2f}"
        cv2.putText(image, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    if recording:
        width = image.shape[1]
        cv2.circle(image, (width - 150, 22), 8, (0, 0, 255), -1)
        cv2.putText(
            image, f"REC {len(rec_observations)}", (width - 135, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2
        )

    cv2.imshow("camera", image)  # show it in window called "camera"

    key = cv2.waitKey(1)
    if key == ord("q"):  # stop on q
        break
    if key == ord("r"):
        if recording:
            save(rec_name, rec_timestamps, rec_observations)
        else:
            rec_name = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
            rec_timestamps = []
            rec_observations = []
        recording = not recording

if recording:
    save(rec_name, rec_timestamps, rec_observations)

cap.release()
tracker.close()
cv2.destroyAllWindows()
