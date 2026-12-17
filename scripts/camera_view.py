"""Show live camera image in a window. Press q to quit"""

import time
from itertools import pairwise

import cv2
import numpy as np

from tracking.mediapipe_tracker import MediaPipeTracker
from tracking.types import Frame, HandObservation, Keypoint

# lines to draw: each row is a chain of keypoints, with a line between each neighbouring pair
HAND_LINES = [
    [Keypoint.WRIST, Keypoint.THUMB_CMC, Keypoint.THUMB_MCP, Keypoint.THUMB_IP, Keypoint.THUMB_TIP],
    [Keypoint.WRIST, Keypoint.INDEX_MCP, Keypoint.INDEX_PIP, Keypoint.INDEX_DIP, Keypoint.INDEX_TIP],
    [Keypoint.WRIST, Keypoint.MIDDLE_MCP, Keypoint.MIDDLE_PIP, Keypoint.MIDDLE_DIP, Keypoint.MIDDLE_TIP],
    [Keypoint.WRIST, Keypoint.RING_MCP, Keypoint.RING_PIP, Keypoint.RING_DIP, Keypoint.RING_TIP],
    [Keypoint.WRIST, Keypoint.PINKY_MCP, Keypoint.PINKY_PIP, Keypoint.PINKY_DIP, Keypoint.PINKY_TIP],
    [Keypoint.INDEX_MCP, Keypoint.MIDDLE_MCP, Keypoint.RING_MCP, Keypoint.PINKY_MCP],  # across the knuckles
]

AXES = [("x", (0, 0, 255)), ("y", (0, 255, 0)), ("z", (255, 0, 0))]  # BGR: x red, y green, z blue
AXIS_LENGTH = 80  # pixels


def draw_palm_axes(image: np.ndarray, obs: HandObservation) -> None:
    """Draw palm_frame's x, y, z as half-transparent arrows from the wrist."""
    overlay = image.copy()
    wx, wy = obs.keypoints_2d[Keypoint.WRIST]
    for i, (name, color) in enumerate(AXES):
        # column i is the axis in camera axes (right, down, depth); depth can't be drawn, so drop it
        dx, dy = obs.palm_rotation[0, i], obs.palm_rotation[1, i]
        tip = (int(wx + AXIS_LENGTH * dx), int(wy + AXIS_LENGTH * dy))
        cv2.arrowedLine(overlay, (int(wx), int(wy)), tip, color, 3, tipLength=0.2)
        cv2.putText(overlay, name, tip, cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    cv2.addWeighted(overlay, 0.6, image, 0.4, 0, dst=image)  # 60% arrows, 40% image


cap = cv2.VideoCapture(0)  # 0 = built-in camera
if not cap.isOpened():
    raise RuntimeError("Could not open the camera")

tracker = MediaPipeTracker()  # loads the model once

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

    if obs is not None:
        # draw on image (OpenCV's own BGR copy), not on frame.image, which is read-only
        for chain in HAND_LINES:
            for a, b in pairwise(chain):  # (wrist, cmc), (cmc, mcp), (mcp, ip), ...
                xa, ya = obs.keypoints_2d[a]
                xb, yb = obs.keypoints_2d[b]
                cv2.line(image, (int(xa), int(ya)), (int(xb), int(yb)), (255, 255, 255), 2)  # white, 2 px thick
        # dots after the lines, so they sit on top
        for x, y in obs.keypoints_2d:
            cv2.circle(image, (int(x), int(y)), 4, (0, 255, 0), -1)  # green filled dot, radius 4 px
        draw_palm_axes(image, obs)
        label = f"{obs.handedness} {obs.confidence:.2f}"
        cv2.putText(image, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow("camera", image)  # show it in window called "camera"

    if cv2.waitKey(1) == ord("q"):  # stop on q
        break

cap.release()
tracker.close()
cv2.destroyAllWindows()
