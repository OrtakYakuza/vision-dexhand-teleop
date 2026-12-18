from itertools import pairwise

import cv2
import numpy as np

from tracking.types import HandObservation, Keypoint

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


def draw_hand(image: np.ndarray, obs: HandObservation) -> None:
    for chain in HAND_LINES:
        for a, b in pairwise(chain):  # (wrist, cmc), (cmc, mcp), (mcp, ip), ...
            xa, ya = obs.keypoints_2d[a]
            xb, yb = obs.keypoints_2d[b]
            cv2.line(image, (int(xa), int(ya)), (int(xb), int(yb)), (255, 255, 255), 2)  # white, 2 px thick
    # dots after the lines, so they sit on top
    for x, y in obs.keypoints_2d:
        cv2.circle(image, (int(x), int(y)), 4, (0, 255, 0), -1)  # green filled dot, radius 4 px
    draw_palm_axes(image, obs)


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
