import mediapipe as mp
import numpy as np
from numpy.typing import NDArray

from tracking.types import Frame, Handedness, HandObservation, Keypoint

# renames palm_frame's axes to dex-retargeting's, per hand
OPERATOR2MANO: dict[Handedness, NDArray[np.float64]] = {
    "right": np.array([[0, 0, -1], [-1, 0, 0], [0, 1, 0]], dtype=np.float64),
    "left": np.array([[0, 0, -1], [1, 0, 0], [0, -1, 0]], dtype=np.float64),
}


def palm_frame(keypoints_3d: NDArray[np.float64]) -> NDArray[np.float64]:
    """palm axes as a 3x3 matrix R (columns = x,y,z), in Mediapipes world axes

    keypoints_3d: (21, 3), wrist already subtracted.
    """
    wrist = keypoints_3d[Keypoint.WRIST]
    index = keypoints_3d[Keypoint.INDEX_MCP]
    middle = keypoints_3d[Keypoint.MIDDLE_MCP]

    # x: along the palm, from the middle knuckle toward the wrist
    x = wrist - middle
    x = x / np.linalg.norm(x)

    # y: perpendicular to the palm (cross product of two vectors that lie in the palm)
    y = np.cross(index - wrist, middle - wrist)
    y = y / np.linalg.norm(y)

    # z: perpendicular to both, across the knuckles
    z = np.cross(x, y)

    # z must point toward the index side; if not, flip y and z together
    # (flipping only one would give a mirror image instead of a rotation)
    if np.dot(z, index - middle) < 0:
        y = -y
        z = -z

    return np.column_stack([x, y, z])  # this is rotation matrix


r"""
     pinky  ring  middle  index
       |     |      |      |
       |     |      |      |
       o-----o------o------o
       |                   |
       |       palm        |   / thumb
       |                   |  /
        \_________________/
                 ●──────────▶ z   (toward index / thumb side)
                 │ wrist
                 │
                 ▼
                 x   (toward your forearm)

        y  ⊗  = into the screen, out of the BACK of your hand
"""


class MediaPipeTracker:
    def __init__(self, model_path: str = "models/hand_landmarker.task") -> None:
        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=model_path),  # which model file
            running_mode=mp.tasks.vision.RunningMode.VIDEO,  # live video: uses the previous frame to track faster
            num_hands=1,  # control one robot hand, so track one human hand
        )
        self._landmarker = mp.tasks.vision.HandLandmarker.create_from_options(options)

    def process(self, frame: Frame) -> HandObservation | None:
        # 1. run MediaPipe (vid mode wants the time in whole ms)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame.image)
        result = self._landmarker.detect_for_video(mp_image, int(frame.timestamp * 1000))

        if not result.hand_landmarks:
            return None

        # 3. 2D: MediaPipe gives x, y as fractions of the image (0..1), so scale them to pixels
        height, width = frame.image.shape[:2]
        keypoints_2d = np.array([[lm.x * width, lm.y * height] for lm in result.hand_landmarks[0]], dtype=np.float64)

        # 4. 3D: meters from the middle of the hand; subtract the wrist so the wrist becomes the origin
        world = np.array([[lm.x, lm.y, lm.z] for lm in result.hand_world_landmarks[0]], dtype=np.float64)
        keypoints_3d = world - world[Keypoint.WRIST]

        # 5. which hand, and how sure MediaPipe is about it
        hand = result.handedness[0][0]
        handedness: Handedness = hand.category_name.lower()

        # 6. palm axes instead of camera axes, renamed to dex-retargeting's
        palm_rotation = palm_frame(keypoints_3d)
        keypoints_3d = keypoints_3d @ palm_rotation @ OPERATOR2MANO[handedness]

        print(keypoints_2d, keypoints_3d)

        return HandObservation(
            keypoints_3d=keypoints_3d,
            keypoints_2d=keypoints_2d,
            palm_rotation=palm_rotation,
            handedness=handedness,
            confidence=float(hand.score),
            timestamp=frame.timestamp,
        )

    def close(self) -> None:
        # free the models memory and background threads
        self._landmarker.close()
