import mediapipe as mp
import numpy as np

from tracking.types import Frame, HandObservation, Keypoint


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

        print(keypoints_2d, keypoints_3d)

        return HandObservation(
            keypoints_3d=keypoints_3d,
            keypoints_2d=keypoints_2d,
            palm_rotation=np.eye(3),  # placeholder until the palm rotation step
            handedness=hand.category_name.lower(),
            confidence=float(hand.score),
            timestamp=frame.timestamp,
        )

    def close(self) -> None:
        # free the models memory and background threads
        self._landmarker.close()
