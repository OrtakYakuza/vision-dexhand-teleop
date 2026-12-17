"""Checks of palm_frame (tracking/mediapipe_tracker.py)."""

import numpy as np

from tracking.mediapipe_tracker import palm_frame
from tracking.types import NUM_KEYPOINTS, Keypoint


def fake_hand() -> np.ndarray:
    keypoints = np.random.default_rng(0).normal(scale=0.05, size=(NUM_KEYPOINTS, 3))
    return keypoints - keypoints[Keypoint.WRIST]  # wrist at the origin


def test_result_is_a_rotation() -> None:
    R = palm_frame(fake_hand())
    assert np.allclose(R.T @ R, np.eye(3))
    assert np.isclose(np.linalg.det(R), 1.0)


def test_turning_the_hand_changes_nothing() -> None:
    hand = fake_hand()
    Q = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])  # 90° turn
    turned = hand @ Q.T  # .T because each point is a row
    assert np.allclose(hand @ palm_frame(hand), turned @ palm_frame(turned))
