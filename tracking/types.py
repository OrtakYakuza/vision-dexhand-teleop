"""Data passed between the pipeline layers.

    L1 camera --Frame--> L2 tracker --HandObservation--> L3 retargeting
    L3 --JointCommand--> L4 safety --JointCommand--> L5 output

Layers import these types and nothing else from each other. All of them are frozen, and their numpy
arrays are made read-only on creation: copy an array before changing it (e.g. before drawing on an image).
Timestamps are seconds from ``time.monotonic()`` and are passed along: an observation carries its frame's
timestamp, a command carries its observation's.
"""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from enum import IntEnum
from typing import Literal, get_args

import numpy as np
from numpy.typing import NDArray

NUM_KEYPOINTS = 21

Handedness = Literal["left", "right"]


class Keypoint(IntEnum):
    """Row index of each hand keypoint (MediaPipe / MANO order)."""

    WRIST = 0
    THUMB_CMC = 1
    THUMB_MCP = 2
    THUMB_IP = 3
    THUMB_TIP = 4
    INDEX_MCP = 5
    INDEX_PIP = 6
    INDEX_DIP = 7
    INDEX_TIP = 8
    MIDDLE_MCP = 9
    MIDDLE_PIP = 10
    MIDDLE_DIP = 11
    MIDDLE_TIP = 12
    RING_MCP = 13
    RING_PIP = 14
    RING_DIP = 15
    RING_TIP = 16
    PINKY_MCP = 17
    PINKY_PIP = 18
    PINKY_DIP = 19
    PINKY_TIP = 20


def _freeze_array(name: str, array: np.ndarray, shape: tuple[int | None, ...], dtype: type[np.generic]) -> None:
    """Check shape (None = any size), dtype and finiteness, then make ``array`` read-only."""
    if not isinstance(array, np.ndarray):
        raise TypeError(f"{name} must be a numpy array, got {type(array).__name__}")
    if array.dtype != np.dtype(dtype):
        raise ValueError(f"{name} must have dtype {np.dtype(dtype)}, got {array.dtype}")
    if array.ndim != len(shape) or any(
        want is not None and got != want for got, want in zip(array.shape, shape, strict=True)
    ):
        raise ValueError(f"{name} must have shape {shape} (None = any size), got {array.shape}")
    if array.dtype.kind == "f" and not np.isfinite(array).all():
        raise ValueError(f"{name} contains NaN or inf")
    array.setflags(write=False)


@dataclass(frozen=True, eq=False)
class Frame:
    """One left-camera image (L1 -> L2)."""

    image: NDArray[np.uint8]
    """RGB, shape (H, W, 3)."""
    timestamp: float
    """Capture time."""

    def __post_init__(self) -> None:
        _freeze_array("image", self.image, (None, None, 3), np.uint8)


@dataclass(frozen=True, eq=False)
class HandObservation:
    """One tracked hand (L2 -> L3). A tracker returns None instead when it finds no hand."""

    keypoints_3d: NDArray[np.float64]
    """(21, 3) meters, relative to the wrist (row 0 is the origin), in the wrist/MANO frame dex-retargeting expects."""
    keypoints_2d: NDArray[np.float64]
    """(21, 2) pixel coordinates in the frame's image, for drawing."""
    palm_rotation: NDArray[np.float64]
    """(3, 3) rotation of the palm frame in camera coordinates (used by the wrist, L3b)."""
    handedness: Handedness
    confidence: float
    """Tracker confidence in [0, 1]."""
    timestamp: float
    """Timestamp of the Frame this was computed from."""

    def __post_init__(self) -> None:
        _freeze_array("keypoints_3d", self.keypoints_3d, (NUM_KEYPOINTS, 3), np.float64)
        _freeze_array("keypoints_2d", self.keypoints_2d, (NUM_KEYPOINTS, 2), np.float64)
        _freeze_array("palm_rotation", self.palm_rotation, (3, 3), np.float64)
        if not np.allclose(self.keypoints_3d[Keypoint.WRIST], 0.0, atol=1e-9):
            raise ValueError("keypoints_3d must be wrist-relative: row 0 (wrist) must be at the origin")
        rot = self.palm_rotation
        if not (np.allclose(rot.T @ rot, np.eye(3), atol=1e-6) and abs(np.linalg.det(rot) - 1.0) < 1e-6):
            raise ValueError("palm_rotation must be a rotation matrix (orthonormal, determinant +1)")
        if self.handedness not in get_args(Handedness):
            raise ValueError(f"handedness must be one of {get_args(Handedness)}, got {self.handedness!r}")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(f"confidence must be in [0, 1], got {self.confidence}")


@dataclass(frozen=True)
class JointCommand:
    """Target joint angles (L3 -> L4 -> L5). Keyed by joint name, never by index."""

    positions: Mapping[str, float]
    """Joint name -> angle in radians."""
    timestamp: float
    """Timestamp of the HandObservation this command was computed from."""

    def __post_init__(self) -> None:
        if not self.positions:
            raise ValueError("positions must not be empty")
        for name, angle in self.positions.items():
            if not math.isfinite(angle):
                raise ValueError(f"joint {name!r} has non-finite angle {angle}")
