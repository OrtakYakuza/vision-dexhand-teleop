"""Contract checks of the shared pipeline types (tracking/types.py)."""

import math
from dataclasses import FrozenInstanceError, replace
from typing import Any

import numpy as np
import pytest

from tracking.types import NUM_KEYPOINTS, Frame, HandObservation, JointCommand, Keypoint

OBSERVATION_ARRAYS = ["keypoints_3d", "keypoints_2d", "palm_rotation"]


def make_frame() -> Frame:
    return Frame(image=np.zeros((720, 1280, 3), dtype=np.uint8), timestamp=1.0)


def make_observation() -> HandObservation:
    rng = np.random.default_rng(0)
    keypoints_3d = rng.normal(scale=0.05, size=(NUM_KEYPOINTS, 3))
    keypoints_3d[Keypoint.WRIST] = 0.0
    return HandObservation(
        keypoints_3d=keypoints_3d,
        keypoints_2d=rng.uniform(0.0, 720.0, size=(NUM_KEYPOINTS, 2)),
        palm_rotation=np.eye(3),
        handedness="right",
        confidence=0.9,
        timestamp=1.0,
    )


def make_command() -> JointCommand:
    return JointCommand(positions={"index_pip": 0.5, "wrist_pitch": -0.1}, timestamp=1.0)


# --- Valid objects ----------------------------------------------------------------------


def test_valid_objects_construct() -> None:
    make_frame()
    make_observation()
    make_command()


def test_other_valid_rotation_is_accepted() -> None:
    angle = math.radians(30)
    rotation_z = np.array(
        [[math.cos(angle), -math.sin(angle), 0.0], [math.sin(angle), math.cos(angle), 0.0], [0.0, 0.0, 1.0]]
    )
    replace(make_observation(), palm_rotation=rotation_z)


def test_keypoint_enum_covers_all_rows() -> None:
    assert [k.value for k in Keypoint] == list(range(NUM_KEYPOINTS))


# --- Immutability -----------------------------------------------------------------------


def test_fields_cannot_be_reassigned() -> None:
    obs = make_observation()
    with pytest.raises(FrozenInstanceError):
        obs.confidence = 0.5  # type: ignore[misc]


@pytest.mark.parametrize("field", OBSERVATION_ARRAYS)
def test_observation_arrays_are_read_only(field: str) -> None:
    array = getattr(make_observation(), field)
    with pytest.raises(ValueError, match="read-only"):
        array[0, 0] = 1.0


def test_frame_image_is_read_only() -> None:
    frame = make_frame()
    with pytest.raises(ValueError, match="read-only"):
        frame.image[0, 0, 0] = 255


# --- Shape, dtype, type -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("field", "bad_shape"),
    [("keypoints_3d", (20, 3)), ("keypoints_3d", (21, 2)), ("keypoints_2d", (21, 3)), ("palm_rotation", (3, 4))],
)
def test_observation_wrong_shape_raises(field: str, bad_shape: tuple[int, ...]) -> None:
    changes: dict[str, Any] = {field: np.zeros(bad_shape)}
    with pytest.raises(ValueError, match="shape"):
        replace(make_observation(), **changes)


@pytest.mark.parametrize("bad_shape", [(720, 1280), (720, 1280, 4)])
def test_frame_wrong_shape_raises(bad_shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match="shape"):
        Frame(image=np.zeros(bad_shape, dtype=np.uint8), timestamp=0.0)


@pytest.mark.parametrize("field", OBSERVATION_ARRAYS)
def test_observation_float32_raises(field: str) -> None:
    obs = make_observation()
    changes: dict[str, Any] = {field: getattr(obs, field).astype(np.float32)}
    with pytest.raises(ValueError, match="dtype"):
        replace(obs, **changes)


def test_frame_float_image_raises() -> None:
    with pytest.raises(ValueError, match="dtype"):
        # Created inline like this, mypy misses the mismatch (numpy's overloads fall back to an
        # array of unknown dtype); through a variable it would catch it. The runtime check always does.
        Frame(image=np.zeros((720, 1280, 3), dtype=np.float64), timestamp=0.0)


def test_list_instead_of_array_raises() -> None:
    with pytest.raises(TypeError, match="numpy array"):
        Frame(image=[[0, 0, 0]], timestamp=0.0)  # type: ignore[arg-type]


# --- Values -----------------------------------------------------------------------------


@pytest.mark.parametrize("bad_value", [np.nan, np.inf])
def test_non_finite_keypoints_raise(bad_value: float) -> None:
    obs = make_observation()
    keypoints = obs.keypoints_3d.copy()
    keypoints[Keypoint.INDEX_TIP, 0] = bad_value
    with pytest.raises(ValueError, match="NaN or inf"):
        replace(obs, keypoints_3d=keypoints)


def test_keypoints_not_wrist_relative_raise() -> None:
    obs = make_observation()
    with pytest.raises(ValueError, match="wrist-relative"):
        replace(obs, keypoints_3d=obs.keypoints_3d + 0.1)


@pytest.mark.parametrize("bad_rotation", [2.0 * np.eye(3), np.diag([1.0, 1.0, -1.0])], ids=["scaled", "reflection"])
def test_non_rotation_palm_raises(bad_rotation: np.ndarray) -> None:
    with pytest.raises(ValueError, match="rotation matrix"):
        replace(make_observation(), palm_rotation=bad_rotation)


def test_invalid_handedness_raises() -> None:
    with pytest.raises(ValueError, match="handedness"):
        # mypy already rejects "middle" statically. The runtime check covers data mypy never sees,
        # e.g. a recording loaded from disk.
        replace(make_observation(), handedness="middle")  # type: ignore[arg-type]


@pytest.mark.parametrize("bad_confidence", [-0.1, 1.1])
def test_confidence_out_of_range_raises(bad_confidence: float) -> None:
    with pytest.raises(ValueError, match="confidence"):
        replace(make_observation(), confidence=bad_confidence)


# --- JointCommand -----------------------------------------------------------------------


def test_empty_command_raises() -> None:
    with pytest.raises(ValueError, match="empty"):
        JointCommand(positions={}, timestamp=0.0)


@pytest.mark.parametrize("bad_angle", [math.nan, math.inf])
def test_non_finite_angle_raises(bad_angle: float) -> None:
    with pytest.raises(ValueError, match="non-finite"):
        JointCommand(positions={"index_pip": bad_angle}, timestamp=0.0)
