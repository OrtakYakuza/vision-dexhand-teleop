"""Round trip of save_recording / load_recording (tracking/recording.py)."""

import time
from pathlib import Path

import numpy as np
import pytest

from tracking.recording import FORMAT_VERSION, load_recording, replay, save_recording
from tracking.types import NUM_KEYPOINTS, Handedness, HandObservation, Keypoint

ARRAY_FIELDS = ["keypoints_3d", "keypoints_2d", "palm_rotation"]


def rotation_z(angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def make_observation(timestamp: float, handedness: Handedness, seed: int) -> HandObservation:
    rng = np.random.default_rng(seed)
    keypoints_3d = rng.normal(scale=0.05, size=(NUM_KEYPOINTS, 3))
    keypoints_3d[Keypoint.WRIST] = 0.0
    return HandObservation(
        keypoints_3d=keypoints_3d,
        keypoints_2d=rng.uniform(0.0, 720.0, size=(NUM_KEYPOINTS, 2)),
        palm_rotation=rotation_z(rng.uniform(0.0, 2 * np.pi)),
        handedness=handedness,
        confidence=float(rng.uniform()),
        timestamp=timestamp,
    )


def test_round_trip(tmp_path: Path) -> None:
    timestamps = [0.0, 0.033, 0.066, 0.1]
    observations = [
        make_observation(0.0, "right", seed=0),
        None,
        make_observation(0.066, "left", seed=1),
        None,
    ]
    path = tmp_path / "rec.npz"
    save_recording(path, timestamps, observations)
    loaded = load_recording(path)

    assert [t for t, _ in loaded] == timestamps
    for (_, got), want in zip(loaded, observations, strict=True):
        if want is None:
            assert got is None
            continue
        assert got is not None
        for field in ARRAY_FIELDS:
            assert np.array_equal(getattr(got, field), getattr(want, field))
        assert got.handedness == want.handedness
        assert got.confidence == want.confidence
        assert got.timestamp == want.timestamp


def test_recording_without_any_hand(tmp_path: Path) -> None:
    path = tmp_path / "rec.npz"
    save_recording(path, [0.0, 0.1], [None, None])
    assert load_recording(path) == [(0.0, None), (0.1, None)]


def test_empty_recording_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="empty"):
        save_recording(tmp_path / "rec.npz", [], [])


def test_mismatched_lengths_are_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        save_recording(tmp_path / "rec.npz", [0.0, 0.1], [None])


def test_timestamp_mismatch_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="does not match"):
        save_recording(tmp_path / "rec.npz", [0.5], [make_observation(0.0, "right", seed=0)])


def test_other_format_version_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "rec.npz"
    save_recording(path, [0.0], [None])
    with np.load(path) as data:
        arrays = dict(data)
    arrays["format_version"] = np.array(FORMAT_VERSION + 1)
    np.savez_compressed(path, **arrays)
    with pytest.raises(ValueError, match="format version"):
        load_recording(path)


def test_replay_gives_the_recorded_frames(tmp_path: Path) -> None:
    timestamps = [0.0, 0.033, 0.066]
    observations = [make_observation(0.0, "right", seed=0), None, make_observation(0.066, "left", seed=1)]
    path = tmp_path / "rec.npz"
    save_recording(path, timestamps, observations)

    replayed = list(replay(path, realtime=False))

    assert [t for t, _ in replayed] == timestamps
    for (_, got), want in zip(replayed, observations, strict=True):
        if want is None:
            assert got is None
            continue
        assert got is not None
        assert np.array_equal(got.keypoints_3d, want.keypoints_3d)


def test_realtime_replay_keeps_the_recorded_pace(tmp_path: Path) -> None:
    timestamps = [5.0, 5.1, 5.25]
    path = tmp_path / "rec.npz"
    save_recording(path, timestamps, [None, None, None])

    start = time.monotonic()
    arrivals = [time.monotonic() - start for _ in replay(path)]

    for arrival, t in zip(arrivals, timestamps, strict=True):
        assert t - timestamps[0] - 0.005 <= arrival < t - timestamps[0] + 0.5


def test_fast_replay_does_not_wait(tmp_path: Path) -> None:
    path = tmp_path / "rec.npz"
    save_recording(path, [0.0, 10.0], [None, None])

    start = time.monotonic()
    list(replay(path, realtime=False))

    assert time.monotonic() - start < 1.0
