import time
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import cast

import numpy as np
from numpy.typing import NDArray

from tracking.types import NUM_KEYPOINTS, Handedness, HandObservation

FORMAT_VERSION = 1

"""
return HandObservation(
            keypoints_3d=keypoints_3d,
            keypoints_2d=keypoints_2d,
            palm_rotation=palm_rotation,
            handedness=handedness,
            confidence=float(hand.score),
            timestamp=frame.timestamp,
        )
"""


def save_recording(path: Path, timestamps: Sequence[float], observations: Sequence[HandObservation | None]) -> None:
    if len(observations) == 0:
        raise ValueError("cannot save an empty recording")

    detected: list[bool] = []
    handedness: list[str] = []
    confidence: list[float] = []
    keypoints_3d: list[NDArray[np.float64]] = []
    keypoints_2d: list[NDArray[np.float64]] = []
    palm_rotation: list[NDArray[np.float64]] = []

    for t, obs in zip(timestamps, observations, strict=True):
        if obs is None:  # filler
            detected.append(False)
            handedness.append("")
            confidence.append(0.0)
            keypoints_3d.append(np.zeros((NUM_KEYPOINTS, 3)))
            keypoints_2d.append(np.zeros((NUM_KEYPOINTS, 2)))
            palm_rotation.append(np.zeros((3, 3)))
        else:
            if obs.timestamp != t:
                raise ValueError(f"observation timestamp {obs.timestamp} does not match its frame timestamp {t}")
            detected.append(True)
            keypoints_3d.append(obs.keypoints_3d)
            keypoints_2d.append(obs.keypoints_2d)
            palm_rotation.append(obs.palm_rotation)
            handedness.append(obs.handedness)
            confidence.append(obs.confidence)

    np.savez_compressed(
        path,
        format_version=np.array(FORMAT_VERSION),
        timestamp=np.array(timestamps, dtype=np.float64),
        detected=np.array(detected, dtype=bool),
        handedness=np.array(handedness, dtype=str),
        confidence=np.array(confidence, dtype=np.float64),
        keypoints_3d=np.stack(keypoints_3d),
        keypoints_2d=np.stack(keypoints_2d),
        palm_rotation=np.stack(palm_rotation),
    )


def load_recording(path: Path) -> list[tuple[float, HandObservation | None]]:
    with np.load(path) as data:
        version = int(data["format_version"])
        if version != FORMAT_VERSION:
            raise ValueError(f"{path}: recording format version {version}, expected {FORMAT_VERSION}")
        timestamps = data["timestamp"]
        detected = data["detected"]
        handedness = data["handedness"]
        confidence = data["confidence"]
        keypoints_3d = data["keypoints_3d"]
        keypoints_2d = data["keypoints_2d"]
        palm_rotation = data["palm_rotation"]

    recording: list[tuple[float, HandObservation | None]] = []
    for i in range(len(timestamps)):
        t = float(timestamps[i])
        if not detected[i]:
            recording.append((t, None))
            continue
        obs = HandObservation(
            keypoints_3d=keypoints_3d[i],
            keypoints_2d=keypoints_2d[i],
            palm_rotation=palm_rotation[i],
            handedness=cast(Handedness, str(handedness[i])),
            confidence=float(confidence[i]),
            timestamp=t,
        )
        recording.append((t, obs))
    return recording


def replay(path: Path, realtime: bool = True) -> Iterator[tuple[float, HandObservation | None]]:
    recording = load_recording(path)
    if not recording:
        return
    start = time.monotonic()
    first = recording[0][0]
    for t, obs in recording:
        if realtime:
            delay = start + (t - first) - time.monotonic()
            if delay > 0:
                time.sleep(delay)
        yield t, obs
