# Hand Retargeter

Camera-based teleoperation of a dexterous robot hand. A ZED M camera films the operator's hand, a hand tracker extracts 21 keypoints, a retargeter turns them into robot joint angles, and the robot hand copies the motion in real time: first in simulation (MuJoCo), then on hardware.

The target is our club's custom 18-DoF hand. Updates will follow :)

> **Status:** Builidng first demo-able version

## Pipeline

```
L1  Camera          ZED M, left image             → Frame
L2  Hand tracking   MediaPipe (later: WiLoR)      → HandObservation (21 keypoints)
L3  Retargeting     dex-retargeting (fingers)     → JointCommand
                    + wrist from palm orientation
L4  Safety          filter, clamp, rate-limit     → JointCommand (within limits)
L5  Output          MuJoCo sim / motor driver     → hand moves
```

Each layer has one job and talks to the others only through the shared types `Frame`, `HandObservation` and `JointCommand`. That makes the tracker, the robot model and the output swappable through configuration. Joints are always addressed by name, never by index.

The full plan with phases and milestones is in [`docs/PLAN.md`](docs/PLAN.md).

## Wrist rotation

How the wrist rotation works: since the axes are initially defined from the camera's view, rotating the wrist without changing the hand "form" would still lead to totally different values. Imagine you rotate the hand 90 degrees in front of the camera (fingers up → fingers right). Since we look from the camera's view, this would completely change the x and y values, although we haven't moved the fingers at all. ->
The origin is already on the hand (we subtracted the wrist), so we must also define the axes on the hand:

X-axis: along the palm, from the middle knuckle toward the wrist.

Y-axis: perpendicular to the flat palm surface.

Z-axis: perpendicular to both, which points across the knuckles toward the index side.

These three axes are the columns of a rotation matrix R, which describes how the hand is turned relative to the camera. Multiplying the keypoints by it (`keypoints @ R`) gives their values along the hand's axes. These axes are then renamed to dex-retargeting's (MANO) convention with `OPERATOR2MANO`.

## Setup

Requires [uv](https://docs.astral.sh/uv/). uv installs the pinned Python version (3.12) and all dependencies from the lockfile:

```bash
uv sync
```

## Run

Live hand tracking with the built-in camera (press `q` to quit):

```bash
uv run python scripts/camera_view.py
```

## Development

```bash
uv run pytest                      # tests
uv run ruff check .                # lint
uv run ruff format .               # format
uv run mypy                        # type check
```

On macOS, anything that opens the MuJoCo viewer has to run under `mjpython`:

```bash
uv run mjpython scripts/<script>.py
```

CI runs the lockfile check, lint, format check, type check and tests on every push and pull request.

## References

- **MediaPipe Hands:** Zhang et al., _MediaPipe Hands: On-device Real-time Hand Tracking_, 2020. [arXiv:2006.10214](https://arxiv.org/abs/2006.10214)
- **WiLoR:** Potamias et al., _WiLoR: End-to-end 3D Hand Localization and Reconstruction in-the-wild_, CVPR 2025. [arXiv:2409.12259](https://arxiv.org/abs/2409.12259)
- **AnyTeleop:** Qin et al., _AnyTeleop: A General Vision-Based Dexterous Robot Arm-Hand Teleoperation System_, RSS 2023. [arXiv:2307.04577](https://arxiv.org/abs/2307.04577). Source of [dex-retargeting](https://github.com/dexsuite/dex-retargeting).
- **DexPilot:** Handa et al., _DexPilot: Vision Based Teleoperation of Dexterous Robotic Hand-Arm System_, ICRA 2020. [arXiv:1910.03135](https://arxiv.org/abs/1910.03135)
- **HiFaive:** Bauer, Nava, Katzschmann, _HiFaive: Learning Human-Inspired Dexterous Manipulation with the Faive Robotic Hand_.
