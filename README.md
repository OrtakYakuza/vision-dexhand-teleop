# Hand Retargeter

Camera-based teleoperation of a dexterous robot hand. A ZED M camera films the operator's hand, a hand tracker extracts 21 keypoints, a retargeter turns them into robot joint angles, and the robot hand copies the motion in real time: first in simulation (MuJoCo), then on hardware.

The target is our club's custom 18-DoF hand. The open-source [ORCA hand](https://www.orcahand.com/) is used as a fallback model and early hardware test bed.

> **Status:** Phase 0 (project setup). The environment and tooling are in place; the pipeline layers are not implemented yet.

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

- **Approach A (current):** MediaPipe + dex-retargeting on a MacBook (Apple Silicon), driving the hand in simulation.
- **Approach B (later):** WiLoR as the tracker for better accuracy under occlusion; developed on an NVIDIA GPU, run live on an NVIDIA DGX Spark. Nothing after the tracking layer changes.

The full plan with phases and milestones is in [`docs/PLAN.md`](docs/PLAN.md).

## Setup

Requires [uv](https://docs.astral.sh/uv/). uv installs the pinned Python version (3.12) and all dependencies from the lockfile:

```bash
uv sync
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

- **MediaPipe Hands:** Zhang et al., *MediaPipe Hands: On-device Real-time Hand Tracking*, 2020. [arXiv:2006.10214](https://arxiv.org/abs/2006.10214)
- **WiLoR:** Potamias et al., *WiLoR: End-to-end 3D Hand Localization and Reconstruction in-the-wild*, CVPR 2025. [arXiv:2409.12259](https://arxiv.org/abs/2409.12259)
- **AnyTeleop:** Qin et al., *AnyTeleop: A General Vision-Based Dexterous Robot Arm-Hand Teleoperation System*, RSS 2023. [arXiv:2307.04577](https://arxiv.org/abs/2307.04577). Source of [dex-retargeting](https://github.com/dexsuite/dex-retargeting).
- **DexPilot:** Handa et al., *DexPilot: Vision Based Teleoperation of Dexterous Robotic Hand-Arm System*, ICRA 2020. [arXiv:1910.03135](https://arxiv.org/abs/1910.03135)
- **HiFaive:** Bauer, Nava, Katzschmann, *HiFaive: Learning Human-Inspired Dexterous Manipulation with the Faive Robotic Hand*.
