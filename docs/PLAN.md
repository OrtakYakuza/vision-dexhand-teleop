# Hand Retargeter: Project Plan

> **Rough early sketch to give a general idea of the project.** Not a fixed spec: details, order, tools and phases will change as the project develops.

Camera-based teleoperation of a dexterous robot hand. A ZED M camera films the operator's hand, a hand tracker extracts 21 keypoints, a retargeter turns them into robot joint angles, and the robot hand (simulated first, then real) copies the motion in real time.

- **Approach A (now):** MediaPipe + dex-retargeting, on a MacBook (M3), targeting the club's **custom hand in simulation** (URDF exported from its CAD).
- **Approach B (later, once A works end to end):** swap MediaPipe for WiLoR. Develop it on the home PC (RTX 3060 Ti), then run the final live system on the NVIDIA DGX Spark.
- **Target hand:** the club's own custom hand. The ORCA hand is optional: a fallback model if the custom URDF is not ready yet, and a physical hand for early hardware tests while the custom hand is still in production.

---

## 1. Hardware and targets

### Machines
| Machine | Role | Notes |
|---|---|---|
| MacBook M3 | Development, Approach A | No NVIDIA GPU, so no ZED SDK, no WiLoR |
| Home PC, RTX 3060 Ti (8 GB) | Development of Approach B (WiLoR), ZED SDK experiments | Standard x86 + CUDA: ZED SDK, PyTorch and WiLoR install normally. Use native Ubuntu (preferred) or native Windows; avoid WSL (USB camera passthrough is painful). Only at home, so not next to the club hardware. |
| NVIDIA DGX Spark | Approach B, final live system | ARM64 (aarch64) CPU, Blackwell GB10 GPU (sm_121), CUDA 13, Ubuntu 24.04. Many Python GPU wheels do not support it; use NVIDIA's NGC PyTorch container. ZED SDK support is experimental (5.4+). |
| GPU cloud instances | Optional | x86 + standard CUDA. Backup for WiLoR experiments and offline processing of recordings. Not for the live loop (network latency). |

### Camera: ZED M (stereo)
- On the Mac: the ZED SDK does not run. Use the ZED M as a plain UVC webcam via OpenCV. It delivers both images side by side (e.g. 2560x720 → two 1280x720 images). Use the **left half** only.
- On the Spark: try the ZED SDK (non-neural depth mode or depth off). Fallback: same UVC approach as on the Mac.
- Depth is **not needed** for finger retargeting. It is only needed later for arm tracking (absolute hand position in space).

### Robot hands
**Target: custom club hand** (in production), 18 actuated DoF:

| Part | DoF | Notes |
|---|---|---|
| Index finger | 4 active | incl. active DIP |
| Middle finger | 4 active | incl. active DIP |
| Thumb | 4 active | |
| Ring finger | 2 active | DIP fixed |
| Pinky | 2 active | DIP fixed |
| Wrist | 2 | pitch + yaw |

The hand's CAD (3D design files) exists since it is being manufactured. The URDF is exported from it (e.g. onshape-to-robot for Onshape, the SolidWorks URDF exporter, or a Fusion 360 exporter, depending on the CAD tool). Open question: whether the 2 DoF of ring/pinky are flexion + PIP or abduction + flexion. Must be reflected correctly in the URDF.

**Optional: ORCA hand** (ETH, open source, MIT license). 17 DoF: 16 finger DoF + 1 wrist DoF (belt-driven), tendon-driven. Model files (URDF/MJCF) from the ORCA software stack (`orca_sim` / ORCA repos); motors driven via `orca_core`. A physical ORCA hand is available in the club. Two uses only:
1. Fallback sim model if the custom URDF is not ready when phase 4 starts. Swapping it out later is only a model file + config change.
2. Early real-hardware testing (phase 8) while the custom hand is still in production.

---

## 2. Architecture (layers)

Data flows top to bottom. Each layer has one job, a fixed input/output, and is testable alone. **Layers communicate only through the interfaces defined in section 3**, so any layer can be swapped without touching the others.

```
L1  Camera          ZED M (UVC or ZED SDK)       → RGB image (left)
L2  Hand tracking   MediaPipe  (later: WiLoR)     → HandObservation (21 keypoints)
L3  Retargeting     dex-retargeting (fingers)     → finger joint angles
                    + own code (wrist)            → wrist joint angles
L4  Safety          own code                      → filtered, clamped, rate-limited angles
L5  Output          MuJoCo sim / motor driver     → hand moves
---
L0  Robot model     URDF (+ MJCF for sim)         used by L3, L4, L5
```

Swap points:
- L2: MediaPipe → WiLoR (Approach B)
- L0: custom hand model (or ORCA model as fallback); switching is a config change
- L5: sim ↔ custom hand driver (↔ ORCA driver `orca_core` for early hardware tests)
- Later: an arm-tracking layer between L2 and L3 (not in scope now)

---

## 3. Interfaces (contracts between layers)

### L1 → L2: `Frame`
- `image`: RGB `uint8` array `(H, W, 3)`, left camera only
- `timestamp`: float seconds (monotonic)

### L2 → L3: `HandObservation`
- `keypoints_3d`: `(21, 3)` float, **meters, relative to the wrist** (wrist = row 0 = origin), in the **wrist/MANO frame convention expected by dex-retargeting**
- `keypoints_2d`: `(21, 2)` float, pixel coordinates (for visualization)
- `palm_rotation`: `(3, 3)` rotation of the palm frame in camera coordinates (needed for the wrist in L3)
- `handedness`: `"left"` or `"right"`
- `confidence`: float
- `timestamp`: float
- `None` / invalid when no hand is detected

Keypoint order (MediaPipe = MANO/OpenPose order): 0 wrist; 1-4 thumb (CMC, MCP, IP, tip); 5-8 index (MCP, PIP, DIP, tip); 9-12 middle; 13-16 ring; 17-20 pinky.

Every tracker (MediaPipe, WiLoR) must output exactly this. Any conversion (frame orientation, units, mirroring of left hands) happens **inside the tracker module**.

### L3 → L4: `JointCommand`
- `positions`: `dict[str, float]`, joint name → angle in radians
- `timestamp`: float

Always key by **joint name**, never by index. URDF parsers, simulators, dex-retargeting and motor drivers can all use different joint orders.

### L4 → L5
Same `JointCommand`, guaranteed within limits.

---

## 4. Layer details

### L0: Robot model
- Custom hand: URDF exported from the club's CAD. Fixed DIPs (ring, pinky) are `fixed` joints. Each link needs correct lengths, joint axes and limits; a wrong axis looks like a retargeting bug later. Fingertip links must exist (add dummy tip links if the export has none), since dex-retargeting targets them.
- dex-retargeting needs a URDF; MuJoCo can load the URDF directly or a converted MJCF.
- Check in MuJoCo: every joint moves with sliders, axes and limits look right.
- ORCA (only if the custom URDF is not ready, or for hardware tests): locate the official URDF/MJCF in the ORCA software stack; same checks.

### L1: Camera
- OpenCV `VideoCapture`, request side-by-side resolution, crop left half.
- Target: stable 30+ fps.

### L2: Hand tracking (Approach A: MediaPipe)
- MediaPipe Hands (Google). Two-stage: palm detector, then landmark model on the crop. CPU real time.
- Use the 3D world landmarks (meters, hand-relative) for `keypoints_3d`, and image landmarks for `keypoints_2d`.
- dex-retargeting's example code (`example/vector_retargeting/single_hand_detector.py` or similar) contains the conversion from MediaPipe output to the wrist frame dex-retargeting expects. **Reuse that conversion** instead of reinventing it. Note: it uses the legacy `mp.solutions.hands` API. If the installed MediaPipe version no longer has it, use the Tasks API (`HandLandmarker`, needs the `hand_landmarker.task` model file) and port the conversion.
- Compute `palm_rotation` from wrist, index MCP (5) and pinky MCP (17).
- Known limits: depth is estimated, occlusion (fist, side views) causes jumps, small jitter. Smoothing happens in L4.

### L3a: Finger retargeting (dex-retargeting)
- Library from the AnyTeleop project. Input: 21 keypoints; output: joint angles. Setup: URDF + YAML config.
- Method (AnyTeleop eq. 1): per frame, solve
  $$\min_{q_t} \sum_{i} \left\| \alpha v_t^i - f_i(q_t) \right\|^2 + \beta \left\| q_t - q_{t-1} \right\|^2 \quad \text{s.t. } q_l \le q_t \le q_u$$
  where $v_t^i$ are human keypoint vectors, $f_i(q_t)$ the corresponding robot vectors via forward kinematics, $\alpha$ a hand-size scaling factor, $\beta$ a smoothness weight. Warm-started from the previous frame.
- Optimizer types (one line in the config):
  - `vector`: wrist→fingertip vectors. **Start here.**
  - `dexpilot`: adds fingertip-to-fingertip vectors with pinch handling (DexPilot paper). **Target mode.**
  - `position`: exact fingertip positions. Not planned.
- Write a config for the custom hand based on the repo's example configs (wrist link name, fingertip link names, scaling factor, low-pass filter). Map robot fingers to human fingers by name. (Same for ORCA if used.)
- Tune `scaling_factor` until a human pinch closes the robot pinch.
- Custom hand: optionally drop the index/middle DIP from the optimization and set $q_{DIP} \approx \frac{2}{3} q_{PIP}$ (human DIP/PIP coupling) to reduce jitter from noisy DIP tracking. Make this a config option.

### L3b: Wrist (own code)
dex-retargeting works in the wrist frame and ignores wrist rotation, so the wrist is separate.
- Neutral-pose calibration: at startup the operator holds the hand in a neutral pose and presses a key; store $R_0$ = `palm_rotation`.
- Each frame: $R_{rel} = R_{ref}^{\top} R_{palm}$, extract pitch (and yaw), map to wrist joint(s), clamp to limits.
- Function signature takes the reference as input: `wrist_angles(R_palm, R_ref)`. Now `R_ref = R_0`; later with arm tracking `R_ref` = forearm orientation per frame. The wrist math does not change.
- Limitation: forearm must stay roughly still (e.g. resting on the table).
- Custom hand → pitch + yaw. (ORCA has 1 wrist DoF → pitch only.)

### L4: Safety (own code)
- Low-pass filter per joint (One Euro filter recommended; EMA as a simple start).
- Clamp to joint limits from the URDF.
- Max velocity per joint per cycle (rate limit).
- Tracking lost: hold last valid command; after a timeout (e.g. 0.5 s) move slowly to a safe open-hand pose.
- Must sit between L3 and L5 for both sim and hardware.

### L5: Output
- Sim: MuJoCo. **On macOS, the interactive viewer (`mujoco.viewer.launch_passive`) must be run with `mjpython`, not `python`.** dex-retargeting's examples use SAPIEN for rendering, which likely does not run on macOS; use MuJoCo instead.
- Real custom hand: its driver, behind the `JointCommand` interface, joint names mapped explicitly.
- Real ORCA hand (optional, early hardware tests): `orca_core` driver, same interface.
- Loop rate target: 30-60 Hz.

---

## 5. Recording and replay
- Record `HandObservation` streams (and optionally the raw video) to `recordings/`.
- Replay mode feeds recordings into L3-L5 without a camera.
- Used for: testing retargeting without sitting in front of the camera, comparing MediaPipe vs WiLoR on identical input, regression tests.

---

## 6. Repository layout

```
hand-retargeter/
├── docs/            papers + notes
├── models/          robot model files (custom/, orca/ optional)
├── configs/         YAML: camera, tracker, retargeting, safety, robot
├── tracking/        camera.py, mediapipe_tracker.py, (wilor_tracker.py later), types.py
├── retargeting/     finger_retargeter.py (dex-retargeting wrapper), wrist.py
├── safety/          filters.py, limits.py
├── output/          sim_mujoco.py, custom_driver.py (when hardware exists), orca_driver.py (optional)
├── recordings/      saved sessions
├── scripts/         entry points: run_live.py, run_replay.py, view_model.py, calibrate.py
└── tests/
```

- Python 3.11 or 3.12, one virtual environment.
- Config-driven: switching tracker, robot model or output is a config change, not a code change.
- Shared types (`Frame`, `HandObservation`, `JointCommand`) live in one module and are imported everywhere.

---

## 7. Phases (Approach A, on the MacBook)

Each phase ends with something visibly working. Do not start the next phase before the user has confirmed the milestone.

| Phase | Build | Milestone (done when) |
|---|---|---|
| 0 | Project setup: repo layout, venv, dependencies (opencv-python, mediapipe, dex_retargeting, mujoco, numpy, pyyaml), shared types | Imports work; `pytest` runs |
| 1 | L0: custom hand URDF (from CAD) + `view_model.py` | Custom hand shown in MuJoCo, every joint movable with sliders, axes and limits correct |
| 2 | L1 + L2: camera + MediaPipe | Live ZED M left image with the 21 keypoints drawn and numbered; fps shown |
| 3 | Recording + replay | A recorded session replays identically |
| 4 | L3a: dex-retargeting, `vector` mode, into sim (L5) | Operator's fingers move the simulated custom hand |
| 5 | Switch to `dexpilot`, tune scaling; try DIP coupling option | Pinches (thumb-index, thumb-middle) close in sim |
| 6 | L3b: wrist calibration | Sim wrist follows the operator's wrist pitch + yaw |
| 7 | L4: safety layer | No visible jitter; limits never exceeded; tracking loss handled |
| 8 | L5: real hardware. Custom hand if built; otherwise the physical ORCA hand via `orca_core` as an early test | Physical hand mirrors the operator safely |

Phases 1 and 2 are independent and can be done in parallel. If the custom URDF is not ready for phase 1, use the ORCA model as a fallback and swap later (model file + config only).

---

## 8. Approach B: WiLoR (only after Approach A works)

WiLoR: real-time hand detector + transformer-based 3D hand reconstruction. More accurate and stable than MediaPipe, especially for occlusion, fists and side views. Needs an NVIDIA GPU. Non-commercial license (fine for the club). Requires the MANO hand model (free registration on the MANO website).

Develop on the home PC (RTX 3060 Ti, standard CUDA, easy installs), then port to the DGX Spark for the final live setup at the club.

**On the home PC**

| Phase | Build | Milestone |
|---|---|---|
| B1 | Install PyTorch (CUDA build), WiLoR + model weights + MANO, ZED SDK | WiLoR demo runs on a test image; `nvidia-smi` shows the GPU |
| B2 | `wilor_tracker.py` implementing `HandObservation`: subtract wrist, convert to the dex-retargeting frame, check keypoint order, check left hands are not mirrored | Keypoints drawn correctly on live ZED M image; retargeting works unchanged |
| B3 | Compare MediaPipe vs WiLoR on the same recordings | Decision which tracker to use live; fps measured |

**On the DGX Spark**

| Phase | Build | Milestone |
|---|---|---|
| B4 | Spark access: SSH from the Mac (VS Code Remote-SSH), `nvidia-smi` works | GPU visible |
| B5 | Camera on the Spark: ZED SDK (non-neural depth / depth off), or UVC fallback | Live left image on the Spark |
| B6 | WiLoR in NVIDIA's NGC PyTorch container (camera device passed into the container). Do not `pip install torch` directly on the Spark | WiLoR runs on a live frame |
| B7 | Move the whole live loop to the Spark | Full pipeline runs on the Spark with the real hand |

Nothing after L2 changes in Approach B.

---

## 9. When the physical custom hand is built
1. Check the URDF against the real hand (link lengths, joint directions, limits); update if the build differs from the CAD.
2. Write its motor driver behind the same `JointCommand` interface; map joints by name.
3. Re-run phases 7-8 on it. If the ORCA hand was used as the fallback model, swap the model file + config first and re-run phases 1, 4-6.

## 10. Later (out of scope now)
- Arm tracking (e.g. ZED body tracking BODY_38 elbow + wrist) → provides `R_ref` for the wrist and the absolute hand position. Note: elbow-to-wrist gives forearm direction but not twist.
- ZED depth at the wrist pixel for absolute hand position.
- GeoRT (learned retargeting) as an alternative to dex-retargeting.

---

## 11. References (in `docs/`)
| Paper | Relevant for |
|---|---|
| MediaPipe Hands (Zhang et al., 2020) | L2, Approach A |
| WiLoR (Potamias et al., CVPR 2025) | L2, Approach B |
| AnyTeleop (Qin et al., RSS 2023): Sec. IV.A hand detection, IV.C retargeting | L2, L3a. dex-retargeting comes from this project |
| DexPilot (Handa et al., ICRA 2020): Sec. VII.A kinematic retargeting | L3a, `dexpilot` mode |
| HiFaive (Bauer, Nava, Katzschmann): Sec. II.A only | L3a, key-vector retargeting on the Faive hand (ORCA's predecessor, same lab) |

---

## 12. Working rules for Claude Code
- Do not change the architecture, interfaces or tool choices without asking. The custom hand is the target; ORCA is only a fallback model and an early hardware test bed.
- Verify library APIs against the installed versions (MediaPipe, dex-retargeting, MuJoCo) instead of assuming. Prefer adapting the official examples over writing from scratch.
- Map joints by name everywhere.
- Never send commands to real hardware without the safety layer (L4) in between, and never before the same pipeline works in sim.
- Keep each layer small and testable; add a test or a replay check for each.
