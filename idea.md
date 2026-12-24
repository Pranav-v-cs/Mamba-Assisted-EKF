# Mamba-Assisted Adaptive ESEKF for Agricultural Ground Robot Localization

Internal research and engineering specification. This document is the source of truth for
the research direction, architecture, and experiment plan. It separates four states of every
item: **established** (published, reused), **proposed** (designed here, not built),
**implemented** (in the repo), and **validated** (implemented and tested with results).
Items marked **TBD** must be decided or measured before they are used.

---

## 1. Research Overview

**Project title.** Mamba-Assisted Adaptive Error-State Kalman Filtering for Robust Localization
of Agricultural Ground Robots.

**Research domain.** Robotics state estimation, sensor fusion, and learned temporal dynamics
models for autonomous ground vehicles.

**Problem statement.** A ground robot estimates its pose by fusing an IMU, wheel odometry, and
GNSS. Its error-state EKF (ESEKF) assumes stable noise levels and a correct motion model. In
agricultural fields, these assumptions break: wheels slip in wet or muddy soil, the terrain is
rough, sensors are occluded by crop canopy, and GNSS signals are blocked or multipath-corrupted.
When that happens, the filter keeps trusting a sensor that has become unreliable and drifts.

**Motivation.** Accurate pose is a prerequisite for crop monitoring and field inspection, because
measurements have to be tied to rows and plants. Drift accumulates over a field pass and biases
every later measurement. A filter that notices when its sensors stop behaving normally, and
adapts within a few hundred milliseconds, would keep position error bounded through these
disturbances.

**Social relevance (agricultural robotics).** Labor shortages and the need for precise, lower-input
farming are pushing towards autonomous field robots for monitoring, weeding, and scouting. Those
tasks fail quietly if localization drifts, because the robot still produces data but attributes
it to the wrong location. Localization that stays reliable on soft, uneven ground, and that
degrades predictably when GNSS is lost, makes such robots usable on smaller farms without
heavy infrastructure (RTK base stations, permanent markers).

**Research objectives.**
1. Quantify how much a fixed-noise ESEKF degrades under agricultural disturbances (wheel slip,
   rough terrain, GNSS degradation and outage) in simulation.
2. Build a learned temporal dynamics model (Mamba) that predicts sensor readings from command and
   sensor history, and measure whether its prediction mismatch detects disturbances earlier and
   more reliably than residual-based detectors.
3. Use the mismatch signal to adapt the ESEKF's process and measurement noise, and measure the
   change in position error, recovery time, and drift.
4. Benchmark the proposed filter against established localization approaches under identical inputs.
5. Verify that the approach runs in real time on the target embedded compute.

**Target application.** An autonomous four-wheeled agricultural rover that drives along crop rows
for monitoring and inspection, carrying an IMU, wheel encoders, and GNSS, at 0.5 to 2 m/s.

---

## 2. Proposed Research Contribution

### 2.1 Why conventional ESEKF localization becomes less reliable

The ESEKF propagates a state with the IMU and corrects it with wheel odometry and GNSS. Its
accuracy depends on two things: the noise covariances it was given, and the assumption that each
sensor measures what the model says it measures. Field conditions violate both. Wheel odometry
reads high under slip, because wheel rotation no longer matches ground motion. IMU bias and
vibration change with terrain. GNSS error jumps when satellites are occluded. A fixed covariance
cannot represent these changes, and a wrongly trusted sensor biases the whole state.

### 2.2 What residual-based adaptive ESEKF does (established)

Adaptive Kalman filtering techniques adjust noise covariances from the filter's own innovation
(residual) sequence. Classic examples are innovation-based adaptive estimation (IAE; Mohamed &
Schwarz, 1999) and Sage–Husa recursive noise estimation. Residual-based schemes that scale noise
on a normalised innovation squared (NIS) threshold are common in practice.

### 2.3 Limitations and challenges of residual-based adaptation

- **Instantaneous signal.** The residual reflects the most recent update, so detection lags behind
  disturbances that build up gradually, such as slowly drying mud or a sensor warming up.
- **Confounded causes.** A large residual can come from a sensor fault, a model error, or an
  ordinary manoeuvre. The residual alone does not say which.
- **Coupling to the filter.** If the filter's state is already wrong, the residual is distorted,
  which can drive the adaptation in the wrong direction.
- **No predictive model.** The filter does not check whether a sensor's future value is plausible
  given what the robot is doing.

### 2.4 Why a learned temporal dynamics model is investigated

A model trained on normal driving learns what the robot's sensors usually report given the
commands it was sent and the recent history. Deviations from that prediction are a signal that
does not depend on the filter's own state, and it uses a longer window than one residual.
This is the motivation for predicting sensors rather than only checking residuals.

### 2.5 Proposed role of Mamba

Mamba is a selective state-space sequence model with linear-time inference in sequence length
(Gu & Dao, 2023). Its recurrent form suits a fixed-rate sensor stream on embedded hardware, where
a Transformer's quadratic attention cost is a problem. The proposed role is narrow: Mamba predicts
the next IMU and wheel readings from a history window of commands and sensor readings. It does
**not** estimate pose and does **not** replace the ESEKF.

### 2.6 How prediction mismatch supports uncertainty adaptation

The prediction error is normalised by its nominal spread from held-out nominal data, squared, and
smoothed in time. Channel groups whose smoothed score exceeds a threshold have their noise
inflated. The current design inflates process noise for IMU mismatch and measurement noise for
wheel mismatch. The planned extension learns nominal noise levels per sensor from data.

### 2.7 Established, proposed, and hypothesis-level claims

| Item | Status |
|---|---|
| ESEKF fusion of IMU, wheel odometry, GNSS | Established |
| Residual-based adaptive noise (IAE, Sage–Husa, NIS gating) | Established (literature to be surveyed) |
| Learned state-space / sequence models for inertial odometry (e.g. MambaIO, KalmanNet) | Established as methods; their combination below is not |
| Mamba as a sensor-prediction model for mismatch detection | **Proposed** |
| Mismatch-driven, sensor-specific covariance adaptation in a planar ESEKF | **Proposed** |
| Mamba beats residual-based adaptation on agricultural disturbances | **Hypothesis** (not tested) |
| Mamba beats GRU/LSTM/Transformer for this task at equal latency | **Hypothesis** (not tested) |

### 2.8 Novelty

No novelty is claimed yet. Before any novelty statement is made, a literature review must
confirm or refute the following: (a) whether learned dynamics models have been used to adapt ESEKF
covariances; (b) whether Mamba has been used for sensor-mismatch detection in mobile robot
localization; (c) whether an agricultural-specific slip benchmark exists. Candidate references
already in the project: KalmanNet (Revach et al., 2021), MambaIO (Zhang et al., 2025), Kalman
Linear Attention (Shaj et al., 2026), Adaptive Neural UKF (Levy & Klein, 2025), Deep Kalman Filters
(Krishnan et al., 2015), World Models (Ha & Schmidhuber, 2018), Adaptive EKF for vehicle
localization (Sun et al., 2022). Each must be read and summarised before it is cited as related work.

---

## 3. System Architecture

```mermaid
flowchart LR
    IMU[IMU<br/>gyro, accel<br/>100 Hz] --> HB
    ENC[Wheel encoders<br/>wheel odom<br/>50 Hz] --> HB
    GNSS[GNSS<br/>lat/lon, status<br/>10 Hz] --> ESEKF
    CMD[Control inputs<br/>/cmd_vel] --> HB

    HB[Temporal history buffer<br/>fixed-rate ZOH features] --> MAMBA[Mamba dynamics model]
    MAMBA --> PRED[Predicted next<br/>IMU and wheel readings]
    PRED --> MISM[Prediction mismatch<br/>normalised, smoothed score]
    IMU --> MISM
    ENC --> MISM
    MISM --> UA[Uncertainty adaptation<br/>Q and R scale factors]
    UA --> ESEKF[Adaptive ESEKF<br/>planar state: px, py, yaw, v, biases]

    IMU --> ESEKF
    ENC --> ESEKF
    ESEKF --> OUT[Localization output<br/>/odometry/filtered + TF]
    OUT -. evaluation only .-> EVAL[Ground truth comparison]
```

**Data flow and responsibilities.**

- **History buffer** (`features.py`, `monitor.py`): samples commands and sensor readings on a fixed
  grid with zero-order hold, so the model sees the same inputs online and offline.
- **Mamba model** (`models/mamba_dynamics.py`): predicts the next sensor readings. It never sees
  the filter state, so its predictions depend only on sensor and command data.
- **Mismatch estimation** (`mismatch.py`): normalises the error by nominal spread, squares it, and
  smooths it per channel group.
- **Uncertainty adaptation** (`mamba_node.py` → `AdaptiveNoise` message): converts smoothed scores
  into scale factors `q_scale`, `r_wheel_scale`, `r_gps_scale`, each ≥ 1 and capped.
- **Adaptive ESEKF** (`esekf.py`, `localizer.py`, `nodes/esekf_node.py`): fuses IMU, wheel
  odometry, and GNSS, applying the scale factors to its process and measurement noise.
- **Output**: fused pose and velocity on `/odometry/filtered` and the odom→base TF. Ground truth
  is used for evaluation only and never fed back into estimation.

**Planned change (TBD):** the nominal noise levels in the ESEKF will be learned from nominal
recordings instead of hand-set (see Section 9, phase 13).

---

## 4. Agricultural Robot Model

### 4.1 Current state versus target

- **Implemented:** a two-wheel differential-drive robot with a rear ball caster
  (`src/mamba_ekf_sim/models/diff_bot/model.sdf`). It has an IMU (100 Hz) and GPS (10 Hz)
  in the SDF, with a diff-drive plugin providing wheel odometry (50 Hz) and joint states.
  The lidar is a terrain ray-cast node on macOS, not a Gazebo sensor.
- **Target (proposed):** a four-wheeled rover. The change is planned, not implemented.

### 4.2 Drive configuration (proposed)

A four-wheel skid-steer or four-wheel-drive rover is preferred for field work because it has more
traction and ground clearance and can carry a sprayer or camera mast. Skid steering causes large
slip during turns, which is a useful disturbance for the study but makes the model more complex.
The choice between skid steer and Ackermann-style steering is **TBD**; the simulator model must
match the real platform before field data is compared.

### 4.3 Dimensions, mass, and inertia (TBD)

All physical parameters are to be measured on the real platform or chosen with a stated source.
Placeholder values exist only for the current two-wheel model.

| Parameter | Value | Status |
|---|---|---|
| Wheelbase / track width | TBD | must measure |
| Wheel radius, width | TBD (current model: 0.08 m radius) | must measure |
| Total mass | TBD | must measure |
| Inertia tensor | TBD (current model: diagonal, estimated) | derive from CAD or measurement |
| Ground clearance | TBD | must measure |
| Maximum speed | 0.5 to 2 m/s (target) | design requirement |

### 4.4 Sensor placement and coordinate frames (proposed)

Frames follow ROS REP-103 / REP-105: `map` (or local ENU), `odom`, `base_link` (robot centre at
ground projection), `imu_link`, `wheel_*` joints, `gnss_link` (antenna). The IMU is at the centre
of mass where possible, to reduce lever-arm terms. The GNSS antenna position relative to
`base_link` must be measured and included in the model. Current model: IMU at `base_link`, GPS at
`base_link`; all offsets to be checked.

### 4.5 Motion model

Planar kinematics for a four-wheel rover: body velocity `v` and yaw rate `ω` from the average of
left and right wheel speeds and the track width. The ESEKF's planar model (position, yaw, speed,
gyro bias, accelerometer bias) is the target estimator model. Pitch and roll are not in the
planar state; their effect is handled by IMU gravity compensation (`imu.py`), which is an accepted
approximation on mild slopes and is to be quantified on rough terrain.

### 4.6 Wheel–ground interaction and terrain simulation

- **Current:** Gazebo's ODE-style friction on wheel and ground surfaces; heightmap terrain from
  `generate_world.py`; low-friction slip-zone boxes.
- **Limitation:** the friction model is a coefficient, not a soil model. Sinkage, compaction, and
  mud rheology are not modelled. Realistic soil models (for example Bekker-type terramechanics)
  are a candidate for later work and are **not** planned for the first benchmark.

### 4.7 Expected wheel-slip behaviour

Slip is measured as the difference between wheel-odometry speed and ground-truth speed. Expected
regimes: near-zero slip on dry soil at normal speed; growing slip during acceleration and turns;
large, sustained slip in wet or muddy zones where wheel rotation continues without forward motion.
Simulation check (two-wheel model, December 2026): on a perfectly flat world, wheel odometry
matches ground truth to 0.1% in distance and speed and the gyro to 0.1% in yaw rate; on the
generated terrains, speed agrees within 0.5% and wheel yaw rate within about ±5% (caster and
uneven ground). An earlier "20% high" observation did not reproduce.

---

## 5. Localization Methods and Benchmarking

All seven approaches are listed. Only items 5 and 6 are implemented (in the planar ESEKF); items
1 to 4 and 7 are the target of later phases.

### 5.1 RTK-GNSS
- **Principle:** carrier-phase GNSS with a fixed base station or network correction.
- **Sensors:** RTK-capable GNSS receiver, correction link.
- **Outputs:** absolute position at centimetre level when fixed.
- **Candidates:** u-blox ZED-F9P class receivers; simulated as a low-noise GNSS in Gazebo.
- **Advantages:** absolute, drift-free when fixed; ground truth-like outside outages.
- **Limitations:** needs a base station or correction service; fails under canopy; fix loss common.
- **Integration:** a second GNSS model in simulation with a fix/float/no-fix state; baseline only.

### 5.2 Visual SLAM (ORB-SLAM3 / RTAB-Map candidates)
- **Principle:** feature tracking and mapping from camera images, with loop closure.
- **Sensors:** monocular or stereo/RGB-D camera.
- **Outputs:** camera pose in a map frame, sparse or dense map.
- **Advantages:** rich loop closure; no GNSS needed.
- **Limitations:** lighting, featureless crop rows, motion blur, and high compute; needs a camera
  model in simulation, which the current GPU-render setup cannot provide on macOS.
- **Integration:** requires camera simulation and a Linux machine for rendering.

### 5.3 LiDAR SLAM (LIO-SAM / FAST-LIO2 candidates)
- **Principle:** scan matching of 3D LiDAR scans, optionally with IMU preintegration.
- **Sensors:** 3D LiDAR, IMU.
- **Outputs:** pose and a point-cloud map.
- **Advantages:** robust to lighting; accurate in structured scenes.
- **Limitations:** sparse, repetitive crop geometry degrades scan matching; cost and power.
- **Integration:** requires 3D LiDAR simulation; the current 2D terrain lidar is not sufficient.

### 5.4 Factor graph optimisation (GTSAM candidate)
- **Principle:** jointly optimise poses and sensor factors (IMU preintegration, odometry, GNSS)
  over a sliding window.
- **Sensors:** IMU, odometry, GNSS.
- **Outputs:** smoothed pose trajectory.
- **Advantages:** handles outliers and delayed measurements better than a filter; natural place
  for robust (e.g. Huber) losses.
- **Limitations:** more compute; needs tuning of the window size.
- **Integration:** a comparison baseline, not part of the real-time loop in the first benchmark.

### 5.5 Fixed-noise ESEKF (implemented, planar)
- **Principle:** planar error-state EKF with constant Q and R from `localization.yaml`.
- **Sensors:** IMU, wheel odometry, GNSS.
- **Outputs:** `/odometry/filtered`, odom→base TF.
- **Advantages:** simple, fast, interpretable; the baseline for every comparison.
- **Limitations:** noise levels are hand-set and not tuned; no adaptation.
- **Integration:** `esekf_node` with `use_adaptive:=false` or `use_mamba:=false`.

### 5.6 Residual-based adaptive ESEKF (proposed comparison, not yet implemented)
- **Principle:** scale R (and Q) from the normalised innovation squared, as in IAE or NIS-based
  adaptation.
- **Sensors:** same as 5.5.
- **Outputs:** same as 5.5 plus a per-update adaptation signal.
- **Advantages:** no learned model; cheap; established in the literature.
- **Limitations:** instantaneous signal, confounded causes (Section 2.3).
- **Integration:** the NIS baseline in the paper study uses the same threshold and gain law as the
  learned detector, so only the anomaly signal differs. Implemented in `experiments/` only.

### 5.7 Mamba-assisted adaptive ESEKF (proposed; partly implemented)
- **Principle:** Mamba predicts sensor readings; the normalised mismatch drives Q and R scaling
  (Sections 2 and 3).
- **Sensors:** same as 5.5, plus command input for the model.
- **Outputs:** same as 5.5 plus the mismatch score and scale factors.
- **Status:** implemented and trained (`models/dynamics.pt`); a preliminary held-out comparison
  against the fixed ESEKF exists (`results/demo/heldout20`), the full paper experiments are pending.
- **Limitations:** depends on the quality of the training data (simulation); latency budget on the
  target hardware not yet measured.

### 5.8 Why these methods are not equivalent, and how comparison will be fair
- Visual SLAM, LiDAR SLAM, and factor graphs estimate from different sensors and assumptions, so
  they are not drop-in replacements for the planar ESEKF. Their comparison must use the same
  trajectories and the same ground truth, and report the sensors each one used.
- Learned methods are compared with classical ones only on identical recordings. The comparison
  protocol (train/tune/eval splits by seed, cluster-bootstrap statistics over recordings, Wilcoxon
  tests) is documented in `experiments/paper.yaml` and README.
- Tuning budgets must match: every method with a tunable parameter is grid-searched on the same
  tuning split. The fixed ESEKF's nominal noise is part of that comparison once Section 9 phase 13
  is implemented.

---

## 6. Experimental Scenarios

For each scenario: how it is simulated, and what is measured. All scenarios use the same robot,
the same seeded terrain generator, and identical sensor noise models unless stated.

| Scenario | Simulation | Evaluation |
|---|---|---|
| Normal dry-soil operation | Flat/gentle terrain, base friction, no slip zones | Nominal RMSE and drift |
| Wet-soil wheel slip | Slip zones with reduced friction along the path (planned: wet-soil friction profile) | Slip-period error, recovery time |
| Severe mud-induced slip | Lower friction zones plus a speed-dependent slip injection (TBD) | Peak error, recovery time, false negatives |
| Rocky and uneven terrain | High-amplitude heightmap with rock-like bumps (planned) | Pitch/roll effect on planar model |
| GNSS degradation | Injected GNSS noise and bias for a time window (`gps_degradation` scenario exists) | Error during degradation, GNSS rejection rate |
| GNSS outage | GNSS dropped for a window (`gps_dropout` event exists) | Drift during outage, recovery after reacquire |
| Combined disturbances | Slip and GNSS degradation together (`mixed` scenario exists) | Joint detection and recovery |

Injected disturbances use the same code path as the disturbance injector node, so an injected
and a physical disturbance are evaluated by the same metrics. Physical slip zones are labelled
from ground truth (`world.py`).

---

## 7. Evaluation Metrics

| Metric | Definition | Status |
|---|---|---|
| Position RMSE and MAE | Euclidean error against ground truth, over the run | Implemented (`evaluation/metrics.py`) |
| Orientation error | Heading error against ground truth | Implemented |
| Velocity error | Forward speed error against ground truth | Proposed (add to metrics) |
| Localization drift | Position error growth per metre travelled, and during GNSS outage | Proposed |
| Recovery time | Time after a disturbance until error stays below a bound | Implemented (`metrics.py`) |
| Disturbance detection delay | Time from disturbance onset to sustained noise inflation | Implemented |
| False positive / false negative rates | Inflation on nominal ticks; missed detection during disturbance | FPR implemented; FNR proposed |
| Prediction error | Normalised Mamba prediction error, per channel | Implemented |
| Inference latency | Model time per tick, on target hardware | Implemented on this machine; target hardware TBD |
| CPU, GPU, memory | Process resource use during a run | Proposed |

Thresholds (recovery bound, detection hold time) are fixed in the experiment file and reported
with every result.

---

## 8. Proposed Technology Stack

| Tool | Role | Status and decision |
|---|---|---|
| ROS 2 Jazzy | Middleware, nodes, topics | Selected; in use |
| Gazebo Harmonic | Physics and sensors | Selected; in use. Rendering-based sensors (camera, GPU lidar) do not run on macOS in this build. Linux required for those |
| URDF / Xacro | Robot description | Candidate. The current robot is SDF; migrating to URDF/Xacro is TBD |
| Python | Estimator, Mamba, tooling | Selected; in use |
| PyTorch | Mamba training and inference | Selected; CPU build on macOS, CUDA build on Linux |
| Mamba (`mamba_ssm`) | Dynamics model | Selected for CUDA training; pure-PyTorch reference backend for CPU inference |
| GTSAM | Factor graph baseline | Candidate; not yet integrated |
| ORB-SLAM3 / RTAB-Map | Visual SLAM baseline | Candidate; not yet integrated; needs camera simulation |
| LIO-SAM / FAST-LIO2 | LiDAR SLAM baseline | Candidate; not yet integrated; needs 3D LiDAR simulation |
| NumPy, SciPy | Numerics, statistics | Selected; in use |
| Matplotlib | Plots and reports | Selected; in use. Live GUI viewers depend on the display backend |

Not every tool will be used. SLAM and factor-graph baselines depend on sensor simulation (camera,
3D LiDAR) that is not available on the current macOS setup. They are planned for a Linux machine
and are not blocking for the filter comparison.

---

## 9. Implementation Roadmap

Each phase lists prerequisites, outputs, and a validation criterion. Phases 1 to 2 are the
current audit stage.

1. **Existing implementation audit.** Prereq: repo access. Output: this document, reviewed.
   Validation: every "implemented" claim in this file matches the code and has a test or run.
2. **Git branch creation and synchronisation.** Prereq: phase 1. Output: working branch for this
   plan, synced with origin. Validation: branch builds (`pixi run build`) and tests pass.
3. **Agricultural robot model.** Prereq: phase 2 and measured or chosen parameters (Section 4.3).
   Output: four-wheel SDF/URDF with sensors and frames. Validation: model loads; wheel joints
   drive the chassis in simulation.
4. **Physics and sensor simulation.** Prereq: phase 3. Output: wet-soil friction profiles,
   realistic IMU/GNSS noise, slip reproduced in simulation. Validation: measured slip matches the
   scenario definitions in Section 6.
5. **Ground truth and dataset generation.** Prereq: phase 4. Output: recorded runs for each
   scenario and split. Validation: ground-truth pose and labels align with injected or physical
   events; splits do not share seeds.
6. **Fixed ESEKF baseline.** Prereq: phase 5. Output: baseline metrics on held-out seeds.
   Validation: baseline reproduces the current planar-ESEKF results within tolerance.
7. **Residual-based adaptive ESEKF.** Prereq: phase 6. Output: NIS/IAE-style adaptive filter on the
   same inputs. Validation: runs offline on the same recordings as phase 6.
8. **RTK-GNSS baseline.** Prereq: phase 5. Output: simulated RTK-GNSS sensor and baseline run.
   Validation: fix/float state modelled and reported.
9. **Visual SLAM integration.** Prereq: Linux machine with camera rendering. Output: ORB-SLAM3 or
   RTAB-Map trajectories on the same runs. Validation: trajectories aligned to ground truth and
   evaluated with the same metrics.
10. **LiDAR SLAM integration.** Prereq: 3D LiDAR in simulation. Output: LIO-SAM or FAST-LIO2
    trajectories. Validation: as phase 9.
11. **Factor graph integration.** Prereq: phase 6 sensors. Output: GTSAM baseline with IMU
    preintegration and GNSS factors. Validation: runs on the recorded data offline.
12. **Mamba model training.** Prereq: phase 5 nominal data. Output: trained checkpoint and
    validation residual spread. Validation: held-out prediction error below a set threshold.
13. **Mamba-assisted adaptive ESEKF integration.** Prereq: phases 7 and 12. Output: the adaptive
    filter with learned nominal noise (per sensor) and online Mamba scaling. Validation: beats the
    fixed-noise and residual-based filters on tuning seeds, then on evaluation seeds.
14. **Comparative experiments.** Prereq: phases 6 to 13. Output: tables and figures from
    `experiments/paper.yaml`. Validation: every method is run on identical recordings with the
    same tuning budget.
15. **Results, analysis, and paper preparation.** Prereq: phase 14. Output: report, figures, and
    statistics. Validation: each claim traces to a result file; negative results are reported.

---

## 10. Research Risks and Open Questions

These are open. No answer is assumed here.

- **How should Mamba prediction errors be converted into covariance updates?** The current
  design scales Q and R by a capped function of the smoothed score. Whether this mapping or a
  learned one works better is unknown.
- **How can sensor-specific mismatch be identified?** The model predicts IMU and wheel channels,
  but GNSS is not yet covered by the mismatch detector, so its source of error cannot be isolated.
- **How should process and measurement noise be adapted separately?** Currently IMU mismatch
  scales Q and wheel mismatch scales R; whether this separation is correct is untested.
- **Can Mamba outperform residual-based adaptation?** Unknown. This is the central hypothesis and
  is tested only in phases 7, 13, and 14.
- **Does Mamba provide an advantage over GRU, LSTM, or Transformer?** Unknown. The comparison
  studies exist in `experiments/paper.yaml`, but no results exist.
- **Which SLAM implementations are compatible with the simulator?** Unknown. Depends on camera and
  LiDAR simulation support in Gazebo Harmonic on the target OS.
- **Can the full system run within real-time constraints?** Unknown. Inference latency has only
  been measured on a development laptop; the embedded target (for example a Raspberry Pi) is not
  yet benchmarked.
- **Is the simulated wheel slip realistic?** Unknown. Friction coefficients are not a soil model.
- ~~Why does odometry read about 20% high on flat ground?~~ Resolved: it does not reproduce
  (see Section 4); odometry matches ground truth to 0.1% on flat ground.
- **Gazebo GUI and sensor rendering on macOS.** The Ogre Metal shader compile fails in this build;
  this blocks camera and GPU-lidar simulation on the development Mac.

---

## 11. Document Maintenance

- This file is the central research specification. Each major architectural or methodological
  decision must be recorded here with its rationale and the alternatives considered.
- Changes from the original plan must be listed in a change log at the end of this file.
- Planned features stay in the "proposed" or "target" wording until implemented and validated;
  they move to "implemented" only after a run or test shows them working, and to "validated" only
  after an experiment result exists.
- Phase 1 (this audit) produces this document. Major implementation (phases 3 onwards) should not
  start until this document is reviewed.

### Change log

- **Initial version (audit stage):** full specification written from the current code state and
  the approved project plan. Current implementation: planar ESEKF, two-wheel simulated robot with
  IMU and GPS, terrain lidar on macOS, slip zones, ground truth, Mamba inference path with no
  trained model.
