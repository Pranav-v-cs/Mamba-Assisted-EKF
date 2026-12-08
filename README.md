# Mamba-Assisted Adaptive ESEKF

Robot localization that fuses IMU, wheel odometry and GPS with an error-state EKF,
and adapts the filter's noise covariances from the prediction error of a Mamba
latent dynamics model. See [idea.md](idea.md) for the project proposal.

## Layout

```
src/
├── mamba_ekf_interfaces/        # AdaptiveNoise.msg, DisturbanceState.msg
├── mamba_ekf_sim/               # Gazebo Harmonic worlds (seeded terrain, slip zones) + diff_bot
└── mamba_ekf/
    ├── mamba_ekf/
    │   ├── esekf.py             # planar ESEKF (ROS-free)
    │   ├── localizer.py         # sensor handling around the ESEKF (shared live/offline)
    │   ├── monitor.py           # Mamba prediction + mismatch (shared live/offline)
    │   ├── mismatch.py          # prediction error -> noise scale factors
    │   ├── disturbances.py      # scheduled sensor faults for experiments
    │   ├── recording.py         # recorded run: raw streams, ground truth, labels
    │   ├── features.py          # model feature layout
    │   ├── geo.py               # GPS lat/lon -> local ENU
    │   ├── imu.py               # 3D IMU -> planar inputs (gravity compensation)
    │   ├── world.py             # generated-world metadata, slip-zone labels
    │   ├── driving.py           # seeded random driving for data collection
    │   ├── models/              # Mamba + baseline dynamics models
    │   ├── nodes/               # esekf_node, mamba_node, disturbance_injector, drive,
    │   │                        # compare (live demo vs ground truth)
    │   ├── training/            # bag_to_npz, train_dynamics
    │   ├── evaluation/          # offline replay, metrics, plots, latency benchmark
    │   └── experiments/         # paper experiments: runner, adapters, analysis
    ├── config/localization.yaml
    ├── config/scenarios/        # disturbance scenarios
    ├── launch/                  # localization, collect, demo (side-by-side in Gazebo)
    └── test/
experiments/paper.yaml           # comparison / ablation / sensitivity studies
scripts/collect.sh               # dataset collection over world seeds
```

## Data flow

```
                      ┌──────────────────────┐  /disturbed/*   ┌────────────┐
sim ─► /imu          │ disturbance_injector │ ──────────────► │ esekf_node │ ─► /odometry/filtered
       /odom ───────► │  (only with scenario)│                 └────────────┘    TF odom→base_link
       /gps/fix       └──────────────────────┘                       ▲
                                │ /disturbance/active (labels)       │ /mamba/adaptive_noise
                                ▼                                    │ (scales Q, R_wheel)
                                                              ┌────────────┐
       /cmd_vel ────────────────────────────────────────────► │ mamba_node │
                                                              └────────────┘
```

`mamba_node` predicts the next IMU and wheel readings from a history of commands
and sensor readings, and turns the smoothed normalised error into scale factors:
IMU mismatch inflates the process noise, wheel mismatch inflates the wheel
measurement noise. Without injection the estimator reads the sensor topics directly.

## Simulation

`mamba_ekf_sim` generates seeded fractal-terrain worlds with low-friction slip zones and
spawns a differential-drive robot with IMU (100 Hz), GPS (10 Hz) and wheel-encoder
odometry (50 Hz, from the DiffDrive plugin). The ROS ↔ Gazebo bridge provides:

| Topic                | Type                       | Used fields / notes |
|----------------------|----------------------------|---------------------|
| `/imu`               | `sensor_msgs/Imu`          | orientation, angular velocity, linear acceleration |
| `/odom`              | `nav_msgs/Odometry`        | `twist.twist.linear.x`, `twist.twist.angular.z` (encoders: slip shows here) |
| `/gps/fix`           | `sensor_msgs/NavSatFix`    | lat/lon, `status`; covariance is UNKNOWN, so `gps_std` is used |
| `/cmd_vel`           | `geometry_msgs/Twist`      | from the `drive` node; model input |
| `/ground_truth/pose` | `geometry_msgs/PoseStamped`| evaluation only (Gazebo world frame: x east, y north) |
| `/clock`             | `rosgraph_msgs/Clock`      | all nodes run on sim time |

The terrain is not flat but the filter is planar, so every IMU reading goes through
[imu.py](src/mamba_ekf/mamba_ekf/imu.py): the IMU attitude removes gravity from the forward
acceleration (g·sin(pitch), 1.7 m/s² at 10°) and converts body rates to the heading rate.
The nodes and `bag_to_npz` do this identically (`imu_gravity_compensation`, default on).

Sensor noise is set in [model.sdf](src/mamba_ekf_sim/models/diff_bot/model.sdf): gyro
0.005 rad/s white + 0.002 rad/s per-run bias, accelerometer 0.05 m/s² + 0.05 m/s² bias,
GPS 1 m horizontal (DiffDrive encoder odometry has no noise model; its errors come from
slip). The ESEKF's nominal noise in `localization.yaml` should be derived from these specs,
plus margin for the planar model's error on rough terrain.

Slip zones are physical disturbances: `bag_to_npz --world worlds/terrain_<seed>.json`
labels the time the robot spends on one (from ground truth) as `wheel_slip`, exactly like
an injected event.

## Environments

Two Python environments, split by what needs ROS:

| environment          | used for                                                   | PyTorch | Mamba backend               |
|----------------------|------------------------------------------------------------|---------|-----------------------------|
| pixi `default`       | Gazebo, data collection, `bag_to_npz`, live nodes and demo | CPU     | `ref` (pure PyTorch)        |
| system Python        | training, experiments, offline evaluation, benchmarks      | CUDA    | `cuda` (mamba_ssm) or `ref` |

The ROS side (robostack) is Python 3.12; training and experiments are ROS-free and run
under the system Python through [scripts/py.sh](scripts/py.sh), which needs PyTorch
with CUDA, `mamba_ssm`, numpy, scipy, pandas, matplotlib and pyyaml installed there
(set `MAMBA_EKF_PYTHON` to use another interpreter). Checkpoints and `.npz`
recordings are interchangeable between the two, so a model trained on the GPU runs in
the CPU-only live nodes (streaming inference is about 0.5 ms per tick on a laptop
CPU). `pixi run` / `pixi shell` source the colcon workspace in `install/default`.

```bash
pixi run build
pixi run test                             # ROS side; GPU tests are skipped (CPU PyTorch)
scripts/py.sh pytest src/mamba_ekf/test   # full suite on the system Python, GPU included
pixi shell                                # workspace is sourced; ros2 run ... works
```

## Experiment workflow

1. **Collect data**: one generated world and one seeded random-driving run per seed,
   headless, recorded on sim time and converted to `data/<split>/run_<seed>.npz`.
   Seeds (terrains) must differ between splits:
   ```bash
   scripts/collect.sh train 0   20 300 -- --num-slip-zones 0   # nominal driving
   scripts/collect.sh tune  100  5 300 -- --num-slip-zones 0   # hyperparameter selection
   scripts/collect.sh eval  200 10 300 -- --num-slip-zones 0   # disturbances injected offline
   scripts/collect.sh eval_slip 300 10 300                     # physical slip zones, labelled
   ```
   A single run: `ros2 launch mamba_ekf collect.launch.py world:=$PWD/worlds/terrain_7.sdf
   seed:=7 duration:=300 bag_out:=bags/run_7` (`headless:=false` shows the GUI,
   `scenario:=wheel_slip` also injects online and records `/disturbed/*`).
2. **Train** the dynamics model (windows overlapping labelled disturbances are skipped):
   ```bash
   scripts/py.sh train_dynamics data/train/*.npz -o models/dynamics.pt
   ```
3. **Run live** next to the simulator, optionally with a scenario from
   [config/scenarios](src/mamba_ekf/config/scenarios) (`wheel_slip`, `gps_degradation`,
   `sensor_faults`, `mixed`, `slip_in_gps_outage`) or your own YAML:
   ```bash
   ros2 launch mamba_ekf_sim sim.launch.py world:=$PWD/worlds/terrain_7.sdf
   ros2 launch mamba_ekf localization.launch.py model_path:=models/dynamics.pt scenario:=wheel_slip
   ```
   **Side-by-side demo**: Gazebo GUI plus RViz with the ground-truth path (green), the
   fixed-noise ESEKF (red) and the Mamba-adaptive ESEKF (blue). Both filters get the same
   disturbed sensors; live errors, noise scales and active disturbances float above the
   robot. Both use the world's GPS datum, so no alignment is needed:
   ```bash
   ros2 launch mamba_ekf demo.launch.py world:=$PWD/worlds/demo/terrain_900.sdf \
       model_path:=$PWD/models/dynamics.pt scenario:=slip_in_gps_outage seed:=3
   ```
   (`duration:=150` s by default, `bag_out:=bags/demo/run` records it, `headless:=true
   rviz:=false` for a batch run.)
4. **Evaluate** baseline vs adaptive offline on identical inputs (table, `metrics.json`,
   per-run plots):
   ```bash
   scripts/py.sh evaluate_localization data/eval_slip/*.npz --model models/dynamics.pt -o results/
   ```
5. **Check inference cost** on the target hardware (e.g. the Raspberry Pi):
   ```bash
   scripts/py.sh benchmark_model --model models/dynamics.pt --device cpu --threads 1
   ```
   Use `mode:=stream` (O(1) recurrent step per tick) when window mode is too slow.

### Metrics

| Metric               | Definition |
|----------------------|------------|
| RMSE / max / yaw     | position and heading error against ground truth over the run |
| nominal RMSE         | outside disturbances and `--post-window` seconds after them |
| peak error           | max error during a disturbance and its aftermath |
| recovery time        | after a disturbance ends, time until error stays ≤ max(2 × pre-disturbance RMSE, 0.5 m) for 1 s |
| detection latency    | after a disturbance starts, time until noise inflation is sustained for 0.5 s |
| false-alarm rate     | fraction of undisturbed ticks with inflated noise |
| latency / RT factor  | Mamba inference time per tick; total compute time ÷ run duration |

The thresholds (`post_window`, recovery factor/floor/hold, detection hold, alignment) are
choices set in `evaluation.metrics` of the experiment file and listed in every report.
Offline replay drives the same `Localizer` and `MambaMonitor` code as the ROS nodes,
so the baseline and the adaptive filter see identical inputs.

## Paper experiments

[experiments/paper.yaml](experiments/paper.yaml) defines every study; one command trains,
tunes, evaluates, benchmarks and analyses it (stages `train → tune → eval → latency →
analyze`):

```bash
scripts/py.sh run_experiment experiments/paper.yaml -o results/paper
scripts/py.sh analyze_experiment results/paper          # re-run the analysis only
```

The worker count defaults to what free memory allows (about 1.5 GB per worker, 4 GB kept
free); `-j` overrides it.

**Studies**

| Study            | Question | Methods |
|------------------|----------|---------|
| `comparison`     | Is it better than existing approaches? | ESEKF, robust χ² ESEKF, NIS-adaptive, IAE (Mohamed & Schwarz 1999), Sage–Husa (classical); MLP / TCN / GRU / LSTM / Transformer in place of Mamba (learned); Mamba + NIS-GPS hybrid; oracle upper bound |
| `ablation`       | What does each component contribute? | w/o IMU adaptation, w/o wheel adaptation, w/o smoothing, w/o command input, w/o wheel input, streaming inference |
| `context_length` | Does long temporal context help (the core claim)? | history window L = 10 … 200 |
| `model_size`, `state_size` | Capacity | d = 16 … 128, N = 4 … 64 |
| `threshold`      | Sensitivity of the mismatch → noise mapping | τ = 1.5 … 5 |

**Baselines.** IAE estimates each sensor's full R from the windowed sample innovation
covariance, R̂ = C − HPHᵀ; Sage–Husa updates R recursively with forgetting factor b. Both
replace the nominal R and are safeguarded (symmetrised, eigenvalues clipped to
[0.1, 100] × the nominal range). The NIS baseline uses the same threshold/gain law as the
learned detector, so it differs from our method only in the anomaly signal.

**Tuning.** Every method with a `tune` grid is grid-searched on `data.tune` (recordings
disjoint from evaluation; overlap is an error) with `tuning.injection_seeds`, minimising
`tuning.objective`. All learned detectors share one grid, and the classical baselines get
grids of comparable size, so no method is tuned more carefully. The selected values are in
`tuning/*.json` and the report; the fixed ESEKF's nominal noise is not tuned.

**Multi-seed protocol.** Each learned model is trained with every seed in `training.seeds`.
Evaluation episodes are every clean evaluation recording × scenario × injection seed
(`evaluation.injection_seeds`), plus the clean runs themselves. Disturbances are injected
offline with the same code as the `disturbance_injector` node, so a few simulator runs
give many independent episodes. Valid while the robot's driving does not react to the
estimate; for closed-loop runs, inject online and list the bags under `data.eval_disturbed`.

**Statistics** (in `results/<name>/analysis/`): episodes from one recording share its
trajectory and terrain and are not independent, so the statistical unit is the **recording**
(`analysis.unit`). Learned methods are averaged over training seeds (`seed_std` reports
their spread), then episodes are averaged per recording. Each table cell is mean ± std
over recordings with a 95 % cluster-bootstrap CI in `summary.csv`. Comparisons against each
study's reference method use paired two-sided exact Wilcoxon signed-rank tests over
recordings with Holm–Bonferroni correction, the matched-pairs rank-biserial correlation as
the effect size, and the win rate (`significance.csv`). With N recordings the smallest
attainable p is 2/2ᴺ: N ≥ 6 is needed for p < 0.05 at all, and the report warns when a
test cannot reach significance. Outputs: `report.md`, LaTeX tables in `tables/` (need the `booktabs` and
`graphicx` packages; wide tables use `table*`), PDF/PNG
figures (per-scenario bars with CIs, sweep curves, accuracy vs CPU latency) in `figures/`,
and per-tick latency and parameter counts in `latency.json`.

**Caching.** Checkpoints and per-run results are keyed by a hash of their definition (and
the training data). Rerunning resumes where it stopped and recomputes only what changed.

Learned models in evaluation run in batched offline mode: predictions depend only on
sensor data, never on the filter state, so a whole recording is predicted at once. A test
checks this against tick-by-tick inference. Latency is measured separately, per tick.

Single models can also be trained by hand:
`scripts/py.sh train_dynamics data/train/*.npz --arch gru --seed 1 -o models/gru_s1.pt`
(`--arch` ∈ mamba, gru, lstm, transformer, tcn, mlp; `--drop-features cmd_v,cmd_w` for
input ablations).
