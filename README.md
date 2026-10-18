# Mamba-Assisted Adaptive ESEKF

Robot localization that fuses IMU, wheel odometry and GPS with an error-state EKF,
and adapts the filter's noise covariances from the prediction error of a Mamba
latent dynamics model. See [idea.md](idea.md) for the project proposal.

## Layout

```
src/
├── mamba_ekf_interfaces/      # AdaptiveNoise.msg (Mamba -> ESEKF noise scales)
└── mamba_ekf/
    ├── mamba_ekf/
    │   ├── esekf.py           # planar ESEKF (ROS-free, unit tested)
    │   ├── mismatch.py        # prediction error -> noise scale factors
    │   ├── features.py        # feature layout shared online/offline
    │   ├── geo.py             # GPS lat/lon -> local ENU
    │   ├── models/            # Mamba dynamics model (CUDA + pure-PyTorch backends)
    │   ├── nodes/             # esekf_node, mamba_node
    │   └── training/          # bag_to_npz, train_dynamics
    ├── config/localization.yaml
    ├── launch/localization.launch.py
    └── test/
```

## Data flow

```
/imu/data, /wheel/odom, /gps/fix ──► esekf_node ──► /odometry/filtered, TF odom→base_link
/imu/data, /wheel/odom, /cmd_vel ──► mamba_node ──► /mamba/adaptive_noise ──┘ (scales Q, R)
```

`mamba_node` keeps a fixed-rate history window, predicts the current IMU and wheel
readings from it, and turns the smoothed normalised error into scale factors:
IMU mismatch inflates the process noise, wheel mismatch inflates the wheel
measurement noise.

## Environments

| env       | platforms        | PyTorch       | Mamba backend            |
|-----------|------------------|---------------|--------------------------|
| `default` | linux, macOS     | CPU           | `ref` (pure PyTorch)     |
| `cuda`    | linux-64 + NVIDIA| CUDA 13       | `cuda` (mamba_ssm) or `ref` |

Checkpoints are interchangeable between backends, so a model trained on a GPU
runs on a CPU-only robot (e.g. a Raspberry Pi).

Both environments share `build/` and `install/`; after switching environments,
run `rm -rf build install` and rebuild.

## Usage

```bash
pixi run -e cuda build
pixi shell -e cuda
source install/setup.bash

# Tests
python -m pytest src/mamba_ekf/test

# 1. Record simulation runs (normal driving) with rosbag2, then convert
ros2 bag record /imu/data /wheel/odom /cmd_vel /gps/fix -o bags/run1
ros2 run mamba_ekf bag_to_npz bags/run1 bags/run2 -o data/ --rate 20

# 2. Train the dynamics model
ros2 run mamba_ekf train_dynamics data/*.npz -o models/dynamics.pt

# 3. Run localization (adaptive), or the fixed-noise baseline
ros2 launch mamba_ekf localization.launch.py model_path:=models/dynamics.pt
ros2 launch mamba_ekf localization.launch.py use_mamba:=false
```

Topic names in `config/localization.yaml` are placeholders until the simulation
is merged. `mamba_node`'s `rate_hz` must match the `--rate` used for training.
