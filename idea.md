# Mamba-Assisted Adaptive State Estimation for Robust Robot Localization

**Team 5** — Kanishkamithra R (715523104022), Pranav V (715523104039), Sandeep S (715523104044)
**Guide:** Dr. M. Karthigha, Assistant Professor (Selection Grade), Dept. of CSE

## Problem

Autonomous mobile robots localize by fusing IMU, wheel encoder, and GPS data. Traditional Error-State Extended Kalman Filters (ESEKF) work well under normal conditions but degrade when the robot hits wheel slip, sensor faults, vibration, GPS degradation, changing terrain, or payload shifts — because they assume consistent motion/sensor characteristics and only react to instantaneous residuals, not longer-term behavioral drift.

## Proposed Idea

Combine a **Mamba-based latent dynamics model** with an **Error-State EKF**:

- The Mamba model learns normal temporal motion patterns from historical sensor + control data (long-range sequence modeling, linear-time complexity).
- At runtime, it predicts expected robot behavior and compares it against observations to detect **model mismatch** (a proxy for disturbances).
- This mismatch signal adaptively tunes the ESEKF (e.g., noise covariances), so the filter responds faster and more accurately to disturbances than a fixed-parameter EKF — while keeping the EKF as the interpretable, physically-grounded estimator.

### System Modules
1. Multi-Sensor Data Acquisition (IMU, wheel encoder, GPS)
2. Temporal History Buffer
3. Mamba-Based Latent Dynamics Model
4. Model Mismatch Detection Module
5. Adaptive Error-State EKF
6. Localization Output

## Research Gap

- Adaptive Kalman filtering typically reacts to instantaneous residuals only, ignoring long-term temporal behavior.
- World/latent-dynamics models are usually applied to planning/control, not adaptive localization.
- Mamba's efficient long-sequence modeling has not been applied to adaptive multi-sensor localization.

## Objectives

1. Build a real-time multi-sensor (IMU + wheel encoder + GPS) localization framework.
2. Design/train a Mamba-based latent dynamics model on historical sensor + control data.
3. Detect and quantify model mismatch under wheel slip, sensor faults, GPS degradation, vibration, terrain changes via prediction error.
4. Benchmark against conventional localization on accuracy, robustness, recovery, and compute efficiency.

## Methodology / Tech Stack

- **Dev:** Python, PyTorch, ROS 2 Humble, Ubuntu 22.04
- **Phase 1 (Simulation):** ROS 2 + Gazebo with simulated IMU/encoder/GPS data
- **Phase 2 (Real robot):** Raspberry Pi + IMU + wheel encoders + GPS
- **Evaluation metrics:** Position RMSE, orientation error, recovery time after disturbance, inference latency, compute resource usage

## Expected Outcomes

- Hybrid localization framework (Mamba + Adaptive ESEKF), real-time, validated in simulation and (optionally) on a mobile robot.
- Faster disturbance detection, better accuracy under slip/GPS degradation/sensor anomalies, more adaptable than fixed-parameter EKF.
- Deliverables: adaptive localization framework, trained Mamba latent dynamics model, simulation/experimental setup, comparative evaluation, documentation/paper, final demo.

## Target Applications

Autonomous mobile robots, warehouse/logistics robots, agricultural robots, delivery robots, AGVs.
