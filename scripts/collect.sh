#!/usr/bin/env bash
# Collect a dataset split: one generated world + one driving run per seed.
#
#   scripts/collect.sh <split> <first_seed> <count> [duration_s] [-- generate_world args]
#
#   scripts/collect.sh train 0   20 300 -- --num-slip-zones 0   # nominal driving
#   scripts/collect.sh tune  100  5 300 -- --num-slip-zones 0   # disturbances injected offline
#   scripts/collect.sh eval  200 10 300 -- --num-slip-zones 0
#   scripts/collect.sh eval_slip 300 10 300                     # physical slip zones, labelled
#
# Writes worlds/<split>/, bags/<split>/run_<seed> and data/<split>/run_<seed>.npz. Seeds
# must not overlap between splits (each seed is a different terrain). Set
# SCENARIO=<name> to also inject a scenario online (recorded under /disturbed).
# Set DRIVE_PROFILE=aggressive for the manoeuvre stress test (default: nominal).
# BASE=ideal|motor|rosario picks the robot base (default ideal); the Rosario-dataset
# robot goes with DRIVE_PROFILE=rosario (crop rows and headland turns; pass
# `-- --size 150 --amplitude 1` so the ~100 m rows fit on near-flat ground like the
# Rosario soybean field; the default 4 m hills stall it), and its IMU is converted like the Rosario
# dataset's (bag_to_npz --imu-model rosario: no orientation, field vibration added).
# Runs are sequential: one simulator at a time. For parallel collection start several
# copies on disjoint seeds, each with its own ROS_DOMAIN_ID and GZ_PARTITION.
# ROS 2 and Gazebo traffic stays on loopback (a network change mid-run loses messages);
# bag_to_npz rejects recordings with gaps, so a failed seed is redone on the next call.
set -euo pipefail
export CYCLONEDDS_URI=${CYCLONEDDS_URI:-file://$(cd "$(dirname "$0")" && pwd)/cyclonedds_localhost.xml}
export GZ_IP=${GZ_IP:-127.0.0.1}

split=${1:?split}; first=${2:?first seed}; count=${3:?count}; duration=${4:-300}
shift $(( $# < 4 ? $# : 4 ))
[[ "${1:-}" == "--" ]] && shift
gen_args=("$@")

worlds="worlds/$split"; bags="bags/$split"; data="data/$split"
mkdir -p "$worlds" "$bags" "$data"

# A simulator left over from an aborted run would serve its old world to this run's
# nodes (same partition): refuse instead of silently recording the wrong world.
stray=$(pgrep -f "gz sim -s" || true)
if [[ -n "$stray" && -z "${GZ_PARTITION:-}" ]]; then
  echo "a Gazebo server is already running (pid $stray); stop it or set GZ_PARTITION" >&2
  exit 1
fi

for (( seed = first; seed < first + count; seed++ )); do
  bag="$bags/run_$seed"
  if [[ -f "$data/run_$seed.npz" ]]; then echo "skip seed $seed (exists)"; continue; fi
  rm -rf "$bag"
  ros2 run mamba_ekf_sim generate_world --seed "$seed" --output-dir "$worlds" "${gen_args[@]}"
  extra=(); prefix=()
  if [[ -n "${SCENARIO:-}" ]]; then extra=(scenario:="$SCENARIO"); prefix=(--prefix /disturbed); fi
  ros2 launch mamba_ekf collect.launch.py world:="$PWD/$worlds/terrain_$seed.sdf" \
      seed:="$seed" duration:="$duration" bag_out:="$bag" \
      drive_profile:="${DRIVE_PROFILE:-nominal}" base:="${BASE:-ideal}" "${extra[@]}"
  imu=(); [[ "${BASE:-ideal}" == rosario ]] && imu=(--imu-model rosario)
  ros2 run mamba_ekf bag_to_npz "$bag" -o "$data" --world "$worlds/terrain_$seed.json" "${prefix[@]}" "${imu[@]}"
done
