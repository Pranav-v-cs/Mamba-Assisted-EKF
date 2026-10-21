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
# Runs are sequential: one simulator at a time.
set -euo pipefail

split=${1:?split}; first=${2:?first seed}; count=${3:?count}; duration=${4:-300}
shift $(( $# < 4 ? $# : 4 ))
[[ "${1:-}" == "--" ]] && shift
gen_args=("$@")

worlds="worlds/$split"; bags="bags/$split"; data="data/$split"
mkdir -p "$worlds" "$bags" "$data"

for (( seed = first; seed < first + count; seed++ )); do
  bag="$bags/run_$seed"
  if [[ -f "$data/run_$seed.npz" ]]; then echo "skip seed $seed (exists)"; continue; fi
  rm -rf "$bag"
  ros2 run mamba_ekf_sim generate_world --seed "$seed" --output-dir "$worlds" "${gen_args[@]}"
  extra=(); prefix=()
  if [[ -n "${SCENARIO:-}" ]]; then extra=(scenario:="$SCENARIO"); prefix=(--prefix /disturbed); fi
  ros2 launch mamba_ekf collect.launch.py world:="$PWD/$worlds/terrain_$seed.sdf" \
      seed:="$seed" duration:="$duration" bag_out:="$bag" "${extra[@]}"
  ros2 run mamba_ekf bag_to_npz "$bag" -o "$data" --world "$worlds/terrain_$seed.json" "${prefix[@]}"
done
