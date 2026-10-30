#!/usr/bin/env bash
# Side-by-side demo (ESEKF vs Mamba-AESEKF) in Gazebo + RViz with a working GL setup.
#
#   pixi run -e cuda bash scripts/demo.sh worlds/eval/terrain_211.sdf 211 [extra launch args]
#
# Renders on the NVIDIA GPU when there is one (PRIME offload: the integrated GPU's GLX
# fails under XWayland here) and keeps ROS 2 / Gazebo traffic on loopback.
set -euo pipefail
world=${1:?world sdf}; seed=${2:-0}; shift $(( $# < 2 ? $# : 2 ))
here=$(cd "$(dirname "$0")" && pwd)
if command -v nvidia-smi >/dev/null && nvidia-smi -L >/dev/null 2>&1; then
  export __NV_PRIME_RENDER_OFFLOAD=1 __GLX_VENDOR_LIBRARY_NAME=nvidia
fi
export CYCLONEDDS_URI=${CYCLONEDDS_URI:-file://$here/cyclonedds_localhost.xml}
export GZ_IP=${GZ_IP:-127.0.0.1} GZ_PARTITION=${GZ_PARTITION:-demo}
exec ros2 launch mamba_ekf demo.launch.py world:="$(realpath "$world")" seed:="$seed" \
    model_path:="$(realpath "${MODEL:-models/dynamics.pt}")" \
    scenario:="${SCENARIO:-slip_in_gps_outage}" "$@"
