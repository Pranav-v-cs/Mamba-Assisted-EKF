#!/usr/bin/env bash
# Run a ROS-free mamba_ekf command with the system Python (CUDA PyTorch + mamba_ssm).
#
#   scripts/py.sh train_dynamics data/train/*.npz -o models/dynamics.pt
#   scripts/py.sh run_experiment experiments/paper.yaml -o results/paper
#   scripts/py.sh pytest src/mamba_ekf/test
#
# The pixi environment is for ROS (Gazebo, data collection, bag_to_npz, live nodes)
# and has CPU-only PyTorch; training and experiments run here on the GPU instead.
# Checkpoints and .npz recordings are interchangeable between the two.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
python=${MAMBA_EKF_PYTHON:-/usr/bin/python}
export PYTHONPATH="$root/src/mamba_ekf${PYTHONPATH:+:$PYTHONPATH}"

declare -A modules=(
  [train_dynamics]=mamba_ekf.training.train
  [evaluate_localization]=mamba_ekf.evaluation.evaluate
  [benchmark_model]=mamba_ekf.evaluation.benchmark
  [run_experiment]=mamba_ekf.experiments.runner
  [analyze_experiment]=mamba_ekf.experiments.analysis
  [rosario_to_npz]=mamba_ekf.datasets.rosario
  [rosario_stats]=mamba_ekf.datasets.stats
  [worked_example]=mamba_ekf.experiments.worked_example
  [pi_bundle]=mamba_ekf.experiments.pi_bundle
)

cmd=${1:-}
if [[ -z "$cmd" ]]; then
  echo "usage: scripts/py.sh {${!modules[*]}|pytest|python} [args...]" >&2
  exit 2
fi
shift
case "$cmd" in
  # Plugin autoload off: a broken platformdirs entry point in user site-packages
  # crashes pytest at startup; the test suite needs no plugins.
  pytest) PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 exec "$python" -m pytest "$@" ;;
  python) exec "$python" "$@" ;;
esac
if [[ -z "${modules[$cmd]:-}" ]]; then
  echo "unknown command '$cmd' (ROS commands such as bag_to_npz run under pixi)" >&2
  exit 2
fi
exec "$python" -m "${modules[$cmd]}" "$@"
