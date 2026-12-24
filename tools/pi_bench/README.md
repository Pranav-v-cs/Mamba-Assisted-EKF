# Detector latency benchmark for the Raspberry Pi 3B+

Measures the per-tick latency of the learned mismatch detectors on the robot's
computer: each bundled checkpoint (one per architecture, training seed 0) in window
and stream mode, plus a latency-vs-window-length sweep (L = 25 ... 400) with randomly
initialised models of the same sizes, with 1 torch thread and with all 4 cores. It
also logs CPU frequency, SoC temperature and `vcgencmd get_throttled` while it runs.
Output: one JSON file.

Needs only Python 3.10+, numpy and CPU PyTorch. No ROS and no `mamba_ssm`: Mamba
runs on its pure-PyTorch reference backend, exactly as in the live node on a CPU.

Assumes 64-bit Raspberry Pi OS (Bookworm, Python 3.11, `uname -m` = `aarch64`).
PyTorch publishes no wheels for 32-bit ARM.

## 1. Copy the bundle to the Pi

On the laptop:

    scripts/py.sh pi_bundle results/paper_motor -o pi_bench.tar.gz
    scp pi_bench.tar.gz pi@raspberrypi.local:~

On the Pi:

    tar xzf pi_bench.tar.gz        # creates ~/pi_bench
    cd ~/pi_bench

## 2. Install numpy and PyTorch (once)

1 GB of RAM is tight for installing the PyTorch wheel. Enlarge the swap file first
(Bookworm uses dphys-swapfile):

    sudo dphys-swapfile swapoff
    sudo sed -i 's/^CONF_SWAPSIZE=.*/CONF_SWAPSIZE=2048/' /etc/dphys-swapfile
    sudo dphys-swapfile setup
    sudo dphys-swapfile swapon

Then install into a virtual environment. On aarch64 the PyPI `torch` wheel is the
CPU build:

    sudo apt update && sudo apt install -y python3-venv python3-pip
    python3 -m venv ~/pibench-venv
    source ~/pibench-venv/bin/activate
    pip install --upgrade pip
    pip install --no-cache-dir numpy torch
    python -c "import torch, numpy; print(torch.__version__, numpy.__version__)"

If `import torch` fails with `Illegal instruction`, that torch release was built
for newer ARM cores than the Pi 3's Cortex-A53. Install an older release instead,
e.g. `pip install --no-cache-dir "torch<2.5"`, and record the version you used
(it is also saved in the JSON).

## 3. Run

Close other programs, use the official 5.1 V / 2.5 A power supply, and give the
board a heatsink or fan: under-voltage or thermal throttling makes the numbers
pessimistic (the JSON records both).

    source ~/pibench-venv/bin/activate
    cd ~/pi_bench
    python3 pi_bench.py --quick -o /tmp/pi_quick.json      # smoke test, about a minute
    python3 pi_bench.py -o pi_bench_$(hostname).json       # full run, at most ~18 min

The full run prints its case count and estimated time first. Every case gets at most
`--max-seconds` (default 4 s) of measurement after `--warmup` ticks, shrunk
automatically so the total stays within `--budget-min` (default 18 min). Other
options: `--iters`, `--windows`, `--threads 1 all`, `--archs mamba gru`,
`--no-sweep`. See `python3 pi_bench.py --help`.

## 4. Bring the result back

On the laptop:

    scp pi@raspberrypi.local:~/pi_bench/pi_bench_*.json results/paper_motor/pi_bench.json
    scripts/py.sh analyze_experiment results/paper_motor

The analysis then adds `figures/pi_latency_window.{pdf,png}` (latency vs window
length per architecture and mode), `tables/pi_latency.tex` (checkpoint latencies)
and a section in `report.md`.

## What is measured

Each tick goes through `MambaMonitor.push`, as in the live `mamba_node`: feature
normalisation, the model (window mode: the whole history window; stream mode: one
recurrent step) and the mismatch detector. Latency statistics (mean, p50, p95, p99,
max) exclude the warm-up ticks. `rss_mb` is the process's resident memory after a
case and `peak_rss_mb` its high-water mark so far (cumulative over the run).
Transformer, TCN and MLP have no stream mode. The tick budget at the 20 Hz feature
rate is 50 ms.
