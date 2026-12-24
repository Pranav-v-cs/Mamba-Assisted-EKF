#!/usr/bin/env python3
"""Run scripts/collect.sh for many (split, seed) jobs in parallel, sized to free memory.

    pixi run python scripts/collect_parallel.py --slots 5 --log-dir logs_collect/motor \\
        train_motor:0-31:--num-slip-zones=0 tune_motor:100-104:--num-slip-zones=0 \\
        eval_motor:200-219:--num-slip-zones=0 eval_slip_motor:300-319

Each job spec is <split>:<first>-<last>[:<generate_world args, comma-separated>]. Every
job is one simulator (Gazebo + ROS nodes, ~1.5 GB); a job starts only when a slot is
free, MemAvailable leaves --reserve-mb after the job's estimate, and --stagger seconds
have passed since the last start. Each slot gets its own ROS_DOMAIN_ID (40 + slot) and
GZ_PARTITION, so parallel simulators do not see each other. Environment variables such
as BASE=motor or DRIVE_PROFILE are passed through to collect.sh. Seeds whose .npz
already exists are skipped by collect.sh, so rerunning resumes.
"""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def mem_available_mb() -> int:
    for line in Path('/proc/meminfo').read_text().splitlines():
        if line.startswith('MemAvailable:'):
            return int(line.split()[1]) // 1024
    raise RuntimeError('MemAvailable not in /proc/meminfo')


def parse_jobs(specs: list[str]) -> list[tuple[str, int, list[str]]]:
    jobs = []
    for spec in specs:
        parts = spec.split(':', 2)
        split, seeds = parts[0], parts[1]
        gen = parts[2].split(',') if len(parts) == 3 and parts[2] else []
        gen = [a for g in gen for a in g.split('=', 1)]          # --flag=value -> --flag value
        first, _, last = seeds.partition('-')
        for seed in range(int(first), int(last or first) + 1):
            jobs.append((split, seed, gen))
    return jobs


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('jobs', nargs='+')
    # Measured 2026-12-24 (Rosario base): one simulator job is ~0.45 GB PSS (Gazebo
    # 140 MB, four Python nodes ~50 MB each, bridge, recorder) and ~1.3 CPU threads.
    ap.add_argument('--slots', type=int, default=max(1, (os.cpu_count() or 4) // 2))
    ap.add_argument('--duration', type=float, default=300.0)
    ap.add_argument('--job-mb', type=int, default=700, help='memory estimate per job')
    ap.add_argument('--reserve-mb', type=int, default=3000,
                    help='MemAvailable to keep free after starting a job')
    ap.add_argument('--stagger', type=float, default=20.0, help='seconds between starts')
    ap.add_argument('--log-dir', default='logs_collect/parallel')
    args = ap.parse_args()

    log_dir = ROOT / args.log_dir
    log_dir.mkdir(parents=True, exist_ok=True)
    sched = open(log_dir / 'scheduler.log', 'a', buffering=1)

    def log(msg):
        line = f'{time.strftime("%H:%M:%S")} {msg}'
        print(line, flush=True)
        sched.write(line + '\n')

    queue = [j for j in parse_jobs(args.jobs)
             if not (ROOT / 'data' / j[0] / f'run_{j[1]}.npz').exists()]
    log(f'{len(queue)} jobs queued, MemAvailable {mem_available_mb()} MB, '
        f'slots {args.slots}, env BASE={os.environ.get("BASE", "ideal")}')
    running: dict[int, tuple] = {}            # slot -> (proc, split, seed, start)
    failed, done, last_start = [], 0, 0.0
    while queue or running:
        for slot, (proc, split, seed, start) in list(running.items()):
            if proc.poll() is None:
                continue
            del running[slot]
            ok = proc.returncode == 0 and (ROOT / 'data' / split / f'run_{seed}.npz').exists()
            done += 1
            if not ok:
                failed.append((split, seed))
            log(f'{"done" if ok else "FAILED"} {split} {seed} in {time.time() - start:.0f}s '
                f'(exit {proc.returncode}; {done} finished, {len(queue)} queued)')
        free = [s for s in range(1, args.slots + 1) if s not in running]
        mem = mem_available_mb()
        if (queue and free and time.time() - last_start >= args.stagger
                and mem - args.job_mb >= args.reserve_mb):
            split, seed, gen = queue.pop(0)
            slot = free[0]
            env = {**os.environ, 'ROS_DOMAIN_ID': str(40 + slot),
                   'GZ_PARTITION': f'collect_slot{slot}'}
            # inside `pixi run` already: skip a second pixi process per job (~150 MB)
            prefix = [] if os.environ.get('PIXI_ENVIRONMENT_NAME') else ['pixi', 'run']
            cmd = prefix + ['bash', 'scripts/collect.sh', split, str(seed), '1',
                            str(args.duration)] + (['--', *gen] if gen else [])
            out = open(log_dir / f'{split}_{seed}.log', 'w')
            proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=out,
                                    stderr=subprocess.STDOUT)
            running[slot] = (proc, split, seed, time.time())
            last_start = time.time()
            log(f'start {split} {seed} slot {slot} (running {len(running)}, '
                f'MemAvailable {mem} MB)')
        time.sleep(5)
    log(f'all done: {done} finished, {len(failed)} failed {failed}')
    sys.exit(1 if failed else 0)


if __name__ == '__main__':
    main()
