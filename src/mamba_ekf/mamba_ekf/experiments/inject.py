"""Offline disturbance injection: clean Recording + scenario + seed -> disturbed Recording.

Applies the same DisturbanceInjector as the disturbance_injector node, to the
same sensor fields, in message-time order and with scenario time starting at
the first sensor message. One clean simulation run can therefore be evaluated
under many scenarios and random seeds without re-running the simulator.

Disturbances only corrupt sensor readings, so this is equivalent to online
injection as long as the robot's motion does not react to the estimate (open-loop
driving, or a controller using ground truth). For closed-loop effects, inject
online and record.
"""

from dataclasses import replace
from pathlib import Path

import numpy as np
import yaml

from mamba_ekf.disturbances import DisturbanceInjector
from mamba_ekf.recording import LABEL_SEP, Recording

SCENARIO_DIR = Path(__file__).resolve().parents[2] / 'config' / 'scenarios'  # source tree


def load_scenario(spec, search_dirs=()) -> tuple[str, dict]:
    """``spec``: a scenario dict, a YAML path, or a bundled scenario name."""
    if isinstance(spec, dict):
        return spec.get('name', 'custom'), spec
    path = Path(spec)
    if not path.suffix:
        dirs = [*map(Path, search_dirs), SCENARIO_DIR, _share_scenarios()]
        candidates = [d / f'{spec}.yaml' for d in dirs if d is not None]
        path = next((c for c in candidates if c.is_file()), None)
        if path is None:
            raise FileNotFoundError(f'scenario {spec!r} not found in {dirs}')
    with open(path) as f:
        return path.stem, yaml.safe_load(f) or {}


def _share_scenarios():
    try:
        from ament_index_python.packages import get_package_share_directory
        return Path(get_package_share_directory('mamba_ekf')) / 'config' / 'scenarios'
    except Exception:
        return None


def inject(rec: Recording, scenario: dict, seed: int, scenario_name: str = 'custom',
           label_rate_hz: float = 10.0) -> Recording:
    if len(rec.label_t) and any(str(x) for x in rec.labels):
        raise ValueError(f'{rec.name}: already contains disturbance labels; '
                         'offline injection needs a clean recording')
    injector = DisturbanceInjector.from_dict({**scenario, 'seed': seed})
    starts = [s[0] for s in (rec.imu_t, rec.wheel_t, rec.gps_t) if len(s)]
    t0 = min(starts)

    streams = [('imu', rec.imu_t), ('wheel', rec.wheel_t), ('gps', rec.gps_t)]
    times = np.concatenate([t for _, t in streams])
    kinds = np.concatenate([np.full(len(t), k) for k, (_, t) in enumerate(streams)])
    index = np.concatenate([np.arange(len(t)) for _, t in streams])

    imu = rec.imu.copy()
    wheel = rec.wheel.copy()
    gps = rec.gps.copy()
    keep_wheel = np.ones(len(rec.wheel_t), dtype=bool)
    keep_gps = np.ones(len(rec.gps_t), dtype=bool)
    for k in np.lexsort((kinds, times)):
        i, t = index[k], times[k] - t0
        if kinds[k] == 0:
            imu[i] = injector.imu(t, *rec.imu[i])
        elif kinds[k] == 1:
            out = injector.wheel(t, *rec.wheel[i])
            if out is None:
                keep_wheel[i] = False
            else:
                wheel[i] = out
        else:
            out = injector.gps(t, *rec.gps[i])
            if out is None:
                keep_gps[i] = False
            else:
                gps[i] = out

    end = max(s[-1] for s in (rec.imu_t, rec.wheel_t, rec.gps_t) if len(s))
    # the grid runs one step past the last message, so a disturbance that is still
    # active at the end (e.g. a persistent fault) labels every sample it affected
    label_t = np.arange(t0, end + 1.5 / label_rate_hz, 1.0 / label_rate_hz)
    labels = np.array([LABEL_SEP.join(injector.active_names(t - t0)) for t in label_t])
    label_types = np.array([LABEL_SEP.join(injector.active_types(t - t0)) for t in label_t])

    def subset(a, keep):
        return a[keep] if len(a) == len(keep) else a

    return replace(
        rec, imu=imu,
        wheel_t=rec.wheel_t[keep_wheel], wheel=wheel[keep_wheel],
        gps_t=rec.gps_t[keep_gps], gps=gps[keep_gps],
        gps_cov=subset(rec.gps_cov, keep_gps), gps_status=subset(rec.gps_status, keep_gps),
        label_t=label_t, labels=labels, label_types=label_types,
        name=f'{rec.name}+{scenario_name}#s{seed}')
