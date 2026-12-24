#!/usr/bin/env python3
"""Add the world's GPS datum to recordings converted before bag_to_npz stored it.

    scripts/py.sh python scripts/add_gps_datum.py data/*/run_*.npz

For data/<split>/run_<seed>.npz the datum is read from worlds/<split>/terrain_<seed>.json
(override with --worlds). Recordings that already have a datum are left alone.
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src' / 'mamba_ekf'))
from mamba_ekf.recording import Recording  # noqa: E402
from mamba_ekf.world import load_world, world_datum  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('recordings', nargs='+')
    ap.add_argument('--worlds', default='worlds', help='root of worlds/<split>/terrain_<seed>.json')
    ap.add_argument('--force', action='store_true', help='overwrite an existing datum')
    args = ap.parse_args()
    for path in map(Path, args.recordings):
        data = np.load(path, allow_pickle=False)
        has = 'gps_datum' in data and np.isfinite(data['gps_datum']).all()
        if has and not args.force:
            print(f'{path}: already has datum {data["gps_datum"]}, skipped')
            continue
        m = re.fullmatch(r'run_(\d+)', path.stem)
        world = Path(args.worlds) / path.parent.name / f'terrain_{m.group(1)}.json' if m else None
        if world is None or not world.exists():
            print(f'{path}: no world JSON ({world}), skipped')
            continue
        arrays = dict(data)                      # keep features etc. exactly as saved
        arrays['gps_datum'] = world_datum(load_world(world))
        tmp = path.with_suffix('.tmp.npz')
        np.savez_compressed(tmp, **arrays)
        Recording.load(tmp)                       # must still load before replacing
        tmp.replace(path)
        print(f'{path}: datum {arrays["gps_datum"]} from {world}')


if __name__ == '__main__':
    main()
