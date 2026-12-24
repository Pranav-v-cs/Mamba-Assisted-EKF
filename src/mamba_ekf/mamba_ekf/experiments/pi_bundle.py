"""Pack the Raspberry Pi latency benchmark: script, model code and checkpoints.

    scripts/py.sh pi_bundle results/paper_motor -o pi_bench.tar.gz

The archive unpacks to ``pi_bench/`` with tools/pi_bench/pi_bench.py, its README, the
model code it imports (mamba_ekf/{features,mismatch,monitor,monitor_meta}.py and models/; numpy +
torch only), one checkpoint per architecture (training seed 0, current config hash;
the model the comparison study uses for that architecture) and a manifest.json.
"""

import argparse
import io
import json
import tarfile
import time
from pathlib import Path

from mamba_ekf.experiments.config import load_experiment, method_models

PACKAGE = Path(__file__).resolve().parents[1]                  # .../mamba_ekf (package)
TOOLS = Path(__file__).resolve().parents[4] / 'tools' / 'pi_bench'
SOURCES = ['__init__.py', 'features.py', 'mismatch.py', 'monitor.py', 'monitor_meta.py',
           'models/*.py']


def models_per_arch(exp) -> dict[str, str]:
    """arch -> model name: the comparison study's model of that arch, else the first
    model of that arch used by any study."""
    names = []
    for study in sorted(exp.studies.values(), key=lambda s: s.name != 'comparison'):
        for m in study.methods:
            names += [n for n in method_models(exp.methods[m]) if n not in names]
    out = {}
    for name in names:
        out.setdefault(exp.models[name]['arch'], name)
    return out


def build_bundle(results, out_file, config=None, seed=0, log=print) -> dict:
    from mamba_ekf.experiments.runner import model_path
    results = Path(results)
    if config is None:
        pointer = results / 'config_path.txt'
        if not pointer.exists():
            raise SystemExit('pass --config (no config_path.txt in the results directory)')
        config = pointer.read_text().strip()
    exp = load_experiment(config)
    if not (TOOLS / 'pi_bench.py').exists():
        raise SystemExit(f'{TOOLS / "pi_bench.py"} not found (needs the source tree)')
    if seed not in exp.train_seeds:
        log(f'[pi_bundle] WARNING: seed {seed} not in training seeds {exp.train_seeds}')
    manifest = {'created': time.strftime('%Y-%m-%d %H:%M:%S'), 'experiment': exp.name,
                'results': str(results.resolve()), 'seed': seed, 'checkpoints': []}
    ckpts = []
    for arch, name in sorted(models_per_arch(exp).items()):
        path = model_path(results, exp, name, seed)
        if not path.exists():
            log(f'[pi_bundle] WARNING: no checkpoint for {arch} ({path.name}); skipped')
            continue
        ckpts.append((f'{name}.pt', path))
        manifest['checkpoints'].append({'file': f'{name}.pt', 'model': name, 'arch': arch,
                                        'config_hash': exp.model_hash(name),
                                        'window': exp.models[name]['window'],
                                        'source': path.name})
    if not ckpts:
        raise SystemExit(f'no checkpoints with seed {seed} under {results / "models"} '
                         '(run the train stage)')

    out_file = Path(out_file)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(out_file, 'w:gz') as tar:
        def add_bytes(arcname, data: bytes):
            info = tarfile.TarInfo(f'pi_bench/{arcname}')
            info.size, info.mtime, info.mode = len(data), int(time.time()), 0o644
            tar.addfile(info, io.BytesIO(data))

        tar.add(TOOLS / 'pi_bench.py', 'pi_bench/pi_bench.py')
        tar.add(TOOLS / 'README.md', 'pi_bench/README.md')
        for pattern in SOURCES:
            for src in sorted(PACKAGE.glob(pattern)):
                tar.add(src, f'pi_bench/mamba_ekf/{src.relative_to(PACKAGE)}')
        for arcname, src in ckpts:
            tar.add(src, f'pi_bench/checkpoints/{arcname}')
        add_bytes('manifest.json', json.dumps(manifest, indent=2).encode())
    log(f'[pi_bundle] wrote {out_file} ({out_file.stat().st_size / 1e6:.1f} MB): '
        + ', '.join(c['model'] for c in manifest['checkpoints']))
    return manifest


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('results', help='results directory written by run_experiment')
    ap.add_argument('-o', '--out', default='pi_bench.tar.gz')
    ap.add_argument('--config', help='experiment YAML (default: the one run_experiment used)')
    ap.add_argument('--seed', type=int, default=0, help='training seed of the checkpoints')
    args = ap.parse_args()
    build_bundle(args.results, args.out, args.config, args.seed)


if __name__ == '__main__':
    main()
