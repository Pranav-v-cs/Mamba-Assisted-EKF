"""Experiment configuration (YAML) and resolution into concrete, hashable specs.

See config/experiments/paper.yaml for a documented example. Paths are resolved
relative to the YAML file. Every model and method resolves to a canonical dict
whose hash names its cached checkpoints and results, so editing a definition
re-runs exactly what it affects.
"""

import copy
import glob
import hashlib
import itertools
import json
from dataclasses import dataclass, field, fields
from pathlib import Path

import yaml

from mamba_ekf.esekf import NoiseParams
from mamba_ekf.evaluation.metrics import MetricParams
from mamba_ekf.localizer import LocalizerParams
from mamba_ekf.gps_check import GpsCheckParams
from mamba_ekf.monitor_meta import MonitorParams
from mamba_ekf.training.config import TrainConfig

# The live filter's configuration (esekf_node parameters). Offline experiments read their
# nominal noise and localizer settings from the same file, so live and offline agree.
FILTER_CONFIG = Path(__file__).resolve().parents[2] / 'config' / 'localization.yaml'

METHOD_TYPES = {'fixed', 'nis', 'iae', 'sage_husa', 'learned', 'oracle', 'combined',
                'estimator'}


def stable_hash(obj, n=10) -> str:
    return hashlib.sha1(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:n]


def default_filter_config() -> Path:
    """The package's config/localization.yaml (source tree, else the installed share)."""
    if FILTER_CONFIG.is_file():
        return FILTER_CONFIG
    try:
        from ament_index_python.packages import get_package_share_directory
        shared = Path(get_package_share_directory('mamba_ekf')) / 'config' / 'localization.yaml'
        if shared.is_file():
            return shared
    except Exception:
        pass
    raise FileNotFoundError(f'filter configuration not found: {FILTER_CONFIG}')


def load_filter_config(path=None) -> dict:
    """Nominal filter settings from a ROS parameter file (``esekf_node.ros__parameters``):
    {'noise': all NoiseParams fields, 'localizer': all LocalizerParams fields}. Fields the
    file does not set keep their dataclass defaults, as in the node."""
    path = Path(path) if path is not None else default_filter_config()
    with open(path) as f:
        raw = yaml.safe_load(f) or {}
    params = (raw.get('esekf_node') or {}).get('ros__parameters')
    if params is None:
        raise ValueError(f'{path}: no esekf_node.ros__parameters section')

    def pick(cls):
        out = {}
        for f in fields(cls):
            value = params.get(f.name, f.default)
            out[f.name] = type(f.default)(value)   # YAML ints for floats, etc.
        return out

    return {'noise': pick(NoiseParams), 'localizer': pick(LocalizerParams), 'path': str(path)}


def _filter_defaults() -> dict:
    return {'noise': {f.name: f.default for f in fields(NoiseParams)},
            'localizer': {f.name: f.default for f in fields(LocalizerParams)}}


def _check_keys(where: str, given: dict, allowed):
    unknown = set(given) - set(allowed)
    if unknown:
        raise ValueError(f'{where}: unknown keys {sorted(unknown)}; allowed {sorted(allowed)}')


@dataclass
class Tuning:
    """Hyperparameter selection on a held-out tuning split (``data.tune``)."""
    scenarios: list
    injection_seeds: list[int]
    include_clean: bool = True
    objective: str = 'rmse_pos'          # minimised: mean over tuning episodes
    max_false_alarm: float | None = None  # optional constraint on the mean false-alarm rate


@dataclass
class AnalysisParams:
    unit: str = 'recording'   # independent unit for statistics: recording | episode
    alpha: float = 0.05
    bootstrap: int = 2000


@dataclass
class Study:
    name: str
    methods: list[str]
    reference: str | None = None
    description: str = ''
    sweep: dict | None = None       # {param: label, values: {method: value}}
    sweeps: list[str] = field(default_factory=list)   # scenario severity sweeps to run


@dataclass
class Experiment:
    name: str
    root: Path
    train_data: list[str]
    eval_data: list[str]                   # clean recordings for offline injection
    eval_disturbed: list[str]              # recordings with online-injected disturbances
    tune_data: list[str]                   # clean recordings for hyperparameter tuning
    scenarios: list
    injection_seeds: list[int]
    include_clean: bool
    init_from_gt: bool
    metric_params: MetricParams
    train_seeds: list[int]
    models: dict[str, dict]                # name -> resolved TrainConfig dict
    methods: dict[str, dict]               # name -> resolved method spec
    studies: dict[str, Study]
    tuning: Tuning | None = None
    analysis: AnalysisParams = field(default_factory=AnalysisParams)
    device: str = 'auto'
    raw: dict = field(default_factory=dict)
    tuned: dict[str, dict] = field(default_factory=dict)   # method -> {path: value}
    # tuned methods for which no candidate met tuning.max_false_alarm (fallback used)
    tuning_unmet: list[str] = field(default_factory=list)
    # severity sweeps: name -> {param, values, injection_seeds, specs: {value: scenario}}
    sweeps: dict[str, dict] = field(default_factory=dict)
    # nominal filter settings shared by all methods ({'noise', 'localizer'}; see
    # load_filter_config), from `filter_config` (default: config/localization.yaml)
    filter: dict = field(default_factory=_filter_defaults)

    @property
    def filter_hash_part(self) -> dict:
        """Filter settings for definition hashes: empty while they equal the dataclass
        defaults, so results cached before the settings came from a file stay valid."""
        f = {'noise': self.filter['noise'], 'localizer': self.filter['localizer']}
        return {} if f == _filter_defaults() else {'filter': f}

    # ------------------------------------------------------------------ hashes
    def model_hash(self, name: str) -> str:
        return stable_hash({**self.models[name], 'seed': None, 'device': None,
                            'data': self.train_data})

    def method_hash(self, name: str) -> str:
        spec = self.methods[name]
        return stable_hash({k: v for k, v in spec.items()
                            if k not in ('label', 'sweep_value', 'tune')}
                           | {'models': {m: self.model_hash(m) for m in method_models(spec)},
                              'init_from_gt': self.init_from_gt}
                           | (self.filter_hash_part if spec['type'] != 'estimator' else {}))

    def tune_hash(self, name: str) -> str:
        """Identifies a tuning result: base definition, grid, tuning data and settings."""
        spec = self.methods[name]
        return stable_hash({'spec': {k: v for k, v in spec.items() if k != 'label'},
                            'models': {m: self.model_hash(m) for m in method_models(spec)},
                            'data': self.tune_data, 'tuning': self.tuning.__dict__,
                            'metrics': self.metric_params.__dict__,
                            'init_from_gt': self.init_from_gt, **self.filter_hash_part})

    def study_methods(self, studies=None) -> list[str]:
        names = []
        for s in self.studies.values():
            if studies is None or s.name in studies:
                names += [m for m in s.methods if m not in names]
        return names


SWEEP_SEP = '@'     # sweep scenario names are '<sweep>@<value>'


def _fill(obj, value):
    """Replace every '{value}' string in a scenario template with ``value``."""
    if isinstance(obj, dict):
        return {k: _fill(v, value) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_fill(v, value) for v in obj]
    return value if obj == '{value}' else obj


def resolve_sweeps(raw: dict) -> dict[str, dict]:
    """``evaluation.sweeps``: name -> {param, template, values[, injection_seeds]}."""
    out = {}
    for name, sw in (raw or {}).items():
        _check_keys(f'sweep {name}', sw, {'param', 'template', 'values', 'injection_seeds'})
        if SWEEP_SEP in name or not sw.get('values'):
            raise ValueError(f'sweep {name}: needs values and a name without {SWEEP_SEP!r}')
        if '{value}' not in json.dumps(sw.get('template', {})):
            raise ValueError(f"sweep {name}: template has no '{{value}}' placeholder")
        specs = {v: {**_fill(sw['template'], v), 'name': f'{name}{SWEEP_SEP}{v}'}
                 for v in sw['values']}
        out[name] = {'param': sw.get('param', name), 'values': list(sw['values']),
                     'injection_seeds': list(sw.get('injection_seeds', [0])), 'specs': specs}
    return out


def tune_grid(spec: dict) -> list[dict]:
    """All {path: value} combinations of a method's ``tune`` grid (empty if none)."""
    grid = spec.get('tune') or {}
    keys = sorted(grid)
    return [dict(zip(keys, values)) for values in itertools.product(*(grid[k] for k in keys))]


def set_path(spec: dict, path: str, value):
    """Set e.g. 'monitor.threshold' or 'parts.0.threshold' in a method spec."""
    *parents, last = path.split('.')
    node = spec
    for key in parents:
        node = node[int(key)] if isinstance(node, list) else node.setdefault(key, {})
    if isinstance(node, list):
        node[int(last)] = value
    else:
        node[last] = value


def with_params(spec: dict, params: dict) -> dict:
    out = copy.deepcopy(spec)
    out.pop('tune', None)
    for path, value in params.items():
        set_path(out, path, value)
    return out


def method_models(spec: dict) -> list[str]:
    if spec['type'] == 'learned':
        return [spec['model']]
    if spec['type'] == 'combined':
        return [m for part in spec['parts'] for m in method_models(part)]
    return []


def _expand_globs(root: Path, patterns) -> list[str]:
    out = []
    for pattern in patterns or []:
        matches = sorted(glob.glob(str(root / pattern)))
        if not matches:
            raise FileNotFoundError(f'no files match {pattern!r} (relative to {root})')
        out += [str(Path(m).resolve()) for m in matches]
    return out


def _resolve_model(name: str, models_raw: dict, defaults: dict, stack=()) -> dict:
    if name in stack:
        raise ValueError(f'model inheritance cycle: {" -> ".join(stack + (name,))}')
    if name not in models_raw:
        raise ValueError(f'unknown model {name!r}')
    raw = copy.deepcopy(models_raw[name])
    base = raw.pop('base', None)
    cfg = (_resolve_model(base, models_raw, defaults, stack + (name,)) if base
           else copy.deepcopy(defaults))
    model_kwargs = {**cfg.get('model', {}), **raw.pop('model', {})}
    cfg.update(raw)
    cfg['model'] = model_kwargs
    _check_keys(f'model {name}', cfg, {f.name for f in fields(TrainConfig)})
    return cfg


def _resolve_method(name: str, raw: dict, methods_raw: dict, models: dict) -> dict:
    spec = copy.deepcopy(raw)
    spec.setdefault('label', name)
    mtype = spec.get('type')
    if mtype not in METHOD_TYPES:
        raise ValueError(f'method {name}: type must be one of {sorted(METHOD_TYPES)}')
    # noise / noise_scale: the filter's nominal noise (NoiseParams overrides, and a
    # factor on every noise parameter, e.g. to study a mis-tuned filter);
    # metrics: per-method MetricParams overrides (e.g. align: se2 for SLAM)
    common = {'type', 'label', 'localizer', 'noise', 'noise_scale', 'metrics', 'sweep_value',
              'tune', 'tuned'}
    allowed = common | {
        'fixed': set(), 'nis': {'sensors', 'ewma_alpha', 'threshold', 'gain', 'max_scale'},
        'iae': {'sensors', 'window', 'min_scale', 'max_scale'},
        'sage_husa': {'sensors', 'b', 'min_scale', 'max_scale'}, 'oracle': {'scale', 'sensors'},
        'learned': {'model', 'monitor', 'groups', 'gps'}, 'combined': {'parts'},
        'estimator': {'estimator', 'params'}}[mtype]
    _check_keys(f'method {name}', spec, allowed)
    _check_keys(f'method {name}.localizer', spec.get('localizer', {}),
                {f.name for f in fields(LocalizerParams)})
    _check_keys(f'method {name}.noise', spec.get('noise', {}),
                {f.name for f in fields(NoiseParams)})
    _check_keys(f'method {name}.metrics', spec.get('metrics', {}),
                {f.name for f in fields(MetricParams)})
    if mtype == 'estimator' and not spec.get('estimator'):
        raise ValueError(f'method {name}: estimator methods need an `estimator` name')
    if mtype == 'learned':
        if spec.get('model') not in models:
            raise ValueError(f'method {name}: unknown model {spec.get("model")!r}')
        _check_keys(f'method {name}.monitor', spec.get('monitor', {}),
                    {f.name for f in fields(MonitorParams)})
        _check_keys(f'method {name}.gps', spec.get('gps', {}),
                    {f.name for f in fields(GpsCheckParams)})
    for path, values in (spec.get('tune') or {}).items():
        root = path.split('.')[0]
        if root not in allowed - {'tune', 'label', 'sweep_value'}:
            raise ValueError(f'method {name}: cannot tune {path!r} ({root!r} is not a '
                             f'parameter of {mtype} methods)')
        if not isinstance(values, list) or not values:
            raise ValueError(f'method {name}: tune.{path} must be a non-empty list')
    if mtype == 'combined':
        parts = []
        for part in spec['parts']:
            if isinstance(part, str):
                part_spec = _resolve_method(part, methods_raw[part], methods_raw, models)
            else:
                part_spec = _resolve_method(f'{name}.part', part, methods_raw, models)
            part_spec.pop('label', None)
            for key in ('localizer', 'noise', 'noise_scale', 'metrics'):
                if part_spec.pop(key, None) is not None:
                    raise ValueError(f'method {name}: set {key} on the combined method')
            parts.append(part_spec)
        spec['parts'] = parts
    return spec


def load_experiment(path: str) -> Experiment:
    path = Path(path).resolve()
    with open(path) as f:
        raw = yaml.safe_load(f)
    root = path.parent
    # top-level keys starting with 'x-' are free for YAML anchors (shared grids etc.)
    _check_keys('experiment', {k: v for k, v in raw.items() if not k.startswith('x-')},
                {'name', 'data', 'evaluation', 'training', 'models', 'methods', 'studies',
                 'device', 'tuning', 'analysis', 'filter_config'})
    data = raw.get('data', {})
    _check_keys('data', data, {'train', 'eval', 'eval_disturbed', 'tune'})
    ev = raw.get('evaluation', {})
    sweeps = resolve_sweeps(ev.get('sweeps'))
    tr = raw.get('training', {})

    defaults = {**{f.name: f.default for f in fields(TrainConfig)
                   if not callable(f.default_factory)},
                'model': {}, 'drop_features': [], **tr.get('defaults', {})}
    defaults.pop('seed', None)
    models = {name: _resolve_model(name, raw.get('models', {}), defaults)
              for name in raw.get('models', {})}
    methods_raw = raw.get('methods', {})
    methods = {name: _resolve_method(name, spec, methods_raw, models)
               for name, spec in methods_raw.items()}

    studies = {}
    for sname, s in (raw.get('studies') or {}).items():
        _check_keys(f'study {sname}', s, {'methods', 'reference', 'description', 'sweep',
                                          'sweeps'})
        missing = [m for m in s['methods'] if m not in methods]
        if missing:
            raise ValueError(f'study {sname}: unknown methods {missing}')
        if s.get('reference') and s['reference'] not in s['methods']:
            raise ValueError(f'study {sname}: reference must be one of its methods')
        unknown = set(s.get('sweeps', [])) - set(sweeps)
        if unknown:
            raise ValueError(f'study {sname}: unknown sweeps {sorted(unknown)}')
        studies[sname] = Study(name=sname, methods=list(s['methods']),
                               sweeps=list(s.get('sweeps', [])),
                               reference=s.get('reference'),
                               description=s.get('description', ''), sweep=s.get('sweep'))

    metric_kwargs = ev.get('metrics', {})
    _check_keys('evaluation.metrics', metric_kwargs, {f.name for f in fields(MetricParams)})

    tune_data = _expand_globs(root, data.get('tune'))
    overlap = set(tune_data) & (set(_expand_globs(root, data.get('eval')))
                                | set(_expand_globs(root, data.get('eval_disturbed'))))
    if overlap:
        raise ValueError(f'tuning and evaluation data overlap: {sorted(overlap)}')
    tuning = None
    if any(spec.get('tune') for spec in methods.values()):
        if not tune_data:
            raise ValueError('methods define tune grids but data.tune is empty')
        tr_raw = dict(raw.get('tuning') or {})
        _check_keys('tuning', tr_raw, {f.name for f in fields(Tuning)})
        tr_raw.setdefault('scenarios', list(ev.get('scenarios', [])))
        tr_raw.setdefault('injection_seeds', list(ev.get('injection_seeds', [0])))
        tuning = Tuning(**tr_raw)
    analysis_raw = raw.get('analysis') or {}
    _check_keys('analysis', analysis_raw, {f.name for f in fields(AnalysisParams)})
    analysis = AnalysisParams(**analysis_raw)
    if analysis.unit not in ('recording', 'episode'):
        raise ValueError("analysis.unit must be 'recording' or 'episode'")

    filter_cfg = load_filter_config(root / raw['filter_config'] if raw.get('filter_config')
                                    else None)

    return Experiment(
        filter=filter_cfg,
        name=raw.get('name', path.stem), root=root,
        train_data=_expand_globs(root, data.get('train')),
        eval_data=_expand_globs(root, data.get('eval')),
        eval_disturbed=_expand_globs(root, data.get('eval_disturbed')),
        tune_data=tune_data, tuning=tuning, analysis=analysis,
        scenarios=list(ev.get('scenarios', [])),
        injection_seeds=list(ev.get('injection_seeds', [0])),
        include_clean=bool(ev.get('include_clean', True)),
        init_from_gt=bool(ev.get('init_from_gt', False)),
        metric_params=MetricParams(**metric_kwargs),
        train_seeds=list(tr.get('seeds', [0])),
        models=models, methods=methods, studies=studies,
        device=raw.get('device', 'auto'), raw=raw, sweeps=sweeps)
