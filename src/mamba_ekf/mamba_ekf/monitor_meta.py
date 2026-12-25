"""Torch-free parts of the learned monitor.

``MonitorParams`` configures a monitor. ``MonitorMeta`` is what the noise adaptation
needs from a trained model once its predictions are precomputed: rate, targets,
residual scales, channel groups and whether it reads commands. The experiment runner
writes it next to each checkpoint (``<checkpoint>.meta.json``) when it precomputes
predictions, so evaluation workers replay cached predictions without loading torch
(~0.5 GB per worker).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np

from mamba_ekf.features import FEATURES
from mamba_ekf.mismatch import MismatchDetector


@dataclass
class MonitorParams:
    window: int | None = None     # history length; None = the model's training window
    mode: str = 'window'          # window: re-run the history window each tick
                                  # stream: O(1) recurrent step per tick
    ewma_alpha: float = 0.1
    threshold: float = 2.0
    gain: float = 1.0
    max_scale: float = 100.0


@dataclass
class MonitorMeta:
    window: int                    # the model's training window
    rate_hz: float | None
    task: str
    targets: list[str]
    target_idx: list[int]
    residual_std: list[float]
    groups: dict[str, list[int]]
    uses_commands: bool
    features: list[str] = field(default_factory=lambda: list(FEATURES))

    def save(self, path) -> None:
        Path(path).write_text(json.dumps(asdict(self)))

    @classmethod
    def load(cls, path) -> 'MonitorMeta':
        return cls(**json.loads(Path(path).read_text()))


def meta_path(checkpoint) -> Path:
    return Path(f'{checkpoint}.meta.json')


class CachedMonitor:
    """The parts of MambaMonitor that LearnedAdapter uses, from MonitorMeta only.
    It cannot predict: predictions must come from the runner's cache."""

    def __init__(self, meta: MonitorMeta, params: MonitorParams | None = None):
        self.meta = meta
        self.params = params or MonitorParams()
        if self.params.window is None:
            self.params = replace(self.params, window=int(meta.window))
        self.rate_hz = meta.rate_hz
        self.targets = list(meta.targets)
        self.target_idx_np = np.asarray(meta.target_idx)
        self.residual_std = np.asarray(meta.residual_std, float)
        self.groups = {g: list(v) for g, v in meta.groups.items()}
        self.uses_commands = bool(meta.uses_commands)
        self.task_name = meta.task
        self.features = tuple(meta.features)

    def check_recording(self, rec):
        check_commands(rec, self.uses_commands, self.task_name)

    def make_detector(self) -> MismatchDetector:
        return make_detector(self.residual_std, self.groups, self.params)

    def predict_sequence(self, features):
        raise RuntimeError('CachedMonitor has no model: predictions must be precomputed')


def check_commands(rec, uses_commands: bool, task_name: str) -> None:
    """Refuse recordings without logged commands if the model reads them."""
    if not getattr(rec, 'has_commands', True) and uses_commands:
        raise ValueError(f'{getattr(rec, "name", "recording")} has no logged commands '
                         f'but this model (task {task_name!r}) uses them; use a '
                         "no-command model, e.g. task 'consistency_nocmd'")


def make_detector(residual_std, groups, params: MonitorParams) -> MismatchDetector:
    return MismatchDetector(residual_std, groups, alpha=params.ewma_alpha,
                            threshold=params.threshold, gain=params.gain,
                            max_scale=params.max_scale)
