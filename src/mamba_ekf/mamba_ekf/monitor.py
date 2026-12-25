"""Mamba prediction + mismatch detection on a fixed-rate feature stream.

Shared by mamba_node (live) and the offline replay so both behave identically.
Call ``push`` once per sample period with the latest feature vector, or use
``predict_sequence`` to compute the same predictions for a whole recording in
one batched pass (valid because the model only sees sensor data, never the
filter state).

The checkpoint's task (mamba_ekf.features.TASKS) sets the predicted channels, the
noise-scale groups and the horizon: with horizon 1 the prediction for sample i uses
samples before i; with horizon 0 (consistency task) it also uses sample i, whose own
target channels the model never sees.
"""

import time
from collections import deque
from dataclasses import dataclass, field, replace

import numpy as np
import torch

from mamba_ekf.features import COMMAND_FEATURES, FEATURES, task_from_checkpoint
from mamba_ekf.mismatch import MismatchDetector
from mamba_ekf.monitor_meta import (MonitorMeta, MonitorParams,  # noqa: F401 (re-export)
                                    check_commands, make_detector)
from mamba_ekf.models import load_checkpoint
from mamba_ekf.models.baselines import StreamingNotSupported


@dataclass
class MonitorOutput:
    scales: dict[str, float]
    mismatch_score: float
    channel_mismatch: np.ndarray
    latency_s: float
    predicted: np.ndarray = field(repr=False)


class MambaMonitor:

    def __init__(self, model_path: str, params: MonitorParams | None = None,
                 device: str = 'auto', groups: dict[str, list[int]] | None = None):
        if device == 'auto':
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.device = torch.device(device)
        self.params = params or MonitorParams()
        if self.params.mode not in ('window', 'stream'):
            raise ValueError(f'unknown monitor mode {self.params.mode!r}')

        self.model, ckpt = load_checkpoint(model_path, device=self.device)
        self.ckpt_window = int(ckpt.get('window', 100))
        if self.params.window is None:
            self.params = replace(self.params, window=self.ckpt_window)
        self.mean = ckpt['feature_mean'].to(self.device)
        self.std = ckpt['feature_std'].to(self.device)
        self.rate_hz = ckpt.get('rate_hz')
        self.arch = ckpt.get('arch', 'mamba')
        self.residual_std = ckpt['residual_std'].numpy()
        self.task = task_from_checkpoint(ckpt)
        self.horizon = int(ckpt.get('horizon', self.task.horizon))
        self.targets = self.task.targets
        self.features = self.task.features
        self.target_idx_np = np.asarray(self.task.target_idx)
        if len(self.residual_std) != len(self.targets):
            raise ValueError(f'{model_path}: {len(self.residual_std)} residual stds for '
                             f'{len(self.targets)} targets of task {self.task.name!r}')
        self.groups = self.task.groups if groups is None else groups
        mask = ckpt.get('input_mask')
        self.input_mask = (torch.as_tensor(mask, dtype=torch.float32, device=self.device)
                           if mask is not None else torch.ones_like(self.mean))
        self.target_idx = torch.tensor(self.target_idx_np, device=self.device)
        if self.params.mode == 'stream':
            try:
                self.model.init_state()
            except StreamingNotSupported as e:
                raise ValueError(str(e)) from None
        self.reset()

    @property
    def uses_commands(self) -> bool:
        """Whether any prediction depends on a command input (after the checkpoint's
        input mask and, for multi-head models, each head's own input mask)."""
        mask = self.input_mask.detach().cpu().numpy().astype(bool)
        heads = getattr(self.model, 'masks', None)
        if heads is not None:
            mask = mask & heads.detach().cpu().numpy().astype(bool).any(axis=0)
        return bool(mask[[FEATURES.index(f) for f in COMMAND_FEATURES]].any())

    def check_recording(self, rec):
        """Refuse recordings without logged commands if the model reads them."""
        check_commands(rec, self.uses_commands, self.task.name)

    def make_detector(self) -> MismatchDetector:
        return make_detector(self.residual_std, self.groups, self.params)

    def meta(self) -> MonitorMeta:
        """Torch-free description for replaying cached predictions (CachedMonitor)."""
        return MonitorMeta(
            window=int(self.ckpt_window), rate_hz=self.rate_hz, task=self.task.name,
            targets=list(self.targets), target_idx=[int(i) for i in self.target_idx_np],
            residual_std=[float(x) for x in self.residual_std],
            groups={g: [int(i) for i in v] for g, v in self.task.groups.items()},
            uses_commands=self.uses_commands, features=list(self.features))

    @property
    def backend(self) -> str:
        return self.model.backend

    def reset(self):
        self.detector = self.make_detector()
        self.buffer = deque(maxlen=self.params.window + self.horizon)
        self.state = self.model.init_state() if self.params.mode == 'stream' else None
        self.pending = None           # streaming prediction for the next sample
        self.steps = 0

    @torch.no_grad()
    def push(self, features) -> MonitorOutput | None:
        """Returns None until the model has seen ``window`` samples of history."""
        start = time.perf_counter()
        features = np.asarray(features, dtype=np.float32)
        self.steps += 1

        if self.params.mode == 'window':
            self.buffer.append(features)
            if len(self.buffer) < self.buffer.maxlen:
                return None
            history = np.asarray(self.buffer)[:self.params.window]
            y = self.model(self.normalise(
                torch.from_numpy(history).to(self.device)).unsqueeze(0))[0, -1]
            predicted = self.denormalise_targets(y)
        else:
            x = torch.from_numpy(features).to(self.device)
            y = self.denormalise_targets(
                self.model.step(self.normalise(x).unsqueeze(0), self.state)[0])
            if self.horizon == 0:
                predicted = y
            else:
                predicted, self.pending = self.pending, y
            if predicted is None or self.steps < self.params.window + self.horizon:
                return None

        scales = self.detector.update(predicted, features[self.target_idx_np])
        return MonitorOutput(
            scales=scales,
            mismatch_score=max(self.detector.group_scores().values(), default=0.0),
            channel_mismatch=self.detector.score.copy(),
            latency_s=time.perf_counter() - start,
            predicted=predicted)

    @torch.no_grad()
    def predict_sequence(self, features: np.ndarray, batch_size: int = 64) -> np.ndarray:
        """Predictions ``push`` would make for each row of ``features`` (NaN while warming up).

        With horizon h, row i is predicted from rows [i - window + 1 - h, i - h] in
        window mode, or from all rows up to i - h in stream mode; the first ``window - 1
        + h`` rows stay NaN. Does not touch the live state.
        """
        n, w, h = len(features), self.params.window, self.horizon
        out = np.full((n, len(self.targets)), np.nan, dtype=np.float32)
        first = w - 1 + h                                       # first predicted row
        if n <= first:
            return out
        x = self.normalise(torch.as_tensor(features, dtype=torch.float32, device=self.device))
        if self.params.mode == 'stream':
            y = self.model(x.unsqueeze(0))[0]                   # y[j] predicts row j + h
            out[first:] = self.denormalise_targets(y[w - 1:n - h])
            return out
        windows = x.unfold(0, w, 1).transpose(1, 2)            # (n - w + 1, w, f)
        count = n - first                                       # windows ending at i - h
        for start in range(0, count, batch_size):
            chunk = windows[start:min(start + batch_size, count)]
            out[first + start:first + start + len(chunk)] = self.denormalise_targets(
                self.model(chunk)[:, -1])
        return out

    def normalise(self, x):
        # GPS channels are NaN without recent fixes; they are masked, but NaN * 0 is NaN
        return torch.nan_to_num((x - self.mean) / self.std) * self.input_mask

    def denormalise_targets(self, y) -> np.ndarray:
        return (y * self.std[self.target_idx] + self.mean[self.target_idx]).cpu().numpy()
