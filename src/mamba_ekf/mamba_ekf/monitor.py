"""Mamba prediction + mismatch detection on a fixed-rate feature stream.

Shared by mamba_node (live) and the offline replay so both behave identically.
Call ``push`` once per sample period with the latest feature vector, or use
``predict_sequence`` to compute the same predictions for a whole recording in
one batched pass (valid because the model only sees sensor data, never the
filter state).
"""

import time
from collections import deque
from dataclasses import dataclass, field, replace

import numpy as np
import torch

from mamba_ekf.features import GROUPS, TARGET_IDX
from mamba_ekf.mismatch import MismatchDetector
from mamba_ekf.models import load_checkpoint
from mamba_ekf.models.baselines import StreamingNotSupported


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
        if self.params.window is None:
            self.params = replace(self.params, window=int(ckpt.get('window', 100)))
        self.mean = ckpt['feature_mean'].to(self.device)
        self.std = ckpt['feature_std'].to(self.device)
        self.rate_hz = ckpt.get('rate_hz')
        self.arch = ckpt.get('arch', 'mamba')
        self.residual_std = ckpt['residual_std'].numpy()
        self.groups = GROUPS if groups is None else groups
        mask = ckpt.get('input_mask')
        self.input_mask = (torch.as_tensor(mask, dtype=torch.float32, device=self.device)
                           if mask is not None else torch.ones_like(self.mean))
        self.target_idx = torch.tensor(TARGET_IDX, device=self.device)
        if self.params.mode == 'stream':
            try:
                self.model.init_state()
            except StreamingNotSupported as e:
                raise ValueError(str(e)) from None
        self.reset()

    def make_detector(self) -> MismatchDetector:
        return MismatchDetector(
            self.residual_std, self.groups, alpha=self.params.ewma_alpha,
            threshold=self.params.threshold, gain=self.params.gain,
            max_scale=self.params.max_scale)

    @property
    def backend(self) -> str:
        return self.model.backend

    def reset(self):
        self.detector = self.make_detector()
        self.buffer = deque(maxlen=self.params.window + 1)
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
            history = torch.from_numpy(np.asarray(self.buffer)[:-1]).to(self.device)
            y = self.model(self.normalise(history).unsqueeze(0))[0, -1]
            predicted = self.denormalise_targets(y)
        else:
            predicted = self.pending
            x = torch.from_numpy(features).to(self.device)
            self.pending = self.denormalise_targets(
                self.model.step(self.normalise(x).unsqueeze(0), self.state)[0])
            if predicted is None or self.steps <= self.params.window:
                return None

        scales = self.detector.update(predicted, features[TARGET_IDX])
        return MonitorOutput(
            scales=scales,
            mismatch_score=max(self.detector.group_scores().values(), default=0.0),
            channel_mismatch=self.detector.score.copy(),
            latency_s=time.perf_counter() - start,
            predicted=predicted)

    @torch.no_grad()
    def predict_sequence(self, features: np.ndarray, batch_size: int = 64) -> np.ndarray:
        """Predictions ``push`` would make for each row of ``features`` (NaN while warming up).

        Row i is predicted from rows [i - window, i) in window mode, or from all rows
        before i in stream mode. Does not touch the live state.
        """
        n, w = len(features), self.params.window
        out = np.full((n, len(TARGET_IDX)), np.nan, dtype=np.float32)
        if n <= w:
            return out
        x = self.normalise(torch.as_tensor(features, dtype=torch.float32, device=self.device))
        if self.params.mode == 'stream':
            y = self.model(x.unsqueeze(0))[0]                   # y[i] predicts row i + 1
            out[w:] = self.denormalise_targets(y[w - 1:n - 1])
            return out
        windows = x.unfold(0, w, 1).transpose(1, 2)            # (n - w + 1, w, f)
        for start in range(0, n - w, batch_size):
            chunk = windows[start:min(start + batch_size, n - w)]
            out[w + start:w + start + len(chunk)] = self.denormalise_targets(
                self.model(chunk)[:, -1])
        return out

    def normalise(self, x):
        return (x - self.mean) / self.std * self.input_mask

    def denormalise_targets(self, y) -> np.ndarray:
        return (y * self.std[self.target_idx] + self.mean[self.target_idx]).cpu().numpy()
