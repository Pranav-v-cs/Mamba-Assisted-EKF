"""Turns Mamba prediction errors into ESEKF noise scale factors."""

import numpy as np


class MismatchDetector:
    """Smoothed, normalised prediction error per channel.

    For each channel the residual is normalised by its nominal standard
    deviation (measured on validation data), squared, and smoothed with an
    exponential moving average. Under nominal behaviour the score is ~1; a
    group whose mean score exceeds ``threshold`` gets its noise inflated
    linearly by ``gain`` per unit of excess, clipped to ``max_scale``.
    """

    def __init__(self, residual_std, groups: dict[str, list[int]], alpha=0.1,
                 threshold=2.0, gain=1.0, max_scale=100.0):
        self.residual_std = np.maximum(np.asarray(residual_std, dtype=float), 1e-6)
        self.groups = groups
        self.alpha = alpha
        self.threshold = threshold
        self.gain = gain
        self.max_scale = max_scale
        self.score = np.ones_like(self.residual_std)

    def update(self, predicted, observed) -> dict[str, float]:
        z2 = np.square((np.asarray(observed) - np.asarray(predicted)) / self.residual_std)
        self.score = (1.0 - self.alpha) * self.score + self.alpha * z2
        return self.scales()

    def scales(self) -> dict[str, float]:
        out = {}
        for name, idx in self.groups.items():
            excess = max(0.0, float(np.mean(self.score[idx])) - self.threshold)
            out[name] = float(np.clip(1.0 + self.gain * excess, 1.0, self.max_scale))
        return out

    def group_scores(self) -> dict[str, float]:
        return {name: float(np.mean(self.score[idx])) for name, idx in self.groups.items()}
