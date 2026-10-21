import numpy as np
import torch

from mamba_ekf.features import FEATURES, TARGET_IDX, TARGETS
from mamba_ekf.models import MambaDynamics, save_checkpoint
from mamba_ekf.monitor import MambaMonitor, MonitorParams


def test_window_and_stream_modes_agree_on_first_prediction(tmp_path):
    # With window == steps seen so far, both modes condition on identical history.
    torch.manual_seed(0)
    path = tmp_path / 'm.pt'
    model = MambaDynamics(len(FEATURES), len(TARGETS), d_model=16, n_layers=2, backend='ref')
    rng = np.random.default_rng(0)
    save_checkpoint(path, model, rng.normal(size=6), rng.uniform(0.5, 2, 6), np.ones(4))
    window, stream = (MambaMonitor(str(path), MonitorParams(window=10, mode=m), device='cpu')
                      for m in ('window', 'stream'))
    feats = rng.normal(size=(11, len(FEATURES)))
    outs = [(window.push(f), stream.push(f)) for f in feats]
    assert all(w is None and s is None for w, s in outs[:-1])
    w, s = outs[-1]
    assert np.allclose(w.predicted, s.predicted, atol=1e-4)
    assert np.allclose(w.channel_mismatch, s.channel_mismatch, atol=1e-3)
    assert w.predicted.shape == (len(TARGET_IDX),)
