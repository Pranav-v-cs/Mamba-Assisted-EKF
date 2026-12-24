"""Model registry and architecture-agnostic checkpoint I/O."""

import torch

from mamba_ekf.models.baselines import (GRUDynamics, LinearDynamics, LSTMDynamics,
                                        MLPDynamics, TCNDynamics, TransformerDynamics)
from mamba_ekf.models.grouped import GroupedDynamics
from mamba_ekf.models.mamba_dynamics import MambaDynamics, cuda_backend_available

ARCHS = {cls.arch: cls for cls in (MambaDynamics, GRUDynamics, LSTMDynamics,
                                   TransformerDynamics, TCNDynamics, MLPDynamics,
                                   LinearDynamics)}


def build_model(arch: str, n_in: int, n_out: int, backend: str = 'auto', heads=None,
                **config):
    """``heads`` (list of {'n_out', 'input_mask'}) builds a GroupedDynamics of ``arch``
    sub-networks, one per head; see mamba_ekf.models.grouped."""
    if arch not in ARCHS:
        raise ValueError(f'unknown architecture {arch!r}; expected one of {sorted(ARCHS)}')
    if heads:
        return GroupedDynamics(n_in, n_out, heads, lambda i, o: build_model(
            arch, i, o, backend=backend, **config))
    if arch == 'mamba':
        return MambaDynamics(n_in, n_out, backend=backend, **config)
    return ARCHS[arch](n_in, n_out, **config)


def count_parameters(model) -> int:
    return sum(p.numel() for p in model.parameters())


def save_checkpoint(path, model, feature_mean, feature_std, residual_std,
                    extra: dict | None = None):
    torch.save({
        'arch': model.arch,
        'config': model.config,
        'state_dict': model.state_dict(),
        'feature_mean': torch.as_tensor(feature_mean, dtype=torch.float32),
        'feature_std': torch.as_tensor(feature_std, dtype=torch.float32),
        'residual_std': torch.as_tensor(residual_std, dtype=torch.float32),
        **(extra or {}),
    }, path)


def load_checkpoint(path, device='cpu', backend='auto'):
    """Returns (model in eval mode, checkpoint dict)."""
    ckpt = torch.load(path, map_location='cpu', weights_only=False)
    arch = ckpt.get('arch', 'mamba')
    if arch == 'mamba' and backend == 'auto':
        backend = 'cuda' if str(device).startswith('cuda') and cuda_backend_available() else 'ref'
    model = build_model(arch, backend=backend, **ckpt['config'])
    model.load_state_dict(ckpt['state_dict'])
    return model.to(device).eval(), ckpt
