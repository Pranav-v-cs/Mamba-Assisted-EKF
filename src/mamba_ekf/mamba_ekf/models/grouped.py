"""Several sub-networks of one architecture, each seeing only its own input channels.

Used by the 'consistency' task (mamba_ekf.features.TASKS): each head predicts one
sensor's channels from the other channels, so no head can copy its own targets. The
wrapper keeps the single-model interface (forward / init_state / step) that the
monitor, trainer and latency benchmark use.
"""

import torch
from torch import nn


class GroupedDynamics(nn.Module):

    def __init__(self, n_in, n_out, heads, build_head):
        """``heads``: list of {'n_out': int, 'input_mask': [0/1 per input]}; outputs are
        concatenated in head order. ``build_head(n_in, n_out)`` builds one sub-network."""
        super().__init__()
        if sum(h['n_out'] for h in heads) != n_out:
            raise ValueError(f'head outputs {[h["n_out"] for h in heads]} do not sum to {n_out}')
        if any(len(h['input_mask']) != n_in for h in heads):
            raise ValueError(f'every head input_mask needs {n_in} entries')
        self.heads = nn.ModuleList(build_head(n_in, h['n_out']) for h in heads)
        self.register_buffer('masks', torch.tensor([h['input_mask'] for h in heads],
                                                   dtype=torch.float32))
        first = self.heads[0]
        self.arch = first.arch
        self.backend = getattr(first, 'backend', 'torch')
        self.config = {**first.config, 'n_in': n_in, 'n_out': n_out,
                       'heads': [{'n_out': h['n_out'], 'input_mask': list(h['input_mask'])}
                                 for h in heads]}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat([head(x * m) for head, m in zip(self.heads, self.masks)], dim=-1)

    def init_state(self, batch_size=1):
        return [head.init_state(batch_size) for head in self.heads]

    def step(self, x: torch.Tensor, state) -> torch.Tensor:
        return torch.cat([head.step(x * m, s)
                          for head, m, s in zip(self.heads, self.masks, state)], dim=-1)
