"""Mamba latent dynamics model: predicts the next sensor readings.

Two interchangeable backends share one parameter layout:
  * ``cuda`` - ``mamba_ssm.Mamba`` with fused CUDA kernels (training, GPU PCs)
  * ``ref``  - ``MambaRef``, a pure-PyTorch selective scan that runs on any CPU
               (e.g. the Raspberry Pi in Phase 2)
so a checkpoint trained with one backend loads into the other.

Both backends also support streaming inference (``init_state`` / ``step``):
one O(1) recurrent update per new sample instead of re-running the window.
"""

import math

import torch
import torch.nn.functional as F
from torch import nn


def cuda_backend_available() -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        import mamba_ssm  # noqa: F401
    except ImportError:
        return False
    return True


class MambaRef(nn.Module):
    """Pure-PyTorch Mamba block, parameter-compatible with ``mamba_ssm.Mamba``."""

    def __init__(self, d_model, d_state=16, d_conv=4, expand=2,
                 dt_min=0.001, dt_max=0.1, dt_init_floor=1e-4):
        super().__init__()
        self.d_state = d_state
        self.d_conv = d_conv
        self.d_inner = int(expand * d_model)
        self.dt_rank = math.ceil(d_model / 16)

        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)
        self.conv1d = nn.Conv1d(self.d_inner, self.d_inner, kernel_size=d_conv,
                                groups=self.d_inner, padding=d_conv - 1, bias=True)
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)

        dt_init_std = self.dt_rank ** -0.5
        nn.init.uniform_(self.dt_proj.weight, -dt_init_std, dt_init_std)
        dt = torch.exp(torch.rand(self.d_inner) * (math.log(dt_max) - math.log(dt_min))
                       + math.log(dt_min)).clamp(min=dt_init_floor)
        with torch.no_grad():
            self.dt_proj.bias.copy_(dt + torch.log(-torch.expm1(-dt)))  # inverse softplus

        A = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(self.d_inner, 1)
        self.A_log = nn.Parameter(torch.log(A))
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        """u: (batch, length, d_model) -> (batch, length, d_model)"""
        L = u.shape[1]
        x, z = self.in_proj(u).chunk(2, dim=-1)
        x = F.silu(self.conv1d(x.transpose(1, 2))[..., :L].transpose(1, 2))

        dt, B, C = self.x_proj(x).split([self.dt_rank, self.d_state, self.d_state], dim=-1)
        dt = F.softplus(self.dt_proj(dt))                       # (b, l, d_inner)
        A = -torch.exp(self.A_log.float())                      # (d_inner, n)

        # Discretise one step at a time: materialising dA / dBx for the whole sequence
        # costs batch * length * d_inner * d_state floats (hundreds of MB for batched
        # windows), while per step it is only batch * d_inner * d_state.
        dtx = dt * x
        h = torch.zeros(u.shape[0], self.d_inner, self.d_state, device=u.device, dtype=A.dtype)
        ys = []
        for t in range(L):
            h = torch.exp(dt[:, t].unsqueeze(-1) * A) * h \
                + dtx[:, t].unsqueeze(-1) * B[:, t].unsqueeze(1)
            ys.append((h * C[:, t].unsqueeze(1)).sum(-1))
        y = torch.stack(ys, dim=1) + x * self.D
        return self.out_proj(y * F.silu(z))

    def allocate_inference_cache(self, batch_size, max_seqlen=None, dtype=None):
        w = self.out_proj.weight
        conv_state = torch.zeros(batch_size, self.d_inner, self.d_conv,
                                 device=w.device, dtype=dtype or w.dtype)
        ssm_state = torch.zeros(batch_size, self.d_inner, self.d_state,
                                device=w.device, dtype=dtype or w.dtype)
        return conv_state, ssm_state

    def step(self, u, conv_state, ssm_state):
        """u: (batch, 1, d_model); states are updated in place (as in mamba_ssm)."""
        x, z = self.in_proj(u.squeeze(1)).chunk(2, dim=-1)
        conv_state.copy_(torch.roll(conv_state, shifts=-1, dims=-1))
        conv_state[:, :, -1] = x
        x = F.silu((conv_state * self.conv1d.weight.squeeze(1)).sum(-1) + self.conv1d.bias)

        dt, B, C = self.x_proj(x).split([self.dt_rank, self.d_state, self.d_state], dim=-1)
        dt = F.softplus(self.dt_proj(dt))
        A = -torch.exp(self.A_log.float())
        ssm_state.copy_(ssm_state * torch.exp(dt.unsqueeze(-1) * A)
                        + (dt * x).unsqueeze(-1) * B.unsqueeze(1))
        y = (ssm_state * C.unsqueeze(1)).sum(-1) + self.D * x
        return self.out_proj(y * F.silu(z)).unsqueeze(1), conv_state, ssm_state


class ResidualBlock(nn.Module):

    def __init__(self, d_model, backend, **mamba_kwargs):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        if backend == 'cuda':
            from mamba_ssm import Mamba
            self.mixer = Mamba(d_model, **mamba_kwargs)
        else:
            self.mixer = MambaRef(d_model, **mamba_kwargs)

    def forward(self, x):
        return x + self.mixer(self.norm(x))

    def step(self, x, state):
        out, _, _ = self.mixer.step(self.norm(x).unsqueeze(1), *state)
        return x + out.squeeze(1)


class MambaDynamics(nn.Module):
    """Sequence of normalised features -> next-step normalised targets.

    Output at position t is the prediction for the target channels at t + 1.
    """
    arch = 'mamba'

    def __init__(self, n_in, n_out, d_model=64, n_layers=2, d_state=16, d_conv=4,
                 expand=2, backend='auto'):
        super().__init__()
        if backend == 'auto':
            backend = 'cuda' if cuda_backend_available() else 'ref'
        self.backend = backend
        self.config = dict(n_in=n_in, n_out=n_out, d_model=d_model, n_layers=n_layers,
                           d_state=d_state, d_conv=d_conv, expand=expand)
        self.embed = nn.Linear(n_in, d_model)
        self.layers = nn.ModuleList(
            ResidualBlock(d_model, backend, d_state=d_state, d_conv=d_conv, expand=expand)
            for _ in range(n_layers))
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, n_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.embed(x)
        for layer in self.layers:
            h = layer(h)
        return self.head(self.norm(h))

    def init_state(self, batch_size=1):
        return [layer.mixer.allocate_inference_cache(batch_size, 1) for layer in self.layers]

    def step(self, x: torch.Tensor, state) -> torch.Tensor:
        """x: (batch, n_in) one time step -> (batch, n_out); ``state`` updated in place."""
        h = self.embed(x)
        for layer, layer_state in zip(self.layers, state):
            h = layer.step(h, layer_state)
        return self.head(self.norm(h))
