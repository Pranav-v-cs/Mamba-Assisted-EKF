"""Alternative sequence models for the comparison study.

All share MambaDynamics' interface: causal ``forward(x) -> (batch, length, n_out)``
where position t predicts the targets at t + 1, a ``config`` dict for
checkpointing, and (where the architecture allows it) ``init_state`` / ``step``
for streaming inference.
"""

import math

import torch
import torch.nn.functional as F
from torch import nn


class StreamingNotSupported(NotImplementedError):
    pass


class _Base(nn.Module):
    arch = ''
    backend = 'torch'

    def init_state(self, batch_size=1):
        raise StreamingNotSupported(f'{self.arch} does not support streaming inference')

    def step(self, x, state):
        raise StreamingNotSupported(f'{self.arch} does not support streaming inference')


class RNNDynamics(_Base):
    """GRU / LSTM baseline (recurrent, so streaming is exact)."""

    def __init__(self, n_in, n_out, d_model=64, n_layers=2, cell='gru'):
        super().__init__()
        self.arch = cell
        self.config = dict(n_in=n_in, n_out=n_out, d_model=d_model, n_layers=n_layers)
        self.embed = nn.Linear(n_in, d_model)
        rnn = nn.GRU if cell == 'gru' else nn.LSTM
        self.rnn = rnn(d_model, d_model, n_layers, batch_first=True)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, n_out)

    def forward(self, x):
        h, _ = self.rnn(self.embed(x))
        return self.head(self.norm(h))

    def init_state(self, batch_size=1):
        return [None]

    def step(self, x, state):
        h, state[0] = self.rnn(self.embed(x).unsqueeze(1), state[0])
        return self.head(self.norm(h[:, 0]))


class GRUDynamics(RNNDynamics):
    arch = 'gru'

    def __init__(self, n_in, n_out, d_model=64, n_layers=2):
        super().__init__(n_in, n_out, d_model, n_layers, cell='gru')


class LSTMDynamics(RNNDynamics):
    arch = 'lstm'

    def __init__(self, n_in, n_out, d_model=64, n_layers=2):
        super().__init__(n_in, n_out, d_model, n_layers, cell='lstm')


class TransformerDynamics(_Base):
    """Causal Transformer encoder with sinusoidal positions (window mode only).

    Attention is O(L^2) in the window length, the main contrast with Mamba.
    """
    arch = 'transformer'

    def __init__(self, n_in, n_out, d_model=64, n_layers=2, n_heads=4, max_len=4096):
        super().__init__()
        self.config = dict(n_in=n_in, n_out=n_out, d_model=d_model, n_layers=n_layers,
                           n_heads=n_heads, max_len=max_len)
        self.embed = nn.Linear(n_in, d_model)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, dim_feedforward=2 * d_model,
                                           dropout=0.0, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, n_out)
        pos = torch.arange(max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer('pe', pe, persistent=False)

    def forward(self, x):
        L = x.shape[1]
        mask = nn.Transformer.generate_square_subsequent_mask(L, device=x.device)
        h = self.encoder(self.embed(x) + self.pe[:L], mask=mask, is_causal=True)
        return self.head(self.norm(h))


class TCNDynamics(_Base):
    """Causal temporal convolutional network: dilations 1, 2, 4, ... (window mode only)."""
    arch = 'tcn'

    def __init__(self, n_in, n_out, d_model=64, n_layers=4, kernel_size=3):
        super().__init__()
        self.config = dict(n_in=n_in, n_out=n_out, d_model=d_model, n_layers=n_layers,
                           kernel_size=kernel_size)
        self.embed = nn.Linear(n_in, d_model)
        self.convs = nn.ModuleList(
            nn.Conv1d(d_model, d_model, kernel_size, dilation=2 ** i) for i in range(n_layers))
        self.norms = nn.ModuleList(nn.LayerNorm(d_model) for _ in range(n_layers))
        self.pads = [(kernel_size - 1) * 2 ** i for i in range(n_layers)]
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, n_out)

    @property
    def receptive_field(self) -> int:
        return 1 + sum(self.pads)

    def forward(self, x):
        h = self.embed(x)
        for conv, norm, pad in zip(self.convs, self.norms, self.pads):
            y = conv(F.pad(norm(h).transpose(1, 2), (pad, 0)))
            h = h + F.gelu(y).transpose(1, 2)
        return self.head(self.norm(h))


class MLPDynamics(_Base):
    """MLP over a short fixed lookback (no long-range context; window mode only)."""
    arch = 'mlp'

    def __init__(self, n_in, n_out, d_model=64, n_layers=2, lookback=10):
        super().__init__()
        self.config = dict(n_in=n_in, n_out=n_out, d_model=d_model, n_layers=n_layers,
                           lookback=lookback)
        self.lookback = lookback
        dims = [n_in * lookback] + [d_model] * n_layers
        layers = []
        for a, b in zip(dims[:-1], dims[1:]):
            layers += [nn.Linear(a, b), nn.GELU()]
        self.mlp = nn.Sequential(*layers, nn.Linear(dims[-1], n_out))

    def forward(self, x):
        # (b, l, f) -> causal windows (b, l, lookback * f), zero-padded at the start
        padded = F.pad(x, (0, 0, self.lookback - 1, 0))
        windows = padded.unfold(1, self.lookback, 1)            # (b, l, f, lookback)
        return self.mlp(windows.transpose(2, 3).flatten(2))


class LinearDynamics(_Base):
    """Causal FIR filter: each output is an affine function of the last ``lags`` input
    samples (Conv1d with kernel ``lags`` + bias, zero history before the first sample).

    The linear-with-history detector of the comparison study: it can fit gains, lags
    and any linear dynamics shorter than ``lags`` samples, so a nonlinear model has to
    beat it to justify itself. Streaming keeps the last ``lags`` inputs (exact).
    ``d_model`` / ``n_layers`` are accepted and ignored so that generic callers that
    pass size kwargs to every architecture keep working.
    """
    arch = 'linear'

    def __init__(self, n_in, n_out, lags=20, d_model=None, n_layers=None):
        super().__init__()
        if lags < 1:
            raise ValueError(f'lags must be >= 1, got {lags}')
        self.config = dict(n_in=n_in, n_out=n_out, lags=lags)
        self.lags = lags
        self.conv = nn.Conv1d(n_in, n_out, lags)

    def forward(self, x):
        # (b, l, f) -> (b, f, l), left-pad with lags - 1 zeros: output t sees x[t-lags+1..t]
        return self.conv(F.pad(x.transpose(1, 2), (self.lags - 1, 0))).transpose(1, 2)

    def init_state(self, batch_size=1):
        return [None]               # history buffer, created on the first step

    def step(self, x, state):
        if state[0] is None:
            state[0] = x.new_zeros(x.shape[0], x.shape[1], self.lags)
        state[0] = torch.cat([state[0][..., 1:], x.unsqueeze(-1)], dim=-1)
        return self.conv(state[0])[..., 0]
