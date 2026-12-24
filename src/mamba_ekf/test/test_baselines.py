import pytest
import torch

from mamba_ekf.models import ARCHS, build_model, load_checkpoint, save_checkpoint
from mamba_ekf.models.baselines import StreamingNotSupported

SMALL = {'mamba': {'d_model': 16, 'n_layers': 1}, 'gru': {'d_model': 16},
         'lstm': {'d_model': 16}, 'transformer': {'d_model': 16, 'n_heads': 2},
         'tcn': {'d_model': 16, 'n_layers': 3}, 'mlp': {'d_model': 16, 'lookback': 5},
         'linear': {'lags': 5}}


def make(arch):
    torch.manual_seed(0)
    return build_model(arch, 6, 4, backend='ref', **SMALL[arch]).eval()


@pytest.mark.parametrize('arch', sorted(ARCHS))
@torch.no_grad()
def test_causal_and_shape(arch):
    model = make(arch)
    x = torch.randn(2, 30, 6)
    y = model(x)
    assert y.shape == (2, 30, 4)
    x2 = x.clone()
    x2[:, 20:] += 5.0
    assert torch.allclose(model(x2)[:, :20], y[:, :20], atol=1e-5)


@pytest.mark.parametrize('arch', sorted(ARCHS))
def test_checkpoint_roundtrip(tmp_path, arch):
    model = make(arch)
    save_checkpoint(tmp_path / 'm.pt', model, torch.zeros(6), torch.ones(6), torch.ones(4))
    loaded, ckpt = load_checkpoint(tmp_path / 'm.pt')
    assert ckpt['arch'] == arch and type(loaded) is type(model)
    x = torch.randn(1, 12, 6)
    with torch.no_grad():
        assert torch.allclose(loaded(x), model(x), atol=1e-6)


@pytest.mark.parametrize('arch', ['gru', 'lstm', 'mamba', 'linear'])
@torch.no_grad()
def test_streaming_matches_forward(arch):
    model = make(arch)
    x = torch.randn(2, 25, 6)
    state = model.init_state(2)
    streamed = torch.stack([model.step(x[:, t], state) for t in range(25)], dim=1)
    assert torch.allclose(streamed, model(x), atol=1e-4)


@pytest.mark.parametrize('arch', ['transformer', 'tcn', 'mlp'])
def test_window_only_architectures_refuse_streaming(arch):
    with pytest.raises(StreamingNotSupported):
        make(arch).init_state()


@torch.no_grad()
def test_linear_fir_is_affine_in_the_last_lags_samples():
    model = make('linear')                        # lags = 5
    x = torch.randn(1, 30, 6)
    y = model(x)
    x2 = x.clone()
    x2[:, :20] += 3.0                             # outside the 5-sample window of t >= 24
    assert torch.allclose(model(x2)[:, 24:], y[:, 24:], atol=1e-5)
    assert not torch.allclose(model(x2)[:, 20:24], y[:, 20:24])
    # explicit FIR: y[t] = b + sum_k W[:, :, k] x[t - lags + 1 + k]
    w, b = model.conv.weight, model.conv.bias
    t = 17
    ref = b + torch.einsum('ofk,kf->o', w, x[0, t - 4:t + 1])
    assert torch.allclose(y[0, t], ref, atol=1e-5)
    # ignores size kwargs other archs take, so generic callers keep working
    assert build_model('linear', 6, 4, d_model=16, n_layers=1).config == \
        {'n_in': 6, 'n_out': 4, 'lags': 20}
