import pytest
import torch

from mamba_ekf.models import MambaDynamics, load_checkpoint, save_checkpoint
from mamba_ekf.models.mamba_dynamics import cuda_backend_available


def test_output_shape_and_causality():
    torch.manual_seed(0)
    model = MambaDynamics(6, 4, d_model=16, n_layers=2, backend='ref').eval()
    x = torch.randn(2, 30, 6)
    y = model(x)
    assert y.shape == (2, 30, 4)
    x2 = x.clone()
    x2[:, 20:] += 10.0                      # perturb the future only
    assert torch.allclose(model(x2)[:, :20], y[:, :20], atol=1e-5)


def test_checkpoint_roundtrip(tmp_path):
    model = MambaDynamics(6, 4, d_model=16, n_layers=1, backend='ref').eval()
    path = tmp_path / 'm.pt'
    save_checkpoint(path, model, torch.zeros(6), torch.ones(6), torch.ones(4))
    loaded, ckpt = load_checkpoint(path, backend='ref')
    x = torch.randn(1, 10, 6)
    assert torch.allclose(loaded(x), model(x))
    assert ckpt['residual_std'].shape == (4,)


@pytest.mark.skipif(not cuda_backend_available(), reason='needs CUDA + mamba_ssm')
def test_ref_matches_cuda_backend():
    torch.manual_seed(0)
    cuda_model = MambaDynamics(6, 4, d_model=32, n_layers=2, backend='cuda').cuda().eval()
    ref_model = MambaDynamics(6, 4, d_model=32, n_layers=2, backend='ref').cuda().eval()
    ref_model.load_state_dict(cuda_model.state_dict())
    x = torch.randn(3, 50, 6, device='cuda')
    assert torch.allclose(ref_model(x), cuda_model(x), atol=1e-3)


@pytest.mark.parametrize('backend', [
    'ref',
    pytest.param('cuda', marks=pytest.mark.skipif(not cuda_backend_available(),
                                                  reason='needs CUDA + mamba_ssm')),
])
@torch.no_grad()
def test_streaming_step_matches_full_forward(backend):
    torch.manual_seed(0)
    device = 'cuda' if backend == 'cuda' else 'cpu'
    model = MambaDynamics(6, 4, d_model=32, n_layers=2, backend=backend).to(device).eval()
    x = torch.randn(2, 40, 6, device=device)
    full = model(x)
    state = model.init_state(batch_size=2)
    streamed = torch.stack([model.step(x[:, t], state) for t in range(x.shape[1])], dim=1)
    assert torch.allclose(streamed, full, atol=1e-4)
