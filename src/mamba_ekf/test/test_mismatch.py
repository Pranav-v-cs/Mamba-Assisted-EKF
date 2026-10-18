import numpy as np

from mamba_ekf.mismatch import MismatchDetector

GROUPS = {'q_scale': [0], 'r_wheel_scale': [1]}


def test_nominal_residuals_keep_unit_scales():
    det = MismatchDetector([1.0, 1.0], GROUPS, alpha=0.05, threshold=2.0)
    rng = np.random.default_rng(0)
    for _ in range(500):
        scales = det.update(np.zeros(2), rng.normal(0, 1, 2))
    assert scales == {'q_scale': 1.0, 'r_wheel_scale': 1.0}


def test_large_residual_inflates_only_affected_group():
    det = MismatchDetector([1.0, 1.0], GROUPS, alpha=0.2, threshold=2.0, max_scale=50.0)
    for _ in range(50):
        scales = det.update(np.zeros(2), [0.0, 5.0])
    assert scales['q_scale'] == 1.0
    assert 1.0 < scales['r_wheel_scale'] <= 50.0
