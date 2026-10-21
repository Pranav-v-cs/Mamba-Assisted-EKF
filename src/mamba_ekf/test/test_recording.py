import numpy as np

from mamba_ekf.features import FEATURES
from mamba_ekf.recording import Recording


def test_label_intervals_and_mask():
    rec = Recording(label_t=np.arange(0, 10, 1.0),
                    labels=np.array(['', 'a', 'a', 'a|b', 'b', '', '', 'a', 'a', '']))
    assert rec.label_intervals() == [('a', 1.0, 4.0), ('b', 3.0, 5.0), ('a', 7.0, 9.0)]
    mask = rec.disturbed_mask(np.array([0.5, 1.5, 5.5, 8.0, 9.5]))
    assert mask.tolist() == [False, True, False, True, False]


def test_save_load_roundtrip(tmp_path, slip_recording):
    path = tmp_path / 'run.npz'
    slip_recording.save(path, rate_hz=20.0)
    loaded = Recording.load(path)
    assert loaded.name == 'slip'
    assert np.allclose(loaded.imu, slip_recording.imu)
    assert loaded.label_intervals() == slip_recording.label_intervals()
    data = np.load(path)
    assert tuple(data['feature_names']) == FEATURES
    assert data['features'].shape[1] == len(FEATURES)
    assert np.allclose(np.diff(data['times']), 0.05)
