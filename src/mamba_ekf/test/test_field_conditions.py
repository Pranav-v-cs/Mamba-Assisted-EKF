"""Driving profiles, terrain presets and the mud_slip disturbance."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from mamba_ekf.disturbances import DisturbanceInjector, Event, EVENT_TYPES
from mamba_ekf.driving import DriveParams, RandomDriver, profile_params

SIM = Path(__file__).resolve().parents[2] / 'mamba_ekf_sim'


def test_profile_params_overrides_without_mutating_base():
    base = DriveParams()
    aggressive = profile_params('aggressive', base)
    assert aggressive.v_max > base.v_max and aggressive.p_spin > base.p_spin
    assert base == DriveParams()
    assert profile_params('nominal') == DriveParams()
    with pytest.raises(ValueError):
        profile_params('reckless')


def test_aggressive_profile_drives_harder():
    def stats(params):
        d = RandomDriver(params, seed=3)
        cmds = np.array([d.command(0.05 * k) for k in range(4000)])
        return np.abs(cmds[:, 0]).max(), np.abs(np.diff(cmds[:, 0])).max()
    v_nom, dv_nom = stats(profile_params('nominal'))
    v_agg, dv_agg = stats(profile_params('aggressive'))
    assert v_agg > v_nom and dv_agg > dv_nom


def test_mud_slip_grows_with_speed():
    assert 'mud_slip' in EVENT_TYPES
    inj = DisturbanceInjector([Event('mud_slip', 0.0, 10.0, params={'noise_std': 0.0})])
    slow, _ = inj.wheel(1.0, 0.5, 0.1)
    fast, w = inj.wheel(1.0, 2.0, 0.1)
    assert slow / 0.5 < fast / 2.0
    assert fast / 2.0 == pytest.approx(1.15 + 0.4 * 2.0)
    assert w == pytest.approx(0.12)
    assert inj.wheel(20.0, 2.0, 0.1) == (2.0, 0.1)


def test_terrain_presets(tmp_path):
    pytest.importorskip('PIL')
    sys.path.insert(0, str(SIM))
    try:
        from mamba_ekf_sim.terrain import generate_world as gw
    finally:
        sys.path.remove(str(SIM))
    gw.main(['--preset', 'mud', '--seed', '7', '--resolution', '65',
             '--output-dir', str(tmp_path), '--num-slip-zones', '2'])
    params = json.loads(next(tmp_path.glob('*.json')).read_text())
    assert params['preset'] == 'mud'
    assert params['mu'] == gw.PRESETS['mud']['mu']
    assert len(params['slip_zones']) == 2          # explicit flag beats the preset
    assert all(z['mu'] == gw.PRESETS['mud']['slip_mu'] for z in params['slip_zones'])
