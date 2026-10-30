import numpy as np
import pytest

from mamba_ekf.disturbances import DisturbanceInjector
from mamba_ekf.geo import LocalENU


def injector(*events, seed=0):
    return DisturbanceInjector.from_dict({'seed': seed, 'events': list(events)})


def test_inactive_scenario_is_pass_through():
    inj = injector({'type': 'wheel_slip', 'start': 10, 'duration': 5})
    assert inj.wheel(5.0, 1.0, 0.2) == (1.0, 0.2)
    assert inj.imu(5.0, 0.1, 0.5) == (0.1, 0.5)
    assert inj.gps(5.0, 11.0, 77.0) == pytest.approx((11.0, 77.0))
    assert inj.active_names(5.0) == []


def test_wheel_events():
    inj = injector({'type': 'wheel_slip', 'start': 0, 'duration': 1, 'v_factor': 2.0},
                   {'type': 'wheel_dropout', 'start': 2, 'duration': 1},
                   {'type': 'wheel_stuck', 'start': 4, 'duration': 1})
    assert inj.wheel(0.5, 1.0, 0.2) == (2.0, 0.2)
    assert inj.wheel(2.5, 1.0, 0.2) is None
    assert inj.wheel(4.5, 1.0, 0.2) == (0.0, 0.0)
    assert inj.wheel(1.0, 1.0, 0.2) == (1.0, 0.2)     # end is exclusive


def test_gps_bias_shifts_position_in_metres():
    inj = injector({'type': 'gps_bias', 'start': 0, 'duration': 10, 'east': 8.0, 'north': -4.0})
    enu = LocalENU()
    enu.to_local(11.0, 77.0)
    assert enu.to_local(*inj.gps(1.0, 11.0, 77.0)) == pytest.approx((8.0, -4.0), abs=1e-3)
    assert injector({'type': 'gps_dropout', 'start': 0, 'duration': 1}).gps(0.5, 11, 77) is None


def test_enu_fixed_origin_ignores_first_fix():
    enu = LocalENU()
    enu.set_origin(11.0, 77.0)
    east, north = enu.to_local(11.00001, 77.0)       # first fix ~1.1 m north of the datum
    assert east == pytest.approx(0.0) and north == pytest.approx(1.113, abs=1e-3)


def test_imu_bias_and_labels():
    inj = injector({'type': 'imu_bias', 'name': 'hot_gyro', 'start': 0, 'duration': 1,
                    'gyro': 0.05, 'accel': 0.3})
    assert inj.imu(0.5, 0.1, 0.0) == pytest.approx((0.15, 0.3))
    assert inj.active_names(0.5) == ['hot_gyro']


def test_noise_is_reproducible_from_seed():
    def run(seed):
        inj = injector({'type': 'imu_noise', 'start': 0, 'duration': 1}, seed=seed)
        return [inj.imu(t, 0.0, 0.0) for t in np.linspace(0, 0.9, 10)]
    assert run(3) == run(3)
    assert run(3) != run(4)


def test_rejects_unknown_types_and_parameters():
    with pytest.raises(ValueError, match='unknown disturbance type'):
        injector({'type': 'gremlins', 'start': 0, 'duration': 1})
    with pytest.raises(ValueError, match='unknown parameters'):
        injector({'type': 'wheel_slip', 'start': 0, 'duration': 1, 'factor': 2.0})


def test_bundled_scenarios_parse():
    from pathlib import Path
    files = sorted((Path(__file__).parents[1] / 'config' / 'scenarios').glob('*.yaml'))
    assert files
    for f in files:
        assert DisturbanceInjector.from_yaml(str(f)).events, f.name
