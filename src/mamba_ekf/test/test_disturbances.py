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


# ------------------------------------------------------------ long-memory faults
def test_tyre_deflation_ramps_and_holds_a_seeded_radius_error():
    ev = {'type': 'tyre_deflation', 'start': 10, 'ramp': 100, 'radius_error': [-0.06, -0.03]}
    a, b, c = injector(ev, seed=0), injector(ev, seed=0), injector(ev, seed=1)
    err = a.events[0].params['radius_error']
    assert -0.06 <= err <= -0.03 and err == b.events[0].params['radius_error']
    assert err != c.events[0].params['radius_error']
    assert a.events[0].end == float('inf')                    # lasts to the end
    assert a.wheel(5.0, 1.0, 0.2) == (1.0, 0.2)
    v, w = a.wheel(60.0, 1.0, 0.2)                            # half-way up the ramp
    assert v == pytest.approx(1.0 / (1 + 0.5 * err)) and w == pytest.approx(0.2 / (1 + 0.5 * err))
    for t in (110.0, 500.0, 5000.0):                          # held after the ramp
        assert a.wheel(t, 1.0, 0.2)[0] == pytest.approx(1.0 / (1 + err))
    assert a.active_names(5000.0) == ['tyre_deflation']
    # the noise stream of other events is unaffected by the parameter draw
    noise = {'type': 'wheel_noise', 'start': 0, 'duration': 1e4}
    assert injector(noise, seed=3).wheel(1.0, 0, 0) == injector(noise, ev, seed=3).wheel(1.0, 0, 0)


def test_payload_change_is_a_lagged_gain_on_the_wheel_channel():
    inj = injector({'type': 'payload_change', 'start': 10, 'ramp': 2, 'gain': 0.8, 'tau': 0.5})
    out = [inj.wheel(t, 1.0, 0.4) for t in np.arange(0.0, 30.0, 0.05)]
    t = np.arange(0.0, 30.0, 0.05)
    v = np.array([o[0] for o in out])
    assert np.allclose(v[t < 10], 1.0)
    assert np.all(np.diff(v[(t >= 10) & (t < 15)]) <= 1e-12)     # monotone towards the gain
    assert v[(t > 9.9) & (t < 10.5)].min() > 0.9                  # gradual, not a jump
    assert np.allclose(v[t > 20], 0.8) and np.allclose([o[1] for o in out[-10:]], 0.32)
    # the lag: a step in the input is followed with time constant tau
    inj = injector({'type': 'payload_change', 'start': 0, 'ramp': 0, 'gain': 1.0, 'tau': 0.5})
    inj.wheel(0.0, 0.0, 0.0)
    assert inj.wheel(0.5, 1.0, 0.0)[0] == pytest.approx(1 - np.exp(-1), rel=1e-6)
    with pytest.raises(ValueError, match='missing duration'):
        injector({'type': 'wheel_slip', 'start': 0})


def test_long_memory_scenario_labels_cover_the_affected_interval():
    from conftest import make_recording

    from mamba_ekf.experiments.inject import inject, load_scenario
    name, cfg = load_scenario('long_memory')
    clean = make_recording(duration=200.0, seed=5, name='clean')
    rec = inject(clean, cfg, seed=0, scenario_name=name)
    spans = {n: (s, e) for n, s, e in rec.label_intervals()}
    end = rec.label_t[-1]
    assert spans['tyre_deflation'] == (pytest.approx(30.0, abs=0.11), end)
    assert spans['payload_change'] == (pytest.approx(150.0, abs=0.11), end)
    assert rec.event_types() == {'tyre_deflation': 'tyre_deflation',
                                 'payload_change': 'payload_change'}
    changed = ~np.isclose(rec.wheel[:, 0], clean.wheel[:, 0])
    assert not changed[clean.wheel_t < 30.0].any()            # nothing before the onset
    assert changed[clean.wheel_t > 60.0].all()                # affected to the end
    assert rec.disturbed_mask(clean.wheel_t)[changed].all()   # every change is labelled
