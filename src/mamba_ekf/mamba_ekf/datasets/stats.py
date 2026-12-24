"""Calibration statistics of a recording, for matching the simulator to real data.

Works on any Recording .npz (converted Rosario sequences and our own simulated runs)
so both are measured the same way. Output is JSON:

* ``yaw_rate``: gain of wheel-odometry yaw rate over the true yaw rate (bias-corrected
  gyro; also against ground-truth yaw when present), overall and binned by turn rate
  and speed. For a skid-steer base with nominal track B, gain = B_eff / B (the
  effective track-width ratio); for an Ackermann base it is the steering-model error.
* ``longitudinal``: wheel speed vs ground-truth forward speed: scale/offset fit and
  slip ratio (wheel - true) / |wheel| binned by speed and acceleration.
* ``noise``: gyro/accel/wheel levels at standstill (raw rate) and residual std while
  moving.
* ``vibration``: imu_ax and imu_wz high-pass std, Welch spectrum band RMS, peak.
* ``command``: command -> wheel lag, gain and first-order time constant (if commands).
* ``driving``: speed / turn-rate / curvature / acceleration distribution.
* ``gps``: error of the filter's GPS against ground truth (if a datum is known).

    scripts/py.sh rosario_stats data/rosario/*.npz -o results/rosario_stats.json
    scripts/py.sh rosario_stats data/sim/*.npz -o results/sim_stats.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from mamba_ekf.datasets.rosario import forward_speed, to_enu, _interp_with_gaps
from mamba_ekf.recording import Recording

SPEED_BINS = [0.0, 0.3, 0.7, 1.2, np.inf]       # |v| [m/s]
TURN_BINS = [0.05, 0.15, 0.3, 0.6, np.inf]       # |w| [rad/s]
ACCEL_BINS = [-np.inf, -0.3, -0.1, 0.1, 0.3, np.inf]
BANDS = [(0.0, 1.0), (1.0, 5.0), (5.0, 10.0), (10.0, 20.0), (20.0, np.inf)]


# ------------------------------------------------------------------- helpers
def _zoh(grid, t, x):
    idx = np.clip(np.searchsorted(t, grid, side='right') - 1, 0, len(t) - 1)
    return x[idx]


def _box_mean(grid, t, x, width):
    """Mean of x over (g - width, g] for each grid time (via the running integral)."""
    integral = np.concatenate([[0.0], np.cumsum(0.5 * (x[1:] + x[:-1]) * np.diff(t))])
    lo = np.interp(grid - width, t, integral)
    hi = np.interp(grid, t, integral)
    return (hi - lo) / width


def _num(x):
    x = float(x)
    return x if np.isfinite(x) else None


def _pct(x, qs=(5, 25, 50, 75, 95)):
    x = x[np.isfinite(x)]
    if not len(x):
        return None
    return {f'p{q}': _num(np.percentile(x, q)) for q in qs}


def _binned(key, value, bins, min_count=10):
    out = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        sel = (key >= lo) & (key < hi) & np.isfinite(value)
        v = value[sel]
        out.append({'lo': _num(lo), 'hi': _num(hi), 'n': int(sel.sum()),
                    'median': _num(np.median(v)) if len(v) >= min_count else None,
                    'iqr': _num(np.subtract(*np.percentile(v, [75, 25])))
                    if len(v) >= min_count else None})
    return out


def _fit_gain(x, y):
    """Least squares y = k x through the origin, with R^2."""
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 10 or np.sum(x * x) < 1e-9:
        return {'gain': None, 'r2': None, 'n': int(len(x))}
    k = np.sum(x * y) / np.sum(x * x)
    ss = np.sum((y - y.mean()) ** 2)
    r2 = 1 - np.sum((y - k * x) ** 2) / ss if ss > 0 else None
    return {'gain': _num(k), 'r2': _num(r2) if r2 is not None else None, 'n': int(len(x))}


def welch(x, rate, nperseg=256):
    """One-sided PSD [unit^2/Hz] by Welch's method (Hann window, 50 % overlap)."""
    x = np.asarray(x, float) - np.mean(x)
    nperseg = min(nperseg, len(x))
    win = np.hanning(nperseg)
    step = nperseg // 2
    segs = [x[i:i + nperseg] for i in range(0, len(x) - nperseg + 1, max(step, 1))]
    psd = np.mean([np.abs(np.fft.rfft((s - s.mean()) * win)) ** 2 for s in segs], axis=0)
    psd /= rate * np.sum(win ** 2)
    psd[1:-1] *= 2
    return np.fft.rfftfreq(nperseg, 1.0 / rate), psd


def estimate_lag(t_in, x_in, t_out, y_out, max_lag=2.0, rate=50.0):
    """Delay of y after x [s] (peak cross-correlation of the demeaned signals), gain of
    y on the delayed x, and the first-order time constant that best explains y."""
    t0, t1 = max(t_in[0], t_out[0]), min(t_in[-1], t_out[-1])
    if t1 - t0 < 4 * max_lag:
        return None
    g = np.arange(t0, t1, 1.0 / rate)
    x, y = _zoh(g, t_in, x_in), _zoh(g, t_out, y_out)
    xd, yd = x - x.mean(), y - y.mean()
    if np.std(xd) < 1e-6 or np.std(yd) < 1e-6:
        return None
    lags = np.arange(0, int(max_lag * rate) + 1)
    corr = [np.dot(xd[:len(xd) - k], yd[k:]) / (len(xd) - k) for k in lags]
    k = int(lags[int(np.argmax(corr))])
    xs, ys = x[:len(x) - k], y[k:]
    gain = _fit_gain(xs, ys)['gain']
    best = (np.inf, 0.0)
    for tau in np.r_[0.0, np.arange(0.05, 2.01, 0.05)]:
        a = 1 - np.exp(-1.0 / (rate * tau)) if tau > 0 else 1.0
        f = np.empty_like(xs)
        f[0] = xs[0]
        for i in range(1, len(xs)):
            f[i] = f[i - 1] + a * (xs[i] - f[i - 1])
        err = np.mean((ys - (gain or 1.0) * f) ** 2)
        best = min(best, (err, tau))
    return {'lag_s': k / rate, 'gain': gain, 'tau_s': _num(best[1]),
            'corr_peak': _num(np.max(corr) / (np.std(xd) * np.std(yd)))}


# --------------------------------------------------------------- the frame
def labelled_mask(rec: Recording, t, margin: float = 1.0):
    """True at grid times inside (or within ``margin`` s of) any labelled event."""
    m = np.zeros(len(t), dtype=bool)
    for _, start, end in rec.label_intervals():
        m |= (t >= start - margin) & (t <= end + margin)
    return m


def aligned_frame(rec: Recording, rate: float = 10.0, max_gap: float = 0.6,
                  exclude_labels: bool = False) -> dict:
    """Signals on a common grid at the wheel-odometry rate; NaN where unknown.
    With ``exclude_labels`` samples near labelled events count as neither moving nor
    still, so calibration statistics only see fault-free driving."""
    if not len(rec.wheel_t) or not len(rec.imu_t):
        raise ValueError(f'{rec.name}: needs wheel and IMU streams')
    t0 = max(rec.wheel_t[0], rec.imu_t[0]) + 1.0 / rate
    t1 = min(rec.wheel_t[-1], rec.imu_t[-1])
    t = np.arange(t0, t1, 1.0 / rate)
    f = {'t': t,
         'wheel_v': _zoh(t, rec.wheel_t, rec.wheel[:, 0]),
         'wheel_w': _zoh(t, rec.wheel_t, rec.wheel[:, 1]),
         'imu_wz': _box_mean(t, rec.imu_t, rec.imu[:, 0], 1.0 / rate),
         'imu_ax': _box_mean(t, rec.imu_t, rec.imu[:, 1], 1.0 / rate)}
    nan = np.full(len(t), np.nan)
    f['v_true'], f['w_gt'] = nan.copy(), nan.copy()
    if len(rec.gt_t) >= 3:
        f['v_true'] = forward_speed(rec.gt_t, rec.gt, t, max_gap)
        w_gt = np.gradient(np.unwrap(rec.gt[:, 2]), rec.gt_t)
        f['w_gt'] = _interp_with_gaps(t, rec.gt_t, w_gt, max_gap)
    f['a_true'] = np.gradient(f['v_true'], t) if np.isfinite(f['v_true']).sum() > 2 else nan
    f['cmd_v'], f['cmd_w'] = nan.copy(), nan.copy()
    if len(rec.cmd_t):
        f['cmd_v'] = _zoh(t, rec.cmd_t, rec.cmd[:, 0])
        f['cmd_w'] = _zoh(t, rec.cmd_t, rec.cmd[:, 1])
    has_gt = np.isfinite(f['v_true'])
    # standstill: not translating and not turning in place (skid-steer pivots)
    no_turn = (np.abs(f['wheel_w']) < 0.02) & ~(np.abs(f['w_gt']) > 0.02)
    f['still'] = no_turn & np.where(
        has_gt, (np.abs(f['v_true']) < 0.03) & (np.abs(f['wheel_v']) < 0.02),
        np.abs(f['wheel_v']) < 0.01)
    f['speed'] = np.where(has_gt, np.abs(f['v_true']), np.abs(f['wheel_v']))
    f['moving'] = ~f['still'] & ((f['speed'] > 0.1) | (np.abs(f['wheel_w']) > 0.05))
    if exclude_labels:
        bad = labelled_mask(rec, t)
        f['still'] &= ~bad
        f['moving'] &= ~bad
        f['excluded_fraction'] = float(bad.mean())
    still = f['still']
    f['gyro_bias'] = float(np.mean(f['imu_wz'][still])) if still.sum() >= 10 else 0.0
    f['w_ref'] = f['imu_wz'] - f['gyro_bias']
    return f


def frame_stats(f: dict) -> dict:
    mv = f['moving']
    w_ref, w_gt = f['w_ref'], f['w_gt']
    turning = mv & (np.abs(w_ref) > TURN_BINS[0])
    ratio = np.where(turning, f['wheel_w'] / np.where(turning, w_ref, 1.0), np.nan)
    out = {'samples': int(len(f['t'])), 'rate_hz': _num(1 / np.median(np.diff(f['t'])))}
    out['yaw_rate'] = {
        'vs_gyro': _fit_gain(w_ref[turning], f['wheel_w'][turning]),
        'vs_gt': _fit_gain(w_gt[turning], f['wheel_w'][turning]),
        'gyro_vs_gt': _fit_gain(w_gt[turning], w_ref[turning]),
        'ratio_by_turn_rate': _binned(np.abs(w_ref), ratio, TURN_BINS),
        'ratio_by_speed': _binned(f['speed'], ratio, SPEED_BINS),
        'gyro_bias': _num(f['gyro_bias']),
    }
    v, wv = f['v_true'], f['wheel_v']
    lon_ok = mv & np.isfinite(v)
    slip = np.where(lon_ok & (np.abs(wv) > 0.2), (wv - v) / np.where(np.abs(wv) > 0.2, np.abs(wv), 1), np.nan)
    fit = {'scale': None, 'offset': None}
    if lon_ok.sum() >= 10:
        A = np.column_stack([v[lon_ok], np.ones(lon_ok.sum())])
        (k, b), *_ = np.linalg.lstsq(A, wv[lon_ok], rcond=None)
        fit = {'scale': _num(k), 'offset': _num(b)}
    out['longitudinal'] = {
        'fit_wheel_on_true': fit, 'n': int(lon_ok.sum()),
        'slip_ratio': _pct(slip),
        'slip_by_speed': _binned(np.abs(v), slip, SPEED_BINS),
        'slip_by_accel': _binned(f['a_true'], slip, ACCEL_BINS),
    }
    st = f['still']
    out['residual_moving'] = {
        'wheel_v_minus_true_std': _num(np.nanstd(wv[lon_ok] - v[lon_ok])) if lon_ok.any() else None,
        'wheel_w_minus_gyro_std': _num(np.std(f['wheel_w'][mv] - w_ref[mv])) if mv.any() else None,
        'gyro_minus_gt_yaw_rate_std': _num(np.nanstd(w_ref[mv] - w_gt[mv]))
        if np.isfinite(w_gt[mv]).any() else None,
    }
    out['standstill_frame'] = {
        'fraction': _num(st.mean()),
        'wheel_v_std': _num(np.std(wv[st])) if st.sum() >= 10 else None,
        'wheel_w_std': _num(np.std(f['wheel_w'][st])) if st.sum() >= 10 else None,
    }
    speed_sig = np.where(np.isfinite(v), v, wv)
    curv = np.where(mv & (np.abs(speed_sig) > 0.2), w_ref / np.where(np.abs(speed_sig) > 0.2, speed_sig, 1), np.nan)
    dt = 1 / out['rate_hz']
    out['driving'] = {
        'duration_s': _num(len(f['t']) * dt),
        'distance_m': _num(np.nansum(np.abs(speed_sig)) * dt),
        'stationary_fraction': _num(st.mean()),
        'reversing_fraction': _num(np.mean(speed_sig < -0.1)),
        'speed_abs': _pct(np.abs(speed_sig[mv])),
        'yaw_rate_abs': _pct(np.abs(w_ref[mv])),
        'curvature_abs': _pct(np.abs(curv)),
        'accel': _pct(f['a_true'][mv]),
        'speed_hist': {'edges': [0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0],
                       'counts': np.histogram(np.abs(speed_sig[mv]),
                                              [0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0])[0].tolist()},
    }
    if np.isfinite(f['cmd_v']).any():
        out['command_tracking'] = {
            'wheel_v_minus_cmd_v_std': _num(np.std(wv - f['cmd_v'])),
            'wheel_w_minus_cmd_w_std': _num(np.std(f['wheel_w'] - f['cmd_w'])),
        }
    return out


def raw_stats(rec: Recording, f: dict, imu_rate: float = 100.0) -> dict:
    """Statistics needing the raw IMU stream: standstill noise, vibration, spectra."""
    still_raw = _zoh(rec.imu_t, f['t'], f['still'].astype(float)) > 0.5
    move_raw = _zoh(rec.imu_t, f['t'], f['moving'].astype(float)) > 0.5
    inside = (rec.imu_t >= f['t'][0]) & (rec.imu_t <= f['t'][-1])
    still_raw &= inside
    move_raw &= inside
    wz, ax = rec.imu[:, 0], rec.imu[:, 1]
    out = {'imu_rate_hz': _num(1 / np.median(np.diff(rec.imu_t)))}
    out['standstill'] = {
        'n': int(still_raw.sum()),
        'gyro_wz_mean': _num(wz[still_raw].mean()) if still_raw.sum() >= 50 else None,
        'gyro_wz_std': _num(wz[still_raw].std()) if still_raw.sum() >= 50 else None,
        'accel_ax_mean': _num(ax[still_raw].mean()) if still_raw.sum() >= 50 else None,
        'accel_ax_std': _num(ax[still_raw].std()) if still_raw.sum() >= 50 else None,
    }
    # vibration: deviation from a 1 s moving average (the slow, "real" motion)
    hp_ax = ax - _box_mean(rec.imu_t, rec.imu_t, ax, 1.0)
    hp_wz = wz - _box_mean(rec.imu_t, rec.imu_t, wz, 1.0)
    vib = {}
    for name, sel in (('moving', move_raw), ('standstill', still_raw)):
        ok = sel & (rec.imu_t > rec.imu_t[0] + 1.0)
        vib[name] = {'imu_ax_hp_std': _num(hp_ax[ok].std()) if ok.sum() >= 50 else None,
                     'imu_wz_hp_std': _num(hp_wz[ok].std()) if ok.sum() >= 50 else None}
    g = np.arange(f['t'][0], f['t'][-1], 1.0 / imu_rate)
    spectra = {}
    if len(g) >= 256:
        for name, x in (('imu_ax', ax), ('imu_wz', wz)):
            freq, psd = welch(np.interp(g, rec.imu_t, x), imu_rate)
            df = freq[1] - freq[0]
            bands = []
            for lo, hi in BANDS:
                sel = (freq >= lo) & (freq < hi) & (freq > 0)
                bands.append({'lo': lo, 'hi': _num(hi),
                              'rms': _num(np.sqrt(np.sum(psd[sel]) * df)) if sel.any() else None})
            above = freq >= 1.0
            spectra[name] = {'bands': bands, 'total_rms': _num(np.sqrt(np.sum(psd[1:]) * df)),
                             'peak_hz_above_1hz': _num(freq[above][np.argmax(psd[above])])
                             if above.any() else None}
    vib['spectrum_resample_hz'] = imu_rate
    vib['spectrum'] = spectra
    out['vibration'] = vib
    return out


def command_stats(rec: Recording) -> dict | None:
    if not len(rec.cmd_t) or not len(rec.wheel_t):
        return None
    return {'v': estimate_lag(rec.cmd_t, rec.cmd[:, 0], rec.wheel_t, rec.wheel[:, 0]),
            'w': estimate_lag(rec.cmd_t, rec.cmd[:, 1], rec.wheel_t, rec.wheel[:, 1])}


def gps_stats(rec: Recording) -> dict | None:
    datum = np.asarray(rec.gps_datum, float)
    if not len(rec.gps_t) or len(rec.gt_t) < 2 or not np.all(np.isfinite(datum)):
        return None
    xy = to_enu(rec.gps[:, 0], rec.gps[:, 1], datum)
    ref = np.column_stack([_interp_with_gaps(rec.gps_t, rec.gt_t, rec.gt[:, k], 0.6)
                           for k in range(2)])
    err = xy - ref
    ok = np.all(np.isfinite(err), axis=1)
    if ok.sum() < 5:
        return None
    err = err[ok]
    return {'n': int(ok.sum()), 'rate_hz': _num(1 / np.median(np.diff(rec.gps_t))),
            'mean_en': [_num(v) for v in err.mean(axis=0)],
            'std_en': [_num(v) for v in err.std(axis=0)],
            'horizontal_rms': _num(np.sqrt(np.mean(np.sum(err ** 2, axis=1))))}


def recording_stats(rec: Recording, rate: float = 10.0, imu_rate: float = 100.0,
                    exclude_labels: bool = False) -> dict:
    f = aligned_frame(rec, rate, exclude_labels=exclude_labels)
    out = {'name': rec.name, **frame_stats(f), 'raw_imu': raw_stats(rec, f, imu_rate),
           'command': command_stats(rec), 'gps': gps_stats(rec)}
    types = sorted(set(rec.event_types().values()))
    out['labels'] = {'events': len(rec.label_intervals()), 'types': types,
                     'excluded_fraction': f.get('excluded_fraction', 0.0)}
    return out


def pooled_stats(recs: list[Recording], rate: float = 10.0,
                 exclude_labels: bool = False) -> dict:
    """Frame statistics over all recordings' samples together."""
    frames = [aligned_frame(r, rate, exclude_labels=exclude_labels) for r in recs]
    keys = [k for k, v in frames[0].items() if isinstance(v, np.ndarray) and v.ndim == 1
            and len(v) == len(frames[0]['t'])]
    pooled = {k: np.concatenate([fr[k] for fr in frames]) for k in keys}
    pooled['t'] = np.arange(len(pooled['t'])) / rate     # only spacing matters
    pooled['gyro_bias'] = float('nan')
    pooled['a_true'] = np.concatenate([fr['a_true'] for fr in frames])
    return frame_stats(pooled)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('recordings', nargs='+', help='Recording .npz files')
    ap.add_argument('-o', '--out', help='JSON output (default: stdout)')
    ap.add_argument('--rate', type=float, default=10.0, help='analysis grid [Hz]')
    ap.add_argument('--imu-rate', type=float, default=100.0,
                    help='IMU resampling rate for spectra [Hz] (same for sim and real)')
    ap.add_argument('--exclude-labels', action='store_true',
                    help='leave out samples within 1 s of labelled events (calibrate '
                         'on fault-free driving only)')
    args = ap.parse_args(argv)
    recs = [Recording.load(p) for p in args.recordings]
    result = {'recordings': {r.name: recording_stats(r, args.rate, args.imu_rate,
                                                     args.exclude_labels) for r in recs}}
    if len(recs) > 1:
        result['pooled'] = pooled_stats(recs, args.rate, args.exclude_labels)
    text = json.dumps(result, indent=2)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text)
        print(f'wrote {args.out}')
    else:
        print(text)


if __name__ == '__main__':
    main()
