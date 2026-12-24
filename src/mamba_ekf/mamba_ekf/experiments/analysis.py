"""Statistics, tables and figures for experiment results.

    ros2 run mamba_ekf analyze_experiment results/paper

Statistical protocol:
  * An *episode* is recording x scenario x injection seed. Learned methods are
    first averaged over training seeds per episode; the spread across training
    seeds is reported separately as ``seed_std``.
  * Episodes injected into the same recording share its trajectory and sensor
    noise, so they are not independent. With ``analysis.unit: recording`` (the
    default) episodes are averaged per recording first and every statistic uses
    recordings as the independent samples; ``unit: episode`` treats episodes as
    independent (only defensible when each episode is a separate recording).
  * Summary: mean and standard deviation over units, and a 95% percentile
    bootstrap confidence interval of the mean (resampling units).
  * Comparisons against a study's reference method are paired by unit: two-sided
    Wilcoxon signed-rank test (exact for small n), Holm-Bonferroni correction
    across the methods of a study (per metric and scenario), matched-pairs
    rank-biserial correlation as effect size, and the win rate. With n units the
    smallest attainable p is 2 / 2^n, so n < 6 can never reach p < 0.05; such
    comparisons are flagged ``testable = False``.

Outputs in <results>/analysis: CSV tables, LaTeX tables (need the booktabs and
graphicx packages), report.md and figures/*.pdf|png.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from mamba_ekf.experiments.config import SWEEP_SEP, method_models

# metric -> (label, better, scale for display); better=None for metrics with a target
# value instead of a direction (NEES ~2, coverage ~95%): summarised, never tested
METRICS = {
    'rmse_pos': ('Pos. RMSE [m]', 'min', 1.0),
    'rmse_yaw_deg': ('Yaw RMSE [deg]', 'min', 1.0),
    'rmse_speed': ('Speed RMSE [m/s]', 'min', 1.0),
    'mae_pos': ('Pos. MAE [m]', 'min', 1.0),
    'drift_pct': ('Final drift [% of distance]', 'min', 1.0),
    'outage_drift_per_m': ('Outage drift [m/m]', 'min', 1.0),
    'max_pos': ('Max error [m]', 'min', 1.0),
    'event_rmse': ('RMSE during dist. [m]', 'min', 1.0),
    'event_peak': ('Peak error [m]', 'min', 1.0),
    'recovery_time': ('Recovery [s]', 'min', 1.0),
    'recovered_frac': ('Recovered [%]', 'max', 100.0),
    'detection_latency': ('Detection [s]', 'min', 1.0),
    'detected_frac': ('Detected [%]', 'max', 100.0),
    'false_alarm_rate': ('False alarms [%]', 'min', 100.0),
    'auroc': ('AUROC', 'max', 1.0),
    'nees_pos': ('Pos. NEES (2 = consistent)', None, 1.0),
    'nees_cov95': ('95% bound coverage [%]', None, 100.0),
}
PRIMARY = 'rmse_pos'
OVERVIEW = ['rmse_pos', 'rmse_yaw_deg', 'max_pos', 'event_peak', 'recovery_time',
            'recovered_frac', 'detection_latency', 'false_alarm_rate']
CONSISTENCY = ['nees_pos', 'nees_cov95', 'auroc', 'mae_pos', 'rmse_speed', 'drift_pct',
               'outage_drift_per_m']
EVENT_METRICS = {'rmse_during': ('RMSE [m]', 'min'), 'peak_error': ('Peak [m]', 'min'),
                 'recovery_time': ('Recovery [s]', 'min'),
                 'detection_latency': ('Detection [s]', 'min')}
ALL = 'all'


# ------------------------------------------------------------------- loading
def load_runs(exp, out: Path, studies=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Runs and events of the current method definitions (stale hashes ignored).

    Results are stored per definition hash; methods with identical definitions
    share them, and labels come from the current config.
    """
    by_hash = {}
    for name in exp.study_methods(studies):
        by_hash.setdefault(exp.method_hash(name), []).append(name)
    rows, events, roc_rows = [], [], []
    for path in sorted((out / 'runs').glob('*.json')):
        r = json.loads(path.read_text())
        for name in by_hash.get(r['method_hash'], []):
            meta = {'method': name, 'label': exp.methods[name]['label'],
                    **{k: r[k] for k in ('train_seed', 'episode', 'recording', 'scenario',
                                         'injection_seed')}}
            rows.append({**meta, **r['metrics']})
            events += [{**meta, **e} for e in r['events']]
            roc = r.get('roc') or {}
            for i, tau in enumerate(roc.get('thresholds', [])):
                roc_rows.append({**meta, 'threshold': tau, 'false_alarm': roc['false_alarm'][i],
                                 'detected': roc['detected'][i], 'delay': roc['delay'][i]})
    runs = pd.DataFrame(rows)
    ev = pd.DataFrame(events)
    for df in (runs, ev):
        if len(df):
            df['train_seed'] = df['train_seed'].astype('object')
    runs, ev = runs.fillna(value=np.nan), ev.fillna(value=np.nan)
    runs.attrs['roc'] = roc_rows      # detection curves, one row per run and threshold
    return runs, ev


# ---------------------------------------------------------------- statistics
def bootstrap_ci(x: np.ndarray, rng, n=2000, level=0.95):
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return (np.nan, np.nan)
    means = rng.choice(x, size=(n, len(x)), replace=True).mean(axis=1)
    lo, hi = np.percentile(means, [(1 - level) / 2 * 100, (1 + level) / 2 * 100])
    return float(lo), float(hi)


def episode_level(runs: pd.DataFrame, metrics) -> pd.DataFrame:
    """Average learned methods over training seeds, per episode."""
    keys = ['method', 'label', 'episode', 'recording', 'scenario', 'injection_seed']
    cols = [m for m in metrics if m in runs]
    return (runs.groupby(keys, dropna=False)[cols].mean().reset_index())


def unit_values(ep: pd.DataFrame, method: str, mask, unit: str) -> pd.DataFrame:
    """Per-unit metric values of one method within a scenario mask."""
    sub = ep[(ep.method == method) & mask(ep)]
    if unit == 'episode':
        return sub.set_index('episode')
    cols = [m for m in METRICS if m in sub]
    return sub.groupby('recording')[cols].mean()


def min_attainable_p(n: int) -> float:
    return 2.0 / 2 ** n if n > 0 else 1.0


def seed_spread(runs: pd.DataFrame, metric: str, method: str, scenario_mask) -> float:
    sub = runs[(runs.method == method) & scenario_mask(runs)]
    seeds = sub.dropna(subset=['train_seed'])
    if seeds['train_seed'].nunique() < 2:
        return np.nan
    return float(seeds.groupby('train_seed')[metric].mean().std(ddof=1))


def scenario_masks(scenarios):
    masks = {s: (lambda df, s=s: df.scenario == s) for s in scenarios}
    disturbed = [s for s in scenarios if s != 'clean']
    if len(disturbed) > 1:
        masks[ALL] = lambda df: df.scenario.isin(disturbed)
    return masks


def summarize(runs: pd.DataFrame, ep: pd.DataFrame, study, scenarios, ap) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    rows = []
    for method in study.methods:
        for scen, mask in scenario_masks(scenarios).items():
            sub = ep[(ep.method == method) & mask(ep)]
            if not len(sub):
                continue
            units = unit_values(ep, method, mask, ap.unit)
            for metric in METRICS:
                if metric not in units:
                    continue
                x = units[metric].to_numpy(dtype=float)
                finite = x[np.isfinite(x)]
                lo, hi = bootstrap_ci(x, rng, n=ap.bootstrap)
                rows.append({
                    'study': study.name, 'method': method, 'label': sub.label.iloc[0],
                    'scenario': scen, 'metric': metric,
                    'mean': float(finite.mean()) if len(finite) else np.nan,
                    'std': float(finite.std(ddof=1)) if len(finite) > 1 else np.nan,
                    'median': float(np.median(finite)) if len(finite) else np.nan,
                    'ci_lo': lo, 'ci_hi': hi, 'n': int(len(finite)), 'unit': ap.unit,
                    'n_episodes': int(sub[metric].notna().sum()),
                    'seed_std': seed_spread(runs, metric, method, mask)})
    return pd.DataFrame(rows)


def holm(pvalues: np.ndarray) -> np.ndarray:
    p = np.asarray(pvalues, dtype=float)
    out = np.full_like(p, np.nan)
    valid = np.flatnonzero(np.isfinite(p))
    order = valid[np.argsort(p[valid])]
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(order) - rank) * p[i])
        out[i] = min(1.0, running)
    return out


def paired_tests(ep: pd.DataFrame, study, scenarios, ap) -> pd.DataFrame:
    if not study.reference:
        return pd.DataFrame()
    rows = []
    for scen, mask in scenario_masks(scenarios).items():
        ref = unit_values(ep, study.reference, mask, ap.unit)
        for metric, (_, better, _) in METRICS.items():
            if metric not in ref or better is None:
                continue
            block = []
            for method in study.methods:
                if method == study.reference:
                    continue
                other = unit_values(ep, method, mask, ap.unit)
                if metric not in other:
                    continue
                joined = pd.concat([other[metric], ref[metric]], axis=1, keys=['m', 'r'],
                                   join='inner').dropna()
                d = (joined.m - joined.r).to_numpy()
                n = len(d)
                row = {'study': study.name, 'method': method, 'reference': study.reference,
                       'scenario': scen, 'metric': metric, 'n': n, 'unit': ap.unit,
                       'testable': min_attainable_p(n) < ap.alpha,
                       'mean_diff': float(d.mean()) if n else np.nan,
                       'median_diff': float(np.median(d)) if n else np.nan,
                       'rel_change_pct': (float(100 * d.mean() / joined.r.mean())
                                          if n and joined.r.mean() != 0 else np.nan),
                       'p': np.nan, 'effect_rb': np.nan, 'win_rate': np.nan}
                if n:
                    sign = -1.0 if better == 'min' else 1.0
                    row['win_rate'] = float(np.mean(sign * d > 0))  # method better than ref
                nz = d[d != 0]
                if len(nz) >= 2:
                    row['p'] = float(stats.wilcoxon(nz).pvalue)     # exact for small n
                    ranks = stats.rankdata(np.abs(nz))
                    row['effect_rb'] = float((ranks[nz > 0].sum() - ranks[nz < 0].sum())
                                             / ranks.sum())
                elif n and not len(nz):
                    row['p'] = 1.0
                block.append(row)
            p_adj = holm([r['p'] for r in block])
            for r, pa in zip(block, p_adj):
                r['p_holm'] = pa
                r['significant'] = bool(np.isfinite(pa) and pa < ap.alpha)
            rows += block
    return pd.DataFrame(rows)


def event_summary(ev: pd.DataFrame, study, ap) -> pd.DataFrame:
    if not len(ev):
        return pd.DataFrame()
    sub = ev[ev.method.isin(study.methods)].copy()
    sub['type'] = sub['name']
    keys = ['method', 'label', 'recording' if ap.unit == 'recording' else 'episode', 'type']
    per_ep = sub.groupby(keys, dropna=False)[list(EVENT_METRICS)].mean().reset_index()
    rows = []
    for (method, label, etype), g in per_ep.groupby(['method', 'label', 'type']):
        row = {'study': study.name, 'method': method, 'label': label, 'event': etype,
               'n': len(g), 'recovered_frac': float(np.isfinite(g.recovery_time).mean())}
        for metric in EVENT_METRICS:
            x = g[metric].to_numpy(dtype=float)
            x = x[np.isfinite(x)]
            row[f'{metric}_mean'] = float(x.mean()) if len(x) else np.nan
            row[f'{metric}_std'] = float(x.std(ddof=1)) if len(x) > 1 else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------- tables
def _tex(s: str) -> str:
    for a, b in (('\\', r'\textbackslash{}'), ('&', r'\&'), ('%', r'\%'), ('_', r'\_'),
                 ('#', r'\#'), ('χ²', r'$\chi^2$'), ('×', r'$\times$'), ('±', r'$\pm$'),
                 ('†', r'$^{\dagger}$'), ('‡', r'$^{\ddagger}$'), ('τ', r'$\tau$'),
                 ('≤', r'$\leq$'), ('<', r'$<$'), ('>', r'$>$')):
        s = s.replace(a, b)
    return s


def _fmt(mean, std, digits=2, scale=1.0):
    if not np.isfinite(mean):
        return '--'
    s = f'{mean * scale:.{digits}f}'
    if np.isfinite(std):
        s += f' ± {std * scale:.{digits}f}'
    return s


def _cell_table(summary, tests, study, columns, metric_of, scen_of, extra_cols=None):
    """Build {method: [cells]} with best bolded and significance markers."""
    cells, best = {}, {}
    for col in columns:
        metric, scen = metric_of(col), scen_of(col)
        better = METRICS[metric][1]
        sub = summary[(summary.metric == metric) & (summary.scenario == scen)]
        if better is not None and len(sub) and sub['mean'].notna().any():
            best[col] = (sub.loc[sub['mean'].idxmin() if better == 'min'
                                 else sub['mean'].idxmax(), 'method'])
    for method in study.methods:
        row = []
        for col in columns:
            metric, scen = metric_of(col), scen_of(col)
            s = summary[(summary.method == method) & (summary.metric == metric)
                        & (summary.scenario == scen)]
            if not len(s):
                row.append(('--', False, ''))
                continue
            s = s.iloc[0]
            text = _fmt(s['mean'], s['std'], scale=METRICS[metric][2])
            mark = ''
            if len(tests) and method != study.reference:
                t = tests[(tests.method == method) & (tests.metric == metric)
                          & (tests.scenario == scen)]
                if len(t) and t.iloc[0]['significant']:
                    worse = (t.iloc[0]['mean_diff'] > 0) == (METRICS[metric][1] == 'min')
                    mark = '-' if worse else '+'
            row.append((text, best.get(col) == method, mark))
        cells[method] = row + (extra_cols(method) if extra_cols else [])
    return cells


def _render(cells, study, labels, header, caption, fmt, tag=''):
    lines = []
    # wide tables span both columns of a two-column paper (same as table otherwise)
    env = 'table*' if len(header) > 6 else 'table'
    if fmt == 'tex':
        lines += [rf'\begin{{{env}}}[t]', r'\centering', r'\small',
                  rf'\caption{{{_tex(caption)}}}',
                  rf'\label{{tab:{study.name}{"-" + tag if tag else ""}}}',
                  # scale to the column width (requires \usepackage{graphicx})
                  r'\resizebox{\linewidth}{!}{%',
                  r'\begin{tabular}{l' + 'c' * len(header) + '}', r'\toprule',
                  'Method & ' + ' & '.join(_tex(h) for h in header) + r' \\', r'\midrule']
        for method, row in cells.items():
            out = []
            for text, is_best, mark in row:
                t = text.replace('±', r'$\pm$')
                if is_best:
                    t = rf'\textbf{{{t}}}'
                if mark:
                    t += r'$^{\dagger}$' if mark == '+' else r'$^{\ddagger}$'
                out.append(t)
            lines.append(_tex(labels[method]) + ' & ' + ' & '.join(out) + r' \\')
        lines += [r'\bottomrule', r'\end{tabular}%', '}', rf'\end{{{env}}}']
    else:
        lines += ['| Method | ' + ' | '.join(header) + ' |',
                  '|---|' + '---|' * len(header)]
        for method, row in cells.items():
            out = []
            for text, is_best, mark in row:
                t = f'**{text}**' if is_best else text
                out.append(t + {'+': ' †', '-': ' ‡', '': ''}[mark])
            lines.append(f'| {labels[method]} | ' + ' | '.join(out) + ' |')
    return '\n'.join(lines) + '\n'


def write_tables(summary, tests, events, study, scenarios, latency, out: Path, ap):
    labels = (summary.drop_duplicates('method').set_index('method')['label'].to_dict())
    labels = {m: labels.get(m, m) for m in study.methods}
    n_units = int(summary['n'].max()) if len(summary) else 0
    unit_word = 'recordings' if ap.unit == 'recording' else 'episodes'
    ref_note = ''
    if study.reference:
        ref_note = (f' † / ‡: significantly better / worse than {labels.get(study.reference)} '
                    f'(paired Wilcoxon over {n_units} {unit_word}, Holm-corrected '
                    f'p < {ap.alpha}).')
        if min_attainable_p(n_units) >= ap.alpha:
            ref_note += (f' With {n_units} {unit_word} no comparison can reach significance '
                         f'(smallest attainable p = {min_attainable_p(n_units):.3g}).')
    scen_cols = [s for s in scenarios if s != 'clean'] + (
        [ALL] if len([s for s in scenarios if s != 'clean']) > 1 else [])
    if 'clean' in scenarios:
        scen_cols.append('clean')
    md = [f'## Study: {study.name}\n', f'{study.description}\n' if study.description else '']

    # 1) primary metric per scenario
    cells = _cell_table(summary, tests, study, scen_cols, lambda c: PRIMARY, lambda c: c)
    cap = (f'{METRICS[PRIMARY][0]} per scenario (mean ± std over {unit_word}; best in bold).'
           + ref_note)
    for fmt in ('tex', 'md'):
        text = _render(cells, study, labels, scen_cols, cap, fmt, tag='rmse')
        if fmt == 'tex':
            (out / f'{study.name}_rmse.tex').write_text(text)
        else:
            md += [f'### {METRICS[PRIMARY][0]} per scenario\n', text, ref_note + '\n']

    # 2) overview of all metrics over disturbed scenarios
    overall_scen = ALL if ALL in scen_cols else scen_cols[0]
    metrics = [m for m in OVERVIEW if (summary.metric == m).any()]

    def extra(method):
        spec_lat = latency.get(method)
        if not latency:
            return []
        if spec_lat is None:
            return [('--', False, ''), ('--', False, '')]
        ms = spec_lat.get('window_ms')
        return [(f'{spec_lat["params"] / 1e3:.1f}k', False, ''),
                (f'{ms:.2f}' if ms is not None else '--', False, '')]

    header = [METRICS[m][0] for m in metrics] + (['Params', 'Latency [ms]'] if latency else [])
    cells = _cell_table(summary, tests, study, metrics, lambda c: c, lambda c: overall_scen,
                        extra_cols=extra)
    scen_text = ('all disturbed scenarios' if overall_scen == ALL
                 else f'scenario {overall_scen}')
    cap = (f'All metrics over {scen_text}. Recovery time is averaged over the '
           'disturbances that were recovered from; see Recovered.' + ref_note)
    (out / f'{study.name}_overview.tex').write_text(
        _render(cells, study, labels, header, cap, 'tex', tag='overview'))
    md += [f'### All metrics ({overall_scen})\n',
           _render(cells, study, labels, header, cap, 'md')]

    # 2b) consistency and detection quality (no bolding for target-valued metrics)
    metrics = [m for m in CONSISTENCY if (summary.metric == m).any()
               and summary[summary.metric == m]['mean'].notna().any()]
    if metrics:
        header = [METRICS[m][0] for m in metrics]
        cells = _cell_table(summary, tests, study, metrics, lambda c: c,
                            lambda c: overall_scen)
        cap = (f'Filter consistency and detection quality over {scen_text}. A consistent '
               'filter has a mean position NEES of 2 and keeps the error inside its 95% '
               'bound 95% of the time; AUROC rates the anomaly score against the '
               'disturbance labels (0.5 = chance).' + ref_note)
        (out / f'{study.name}_consistency.tex').write_text(
            _render(cells, study, labels, header, cap, 'tex', tag='consistency'))
        md += [f'### Consistency and detection ({overall_scen})\n',
               _render(cells, study, labels, header, cap, 'md')]

    # 3) per disturbance type
    if len(events):
        types = sorted(events.event.unique())
        for metric in ('recovery_time', 'detection_latency'):
            header = types
            lines_cells = {}
            for method in study.methods:
                row = []
                for etype in types:
                    e = events[(events.method == method) & (events.event == etype)]
                    if not len(e):
                        row.append(('--', False, ''))
                        continue
                    e = e.iloc[0]
                    row.append((_fmt(e[f'{metric}_mean'], e[f'{metric}_std']), False, ''))
                lines_cells[method] = row
            cap = f'{EVENT_METRICS[metric][0]} per disturbance type (mean ± std).'
            (out / f'{study.name}_{metric}_by_event.tex').write_text(
                _render(lines_cells, study, labels, header, cap, 'tex', tag=metric.replace('_', '-')))
            md += [f'### {EVENT_METRICS[metric][0]} per disturbance type\n',
                   _render(lines_cells, study, labels, header, cap, 'md')]
    return '\n'.join(md)


def detection_curves(roc_rows: list[dict], study, unit: str) -> pd.DataFrame:
    """Mean false-alarm rate, detected fraction and delay per method and threshold.

    Averaged over training seeds and episodes per unit first (as for every other
    metric), then over units; disturbed scenarios only (clean runs have no events).
    """
    if not roc_rows:
        return pd.DataFrame()
    df = pd.DataFrame(roc_rows)
    df = df[df.method.isin(study.methods) & (df.scenario != 'clean')]
    if not len(df):
        return pd.DataFrame()
    u = 'recording' if unit == 'recording' else 'episode'
    per_unit = (df.groupby(['method', 'label', u, 'threshold'])
                [['false_alarm', 'detected', 'delay']].mean().reset_index())
    out = (per_unit.groupby(['method', 'label', 'threshold'])
           [['false_alarm', 'detected', 'delay']].mean().reset_index())
    out['n'] = per_unit.groupby(['method', 'label', 'threshold']).size().values
    out.insert(0, 'study', study.name)
    return out


def write_detection_figure(curves: pd.DataFrame, study, out: Path):
    """Detected fraction and delay against false-alarm rate (threshold swept)."""
    if not len(curves):
        return
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.4))
    for method in study.methods:
        c = curves[curves.method == method].sort_values('threshold')
        if not len(c) or c.false_alarm.isna().all():
            continue
        kw = {'marker': 'o', 'ms': 3, 'label': c.label.iloc[0]}
        if method == study.reference:
            kw.update(lw=2.2, color='black')
        a1.plot(100 * c.false_alarm, 100 * c.detected, **kw)
        a2.plot(100 * c.false_alarm, c.delay, **kw)
    for ax in (a1, a2):
        ax.set_xscale('symlog', linthresh=0.1)
        ax.set_xlabel('False alarms [% of nominal time]')
        ax.grid(alpha=0.3)
    a1.set_ylabel('Disturbances detected [%]')
    a2.set_ylabel('Detection delay [s]')
    a1.legend(fontsize=7)
    fig.suptitle(f'{study.name}: detection vs false alarms (threshold swept)', fontsize=9)
    fig.tight_layout()
    for ext in ('pdf', 'png'):
        fig.savefig(out / f'{study.name}_detection.{ext}', dpi=150)
    plt.close(fig)


SWEEP_METRICS = ('rmse_pos', 'event_rmse', 'event_peak')


def sweep_summary(ep: pd.DataFrame, study, sweeps: dict, ap) -> pd.DataFrame:
    """Per method and severity value: mean and 95% bootstrap CI over units."""
    rng = np.random.default_rng(0)
    rows = []
    for sw in study.sweeps:
        info = sweeps[sw]
        for method in study.methods:
            for value, spec in info['specs'].items():
                mask = lambda df, n=spec['name']: df.scenario == n          # noqa: E731
                sub = ep[(ep.method == method) & mask(ep)]
                if not len(sub):
                    continue
                units = unit_values(ep, method, mask, ap.unit)
                for metric in SWEEP_METRICS:
                    if metric not in units:
                        continue
                    x = units[metric].to_numpy(dtype=float)
                    lo, hi = bootstrap_ci(x, rng, n=ap.bootstrap)
                    rows.append({'study': study.name, 'sweep': sw, 'param': info['param'],
                                 'value': value, 'method': method, 'label': sub.label.iloc[0],
                                 'metric': metric, 'mean': float(np.nanmean(x)),
                                 'ci_lo': lo, 'ci_hi': hi, 'n': int(np.isfinite(x).sum())})
    return pd.DataFrame(rows)


def write_sweep_figures(sw_sum: pd.DataFrame, study, out: Path, metric='event_rmse'):
    if not len(sw_sum):
        return
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names = list(dict.fromkeys(sw_sum.sweep))
    fig, axes = plt.subplots(1, len(names), figsize=(4.2 * len(names), 3.4), squeeze=False)
    for ax, sw in zip(axes[0], names):
        d = sw_sum[(sw_sum.sweep == sw) & (sw_sum.metric == metric)]
        for method in study.methods:
            c = d[d.method == method].sort_values('value')
            if not len(c):
                continue
            kw = {'marker': 'o', 'ms': 3, 'label': c.label.iloc[0]}
            if method == study.reference:
                kw.update(lw=2.2, color='black')
            line, = ax.plot(c.value, c['mean'], **kw)
            ax.fill_between(c.value, c.ci_lo, c.ci_hi, color=line.get_color(), alpha=0.12)
        ax.set_xlabel(d.param.iloc[0] if len(d) else sw)
        ax.set_ylabel(METRICS.get(metric, (metric,))[0] if metric in METRICS
                      else 'RMSE during disturbance [m]')
        ax.grid(alpha=0.3)
    axes[0][0].legend(fontsize=7)
    fig.tight_layout()
    for ext in ('pdf', 'png'):
        fig.savefig(out / f'{study.name}_severity.{ext}', dpi=150)
    plt.close(fig)


# -------------------------------------------------------------------- figures
def write_figures(summary, study, scenarios, latency, out: Path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    labels = summary.drop_duplicates('method').set_index('method')['label'].to_dict()
    scen_cols = [s for s in scenarios if s != 'clean']
    if len(scen_cols) > 1:
        scen_cols.append(ALL)
    sub = summary[summary.metric == PRIMARY]

    # grouped bars with 95% CI
    fig, ax = plt.subplots(figsize=(max(6, 1.2 * len(scen_cols) * len(study.methods) / 3), 3.6))
    width = 0.8 / max(1, len(study.methods))
    colors = plt.get_cmap('tab20' if len(study.methods) > 10 else 'tab10').colors
    for k, method in enumerate(study.methods):
        means, err = [], [[], []]
        for scen in scen_cols:
            s = sub[(sub.method == method) & (sub.scenario == scen)]
            m = s['mean'].iloc[0] if len(s) else np.nan
            means.append(m)
            err[0].append(m - s['ci_lo'].iloc[0] if len(s) else 0)
            err[1].append(s['ci_hi'].iloc[0] - m if len(s) else 0)
        x = np.arange(len(scen_cols)) + (k - (len(study.methods) - 1) / 2) * width
        is_ref = method == study.reference
        ax.bar(x, means, width, yerr=np.nan_to_num(err), capsize=2,
               color=colors[k % len(colors)], edgecolor='black' if is_ref else 'none',
               linewidth=1.2 if is_ref else 0, label=labels.get(method, method))
    ax.set_xticks(np.arange(len(scen_cols)), scen_cols)
    ax.set_ylabel(METRICS[PRIMARY][0])
    ax.set_title(study.name)
    ax.grid(axis='y', alpha=0.3)
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    for ext in ('pdf', 'png'):
        fig.savefig(out / f'{study.name}_rmse.{ext}', dpi=150)
    plt.close(fig)

    # sweep: metric vs swept value
    if study.sweep:
        values = study.sweep['values']
        methods = [m for m in study.methods if m in values]
        xs = np.array([values[m] for m in methods], dtype=float)
        order = np.argsort(xs)
        fig, ax = plt.subplots(figsize=(5, 3.4))
        for scen in scen_cols:
            s = sub[sub.scenario == scen].set_index('method')
            y = np.array([s['mean'].get(m, np.nan) for m in methods])[order]
            lo = np.array([s['ci_lo'].get(m, np.nan) for m in methods])[order]
            hi = np.array([s['ci_hi'].get(m, np.nan) for m in methods])[order]
            line, = ax.plot(xs[order], y, marker='o', label=scen)
            ax.fill_between(xs[order], lo, hi, color=line.get_color(), alpha=0.15)
        ax.set_xlabel(study.sweep.get('param', 'value'))
        if study.sweep.get('log', False):
            ax.set_xscale('log')
        ax.set_ylabel(METRICS[PRIMARY][0])
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
        fig.tight_layout()
        for ext in ('pdf', 'png'):
            fig.savefig(out / f'{study.name}_sweep.{ext}', dpi=150)
        plt.close(fig)

    # accuracy vs inference cost for learned methods
    pts = [(labels.get(m, m), latency[m]['window_ms'], latency[m]['params'])
           for m in study.methods if m in latency and latency[m].get('window_ms')]
    if len(pts) > 1:
        s = sub[sub.scenario == (ALL if ALL in scen_cols else scen_cols[0])].set_index('label')
        fig, ax = plt.subplots(figsize=(5, 3.4))
        for label, ms, params in pts:
            if label in s.index:
                ax.scatter(ms, s.loc[label, 'mean'], s=20 + params / 500)
                ax.annotate(label, (ms, s.loc[label, 'mean']), fontsize=7,
                            xytext=(4, 2), textcoords='offset points')
        ax.set_xscale('log')
        ax.set_xlabel('CPU latency per tick [ms] (1 thread, window mode)')
        ax.set_ylabel(METRICS[PRIMARY][0])
        ax.grid(alpha=0.3)
        fig.tight_layout()
        for ext in ('pdf', 'png'):
            fig.savefig(out / f'{study.name}_cost.{ext}', dpi=150)
        plt.close(fig)


# ----------------------------------------------------------------------- main
def training_summary(exp, out: Path) -> pd.DataFrame:
    """Per model (current config hash only): validation MSE of the network and of the
    linear least-squares predictor on the same inputs, and skill = 1 - net / linear,
    as mean and std over training seeds."""
    path = out / 'models' / 'index.json'
    if not path.exists():
        return pd.DataFrame()
    hist_path = out / 'models' / 'history_baseline.json'
    hist = json.loads(hist_path.read_text()) if hist_path.exists() else {}

    def history(key):
        """Network and best linear-with-history MSE on the same full-window rows."""
        if key not in hist:
            return {'net_full': np.nan, 'linear_hist_mse': np.nan, 'skill_hist': np.nan}
        net, lin = hist[key]['net'], min(hist[key]['linear'].values())
        return {'net_full': net, 'linear_hist_mse': lin, 'skill_hist': 1.0 - net / lin}

    rows = [{**history(k), 'model': v['model'], 'seed': v['seed'], 'val_mse': v['val_mse'],
             'linear_val_mse': v.get('linear_val_mse', np.nan),
             'skill': v.get('skill', np.nan), 'params': v['params'],
             'task': v.get('config', {}).get('task', 'autoregressive')}
            for k, v in json.loads(path.read_text()).items()
            if v.get('model') in exp.models
            and k.startswith(f'{v["model"]}_{exp.model_hash(v["model"])}_')]
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    return (df.groupby(['model', 'task', 'params'])
              .agg(seeds=('seed', 'nunique'),
                   val_mse=('val_mse', 'mean'), val_mse_std=('val_mse', 'std'),
                   linear_val_mse=('linear_val_mse', 'mean'),
                   skill=('skill', 'mean'), skill_std=('skill', 'std'),
                   net_full=('net_full', 'mean'),
                   linear_hist_mse=('linear_hist_mse', 'mean'),
                   skill_hist=('skill_hist', 'mean'), skill_hist_std=('skill_hist', 'std'))
              .reset_index().sort_values('val_mse'))


def write_training_table(train: pd.DataFrame, out: Path) -> str:
    """LaTeX table (tables/training.tex); returns the Markdown section for report.md."""
    tex = [r'\begin{tabular}{llrrrrrr}', r'\toprule',
           r'Model & Task & Params & Val.\ MSE & Linear & Skill '
           r'& Linear, history & Skill, history \\', r'\midrule']
    md = ['## Training: network vs linear predictor on the same inputs\n',
          'Skill = 1 - network MSE / linear MSE (normalised units); > 0 means the network '
          'learned more than a linear map of the current inputs. The history columns use the '
          'best linear predictor that also sees past samples, scored with the network on '
          'the rows that end a full window.\n',
          '| Model | Task | Params | Val. MSE | Linear | Skill | Linear, history '
          '| Skill, history |', '|---|---|---:|---:|---:|---:|---:|---:|']
    for _, r_ in train.iterrows():
        cells = [r_.model, r_.task, f'{r_.params:,}', _fmt(r_.val_mse, r_.val_mse_std, 4),
                 f'{r_.linear_val_mse:.4f}', _fmt(r_.skill, r_.skill_std, 2),
                 f'{r_.linear_hist_mse:.4f}', _fmt(r_.skill_hist, r_.skill_hist_std, 2)]
        tex.append(' & '.join(_tex(str(c)) for c in cells) + r' \\')
        md.append('| ' + ' | '.join(str(c) for c in cells) + ' |')
    tex += [r'\bottomrule', r'\end{tabular}']
    (out / 'training.tex').write_text('\n'.join(tex) + '\n')
    return '\n'.join(md) + '\n'


def _wilcoxon(d: np.ndarray) -> float:
    """Two-sided Wilcoxon signed-rank p of paired differences (exact for small n)."""
    nz = d[d != 0]
    if len(nz) >= 2:
        return float(stats.wilcoxon(nz).pvalue)
    return 1.0 if len(d) and not len(nz) else np.nan


def prediction_significance(exp, out: Path, study='comparison') -> tuple[pd.DataFrame,
                                                                          pd.DataFrame]:
    """Are the models' prediction errors really different?

    Per validation segment (the held-out tail of each training recording, from
    models/history_baseline.json) the MSE of each model of ``study`` is averaged over
    training seeds; every pair of models, and every model against the linear predictor
    with history (``per_recording.lags`` lags), is compared with a two-sided Wilcoxon
    signed-rank test over recordings, Holm-corrected over all these tests together.
    Returns (per-model summary, pairwise tests); empty frames if nothing is available.
    """
    path = out / 'models' / 'history_baseline.json'
    if study not in exp.studies or not path.exists():
        return pd.DataFrame(), pd.DataFrame()
    hist = json.loads(path.read_text())
    models = list(dict.fromkeys(m for name in exp.studies[study].methods
                                for m in method_models(exp.methods[name])))
    net, lin, seeds, lags = {}, {}, {}, None
    for model in models:
        rows_net, rows_lin = [], []
        for seed in exp.train_seeds:
            r = hist.get(f'{model}_{exp.model_hash(model)}_s{seed}.pt', {})
            per = r.get('per_recording')
            if not per:
                continue
            lags = per.get('lags', lags)
            rows_net.append(pd.Series(per['net'], index=per['recordings'], dtype=float))
            rows_lin.append(pd.Series(per['linear'], index=per['recordings'], dtype=float))
        if rows_net:
            net[model] = pd.concat(rows_net, axis=1).mean(axis=1)
            lin[model] = pd.concat(rows_lin, axis=1).mean(axis=1)
            seeds[model] = len(rows_net)
    if len(net) < 1:
        return pd.DataFrame(), pd.DataFrame()
    models = [m for m in models if m in net]
    linear_name = f'linear+history ({lags} lags)'

    def compare(a_name, a, b_name, b):
        joined = pd.concat([a, b], axis=1, keys=['a', 'b'], join='inner').dropna()
        d = (joined.a - joined.b).to_numpy()
        return {'model': a_name, 'other': b_name, 'n': len(d),
                'wins': int((d < 0).sum()), 'losses': int((d > 0).sum()),
                'mean_model': float(joined.a.mean()) if len(d) else np.nan,
                'mean_other': float(joined.b.mean()) if len(d) else np.nan,
                'median_diff': float(np.median(d)) if len(d) else np.nan,
                'p': _wilcoxon(d)}

    tests = [compare(a, net[a], b, net[b])
             for i, a in enumerate(models) for b in models[i + 1:]]
    tests += [compare(m, net[m], linear_name, lin[m]) for m in models]
    tests = pd.DataFrame(tests)
    tests['p_holm'] = holm(tests['p'].to_numpy())
    tests['significant'] = tests['p_holm'] < exp.analysis.alpha
    summary = pd.DataFrame([{
        'model': m, 'arch': exp.models[m]['arch'], 'seeds': seeds[m],
        'n': int(net[m].notna().sum()), 'mse_mean': float(net[m].mean()),
        'mse_std': float(net[m].std(ddof=1)) if net[m].notna().sum() > 1 else np.nan,
        'linear_hist_mean': float(lin[m].mean())} for m in models])
    summary.attrs.update(linear_name=linear_name, study=study, lags=lags,
                         val_fraction=exp.models[models[0]].get('val_fraction'))
    return summary, tests


def write_prediction_significance(summary: pd.DataFrame, tests: pd.DataFrame, out: Path,
                                  alpha: float) -> str:
    """tables/prediction_significance.tex; returns the report.md section."""
    models = list(summary.model)
    linear_name = summary.attrs['linear_name']
    n = int(summary.n.max())

    def cell(a, b):
        if a == b:
            return '--', ''
        t = tests[(tests.model == a) & (tests.other == b)]
        flip = not len(t)
        if flip:
            t = tests[(tests.model == b) & (tests.other == a)]
        if not len(t):
            return '--', ''
        t = t.iloc[0]
        wins = t.losses if flip else t.wins
        mark = ''
        if t.significant:
            better = (t.median_diff < 0) != flip
            mark = '+' if better else '-'
        return f'{wins}/{t.n}', mark

    header = ['Val. MSE'] + models + ['Linear+hist.']
    rows = []
    for a in models:
        s = summary[summary.model == a].iloc[0]
        cells = [(_fmt(s.mse_mean, s.mse_std, 4), '')]
        cells += [cell(a, b) for b in models]
        cells.append(cell(a, linear_name))
        rows.append((a, cells))
    val = summary.attrs.get('val_fraction')
    seg = (f'the last {100 * val:.0f}% of each of the {n} training recordings'
           if val else f'the held-out tail of each of the {n} training recordings')
    caption = (f'Prediction error of the {summary.attrs["study"]} study models on '
               f'validation segments: {seg}. These segments come from the training '
               'recordings (held out from fitting, but the same runs), not from the '
               'evaluation recordings. Val. MSE: mean ± std over recordings (normalised '
               'units, averaged over training seeds). Cell (row, column): recordings on which '
               'the row model has the lower MSE, out of N; Linear+hist.: against a linear '
               f'least-squares predictor over the last {summary.attrs["lags"]} '
               'samples on the same rows. † / ‡: significantly lower / higher MSE (paired '
               f'two-sided Wilcoxon signed-rank over recordings, Holm-corrected over all '
               f'{len(tests)} tests, p < {alpha}).')
    if min_attainable_p(n) >= alpha:
        caption += (f' With {n} recordings no test can reach significance (smallest '
                    f'attainable p = {min_attainable_p(n):.3g}).')
    mark_tex = {'+': r'$^{\dagger}$', '-': r'$^{\ddagger}$', '': ''}
    tex = [r'\begin{table*}[t]', r'\centering', r'\small', rf'\caption{{{_tex(caption)}}}',
           r'\label{tab:prediction-significance}', r'\resizebox{\linewidth}{!}{%',
           r'\begin{tabular}{l' + 'c' * len(header) + '}', r'\toprule',
           'Model & ' + ' & '.join(_tex(h) for h in header) + r' \\', r'\midrule']
    for a, cells in rows:
        tex.append(_tex(a) + ' & ' + ' & '.join(
            t.replace('±', r'$\pm$') + mark_tex[m] for t, m in cells) + r' \\')
    tex += [r'\bottomrule', r'\end{tabular}%', '}', r'\end{table*}']
    (out / 'prediction_significance.tex').write_text('\n'.join(tex) + '\n')
    md = ['## Prediction significance (validation segments of the training recordings)\n',
          caption + '\n', '| Model | ' + ' | '.join(header) + ' |',
          '|---|' + '---|' * len(header)]
    for a, cells in rows:
        md.append(f'| {a} | ' + ' | '.join(
            t + {'+': ' †', '-': ' ‡', '': ''}[m] for t, m in cells) + ' |')
    return '\n'.join(md) + '\n'


PI_SERIES = ('#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2',
             '#ec4647')        # validated categorical order, one colour per architecture


def write_pi_benchmark(path: Path, adir: Path) -> str:
    """Figure + table from tools/pi_bench output (<results>/pi_bench.json), if present.

    figures/pi_latency_window: median per-tick latency vs window length per architecture
    (solid: window mode, dashed: stream mode), one panel per thread count, with the
    tick budget; tables/pi_latency.tex: the bundled checkpoints. Returns the report.md
    section ('' if there is no benchmark file)."""
    if not path.exists():
        return ''
    data = json.loads(path.read_text())
    sweep = pd.DataFrame([r for r in data.get('sweep', []) if 'skipped' not in r])
    ckpt = pd.DataFrame([r for r in data.get('checkpoints', []) if 'skipped' not in r])
    system = data.get('system', {})
    budget = data.get('tick_budget_ms', 50.0)
    device = system.get('model') or system.get('machine', '?')
    md = [f'## Embedded latency ({device})\n',
          f'torch {system.get("torch")}, {system.get("cpus")} cores; '
          f'per-tick latency through MambaMonitor after warm-up; tick budget {budget:.0f} ms.']
    throttled = sorted({t['value'] for t in data.get('throttled', [])} - {'0x0', '0'})
    if throttled:
        md.append(f'**Warning:** throttling / under-voltage flags during the run: {throttled}.')
    freqs = [np.mean(f['mhz']) for f in data.get('cpu_freq', []) if f.get('mhz')]
    if freqs:
        md.append(f'CPU frequency during the run: {min(freqs):.0f}-{max(freqs):.0f} MHz '
                  f'(mean over cores).')
    temps = [t['celsius'] for t in data.get('temperature', [])]
    if temps:
        md.append(f'SoC temperature: max {max(temps):.1f} °C.')
    md.append('')

    if len(sweep):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        threads = sorted(sweep.threads.unique())
        archs = list(dict.fromkeys(sweep.arch))
        color = {a: PI_SERIES[k % len(PI_SERIES)] for k, a in enumerate(archs)}
        fig, axes = plt.subplots(1, len(threads), figsize=(4.2 * len(threads), 3.4),
                                 sharey=True, squeeze=False)
        for ax, th in zip(axes[0], threads):
            for arch in archs:
                for mode, ls in (('window', '-'), ('stream', '--')):
                    c = sweep[(sweep.arch == arch) & (sweep['mode'] == mode)
                              & (sweep.threads == th)].sort_values('window')
                    if not len(c):
                        continue
                    ax.plot(c.window, c.p50_ms, ls=ls, marker='o', ms=4, lw=1.6,
                            color=color[arch], label=f'{arch} ({mode})')
            ax.axhline(budget, color='#666666', lw=0.8, ls=':')
            ax.annotate(f'{budget:.0f} ms budget', (1.0, budget), xycoords=('axes fraction',
                        'data'), xytext=(-2, 2), textcoords='offset points', ha='right',
                        fontsize=7, color='#666666')
            ax.set_xscale('log')
            ax.set_yscale('log')
            ax.set_xlabel('Window length L [samples]')
            ax.set_title(f'{th} thread{"s" if th > 1 else ""}', fontsize=9)
            ax.grid(alpha=0.3)
        axes[0][0].set_ylabel('Median latency per tick [ms]')
        axes[0][-1].legend(fontsize=6, frameon=False)
        fig.suptitle(f'Per-tick latency vs window length ({device})', fontsize=9)
        fig.tight_layout()
        for ext in ('pdf', 'png'):
            fig.savefig(adir / 'figures' / f'pi_latency_window.{ext}', dpi=150)
        plt.close(fig)
        sweep.to_csv(adir / 'pi_latency_sweep.csv', index=False)
        md.append('Latency vs window length: `figures/pi_latency_window.pdf`.\n')

    if len(ckpt):
        ckpt.to_csv(adir / 'pi_latency.csv', index=False)
        threads = sorted(ckpt.threads.unique())
        header = ['Arch', 'Params', 'L', 'Mode'] + [
            f'{q} [ms], {t}t' for t in threads for q in ('mean', 'p95', 'p99')] + ['Peak RSS [MB]']
        rows = []
        for (name, mode), g in ckpt.groupby(['name', 'mode'], sort=False):
            r0 = g.iloc[0]
            cells = [r0.arch, f'{int(r0.params):,}', str(int(r0.window)), mode]
            for t in threads:
                r = g[g.threads == t]
                cells += ([f'{r.iloc[0][q]:.2f}' for q in ('mean_ms', 'p95_ms', 'p99_ms')]
                          if len(r) else ['--'] * 3)
            cells.append(f'{g.peak_rss_mb.max():.0f}' if 'peak_rss_mb' in g else '--')
            rows.append(cells)
        cap = (f'Per-tick detector latency on {device} (torch {system.get("torch")}): '
               'trained checkpoints (seed 0) through MambaMonitor, window mode re-runs the '
               'history window, stream mode takes one recurrent step; statistics after '
               f'warm-up. Tick budget {budget:.0f} ms (20 Hz). Peak RSS is the process '
               'high-water mark (cumulative over the run).')
        tex = [r'\begin{table}[t]', r'\centering', r'\small', rf'\caption{{{_tex(cap)}}}',
               r'\label{tab:pi-latency}', r'\resizebox{\linewidth}{!}{%',
               r'\begin{tabular}{llrl' + 'r' * (len(header) - 4) + '}', r'\toprule',
               ' & '.join(_tex(h) for h in header) + r' \\', r'\midrule']
        tex += [' & '.join(_tex(c) for c in cells) + r' \\' for cells in rows]
        tex += [r'\bottomrule', r'\end{tabular}%', '}', r'\end{table}']
        (adir / 'tables' / 'pi_latency.tex').write_text('\n'.join(tex) + '\n')
        md += ['| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header)]
        md += ['| ' + ' | '.join(cells) + ' |' for cells in rows]
    return '\n'.join(md) + '\n'


def analyze(exp, out: Path, studies=None, log=print):
    out = Path(out)
    runs, events = load_runs(exp, out, studies)
    if not len(runs):
        raise SystemExit(f'no results in {out / "runs"} for the selected studies')
    adir = out / 'analysis'
    (adir / 'tables').mkdir(parents=True, exist_ok=True)
    (adir / 'figures').mkdir(parents=True, exist_ok=True)
    runs.to_csv(adir / 'runs.csv', index=False)
    events.to_csv(adir / 'events.csv', index=False)

    latency_raw = json.loads((out / 'latency.json').read_text()) \
        if (out / 'latency.json').exists() else {}
    by_model = {v['model']: v for k, v in latency_raw.items()
                if k == f'{v["model"]}_{exp.model_hash(v["model"])}' and v['model'] in exp.models}

    ep = episode_level(runs, METRICS)
    # severity-sweep scenarios ('<sweep>@<value>') are analysed separately below
    scenarios = [s for s in dict.fromkeys(runs.scenario) if SWEEP_SEP not in str(s)]
    summaries, tests_all, events_all, curves_all, sweeps_all = [], [], [], [], []
    report = [f'# Results: {exp.name}\n', _protocol_note(exp, runs)]
    train = training_summary(exp, out)
    if len(train):
        train.to_csv(adir / 'training.csv', index=False)
        report.append(write_training_table(train, adir / 'tables'))
    pred_sum, pred_tests = prediction_significance(exp, out)
    if len(pred_tests):
        pred_tests.to_csv(adir / 'prediction_significance.csv', index=False)
        report.append(write_prediction_significance(pred_sum, pred_tests, adir / 'tables',
                                                    exp.analysis.alpha))
    for study in exp.studies.values():
        if studies and study.name not in studies:
            continue
        study_scen = [s for s in scenarios if (ep[ep.method.isin(study.methods)].scenario == s)
                      .any()]
        summary = summarize(runs, ep, study, study_scen, exp.analysis)
        tests = paired_tests(ep, study, study_scen, exp.analysis)
        ev = event_summary(events, study, exp.analysis)
        latency = {}
        for m in study.methods:
            spec = exp.methods[m]
            models = method_models(spec)
            if len(models) == 1 and models[0] in by_model:      # incl. hybrids
                latency[m] = by_model[models[0]]
        if not any(method_models(exp.methods[m]) for m in study.methods):
            latency = {}
        report.append(write_tables(summary, tests, ev, study, study_scen, latency,
                                   adir / 'tables', exp.analysis))
        write_figures(summary, study, study_scen, latency, adir / 'figures')
        if study.sweeps:
            sw_sum = sweep_summary(ep, study, exp.sweeps, exp.analysis)
            write_sweep_figures(sw_sum, study, adir / 'figures')
            sweeps_all.append(sw_sum)
        curves = detection_curves(
            [r for r in runs.attrs.get('roc', []) if SWEEP_SEP not in str(r['scenario'])],
            study, exp.analysis.unit)
        if len(curves):
            write_detection_figure(curves, study, adir / 'figures')
            curves_all.append(curves)
        summaries.append(summary)
        tests_all.append(tests)
        events_all.append(ev)
        sub = ep[ep.method.isin(study.methods)]
        log(f'[analyze] {study.name}: {len(study.methods)} methods, '
            f'{sub.episode.nunique()} episodes from {sub.recording.nunique()} recordings')

    pi = write_pi_benchmark(out / 'pi_bench.json', adir)
    if pi:
        report.append(pi)
        log('[analyze] added the embedded latency benchmark (pi_bench.json)')
    pd.concat(summaries).to_csv(adir / 'summary.csv', index=False)
    pd.concat(tests_all).to_csv(adir / 'significance.csv', index=False)
    pd.concat(events_all).to_csv(adir / 'events_summary.csv', index=False)
    if curves_all:
        pd.concat(curves_all).to_csv(adir / 'detection_curves.csv', index=False)
    if sweeps_all:
        pd.concat(sweeps_all).to_csv(adir / 'severity_sweeps.csv', index=False)
    (adir / 'report.md').write_text('\n'.join(report))
    log(f'[analyze] wrote {adir}/report.md, tables/, figures/, *.csv')


def _protocol_note(exp, runs) -> str:
    ap, mp = exp.analysis, exp.metric_params
    n_ep, n_rec = runs.episode.nunique(), runs.recording.nunique()
    n_units = n_rec if ap.unit == 'recording' else n_ep
    lines = [
        '## Protocol\n',
        f'- **Data:** {n_ep} evaluation episodes from {n_rec} independent recordings '
        f'(scenarios: {", ".join(dict.fromkeys(runs.scenario))}; injection seeds '
        f'{exp.injection_seeds}). Learned methods were trained with seeds '
        f'{exp.train_seeds} and averaged per episode.',
        f'- **Statistical unit:** {ap.unit}. ' + (
            'Episodes are averaged per recording, so values are mean ± std over '
            'recordings and tests pair recordings.' if ap.unit == 'recording' else
            'Episodes are treated as independent; this overstates significance when '
            'several episodes come from the same recording.'),
        f'- **Filter:** nominal noise and localizer settings from '
        f'`{exp.filter.get("path", "dataclass defaults")}` (the live esekf_node parameters).',
        f"- **Tests:** paired two-sided Wilcoxon signed-rank vs. each study's reference, "
        f'Holm-corrected, alpha = {ap.alpha}; 95% bootstrap CIs ({ap.bootstrap} resamples).',
    ]
    if min_attainable_p(n_units) >= ap.alpha:
        lines.append(f'- **Warning:** with {n_units} independent units the smallest attainable '
                     f'p-value is {min_attainable_p(n_units):.3g}, so no difference can be '
                     f'significant. Collect at least 6 (ideally 10 or more) recordings.')
    lines += [
        '- **Metric definitions** (set in `evaluation.metrics`):',
        f'  - trajectory alignment: `{mp.align}`',
        f'  - recovery time: from the end of a disturbance until the position error stays '
        f'below max({mp.recovery_factor} × pre-disturbance RMSE, {mp.recovery_floor} m) '
        f'for {mp.recovery_hold} s; averaged over recovered disturbances only',
        f'  - detection latency: from the start of a disturbance until noise inflation is '
        f'sustained for {mp.detection_hold} s',
        f'  - aftermath window for peak error and nominal RMSE: {mp.post_window} s',
        '  - false-alarm rate: fraction of undisturbed ticks with inflated noise',
    ]
    if exp.tuned:
        lines.append(f'- **Tuning:** on {len(exp.tune_data)} held-out recordings (disjoint from '
                     f'evaluation), objective `{exp.tuning.objective}`'
                     + (f', false-alarm rate <= {exp.tuning.max_false_alarm}'
                        if exp.tuning.max_false_alarm is not None else '') + ':')
        for name, best in exp.tuned.items():
            values = ', '.join(f'{k} = {v}' for k, v in best.items())
            unmet = (' (**no candidate met the false-alarm cap**: the candidate with the '
                     'lowest false-alarm rate was used)' if name in exp.tuning_unmet else '')
            lines.append(f'  - {exp.methods[name]["label"]}: {values}{unmet}')
        if exp.tuning_unmet:
            lines.append(f'  - Constraint not met for: '
                         + ', '.join(exp.methods[n]['label'] for n in exp.tuning_unmet)
                         + ' (`constraint_met: false` in the tuning JSON).')
    return '\n'.join(lines) + '\n'


def main():
    from mamba_ekf.experiments.config import load_experiment
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('results', help='results directory written by run_experiment')
    ap.add_argument('--config', help='experiment YAML (default: the one run_experiment used)')
    ap.add_argument('--studies', nargs='+')
    args = ap.parse_args()
    out = Path(args.results)
    config = args.config
    if config is None:
        pointer = out / 'config_path.txt'
        if not pointer.exists():
            raise SystemExit('pass --config (no config_path.txt in the results directory)')
        config = pointer.read_text().strip()
    exp = load_experiment(config)
    from mamba_ekf.experiments.runner import apply_tuning
    apply_tuning(exp, out, strict=True)
    analyze(exp, out, args.studies)


if __name__ == '__main__':
    main()
