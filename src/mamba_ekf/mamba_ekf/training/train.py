"""Train the Mamba dynamics model on feature arrays from bag_to_npz.

The model sees a window of features and predicts the task's target channels at
every position (mamba_ekf.features.TASKS). The default 'consistency' task predicts
what each sensor should read now from the commands and the other sensor; the legacy
'autoregressive' task predicts every channel one step ahead from all channels. The
last ``--val-fraction`` of each recording is held out; residual std on that split
becomes the nominal mismatch scale. Windows overlapping labelled disturbances are
excluded: the model learns nominal behaviour only. Every model is also scored against
a linear least-squares predictor on the same inputs (``linear_val_mse``): a learned
model that cannot beat it has not learned dynamics.

    ros2 run mamba_ekf train_dynamics data/*.npz -o models/dynamics.pt
    ros2 run mamba_ekf train_dynamics data/*.npz --arch gru --seed 1 -o models/gru_s1.pt
"""

import argparse
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from mamba_ekf.features import FEATURES, TASKS, Task
from mamba_ekf.training.config import TrainConfig  # noqa: F401  (re-exported)
from mamba_ekf.models import (ARCHS, build_model, count_parameters, load_checkpoint,
                              save_checkpoint)
from mamba_ekf.recording import Recording


class WindowDataset(Dataset):
    """Sliding windows over normalised sequences: input x[t:t+L], target
    x[t+h:t+L+h, target_idx] for horizon h (1: next step, 0: same step)."""

    def __init__(self, sequences: list[np.ndarray], window: int, stride: int,
                 masks: list[np.ndarray] | None = None,
                 target_idx: list[int] | None = None, horizon: int = 1):
        self.sequences = sequences
        self.window = window
        self.horizon = horizon
        self.target_idx = TASKS['autoregressive'].target_idx if target_idx is None \
            else list(target_idx)
        masks = masks or [np.zeros(len(s), dtype=bool) for s in sequences]
        span = window + horizon
        self.index = [(i, s) for i, seq in enumerate(sequences)
                      for s in range(0, len(seq) - span, stride)
                      if not masks[i][s:s + span].any()]

    def __len__(self):
        return len(self.index)

    def on_device(self, device) -> 'DeviceWindows':
        return DeviceWindows(self, device)

    def __getitem__(self, k):
        i, s = self.index[k]
        chunk = self.sequences[i][s:s + self.window + self.horizon]
        return (torch.from_numpy(chunk[:self.window]),
                torch.from_numpy(chunk[self.horizon:, self.target_idx]))


class DeviceWindows:
    """The windows of a WindowDataset, cut out on ``device`` batch by batch.

    The normalised sequences are copied to the device once (concatenated); a batch is
    one gather with precomputed start offsets, instead of a Python ``__getitem__`` per
    window plus collation and a host-to-device copy per batch (the bottleneck for these
    ~100k-parameter models: the GPU sat at 30-40% use). Same windows as the dataset.
    """

    def __init__(self, ds: WindowDataset, device):
        offsets = np.cumsum([0] + [len(q) for q in ds.sequences[:-1]])
        self.data = torch.from_numpy(np.concatenate(ds.sequences)).to(device)
        self.starts = torch.tensor([offsets[i] + s for i, s in ds.index], device=device)
        self.steps = torch.arange(ds.window + ds.horizon, device=device)
        self.window, self.horizon = ds.window, ds.horizon
        self.target_idx = torch.tensor(ds.target_idx, device=device)

    def __len__(self):
        return len(self.starts)

    def batch(self, idx):
        chunk = self.data[self.starts[idx, None] + self.steps]          # (B, L + h, F)
        return chunk[:, :self.window], chunk[:, self.horizon:][..., self.target_idx]

    def batches(self, batch_size, generator=None, shuffle=True, drop_last=True):
        n = len(self)
        order = (torch.randperm(n, generator=generator).to(self.starts.device) if shuffle
                 else torch.arange(n, device=self.starts.device))
        stop = n - n % batch_size if drop_last else n
        for b in range(0, stop, batch_size):
            yield self.batch(order[b:b + batch_size])


def load_sequences(paths: list[str], margin: float, layout: tuple[str, ...] = FEATURES):
    """Returns (feature sequences, masks of rows to leave out, sample rate). Left out are
    disturbed rows and, for the GPS layout, rows without a GPS distance."""
    seqs, masks, rates = [], [], set()
    for p in paths:
        data = np.load(p)
        if tuple(data['feature_names']) != FEATURES:
            raise SystemExit(f'{p}: feature layout {tuple(data["feature_names"])} != {FEATURES}')
        rec, rate = Recording.load(p), float(data['rate_hz'])
        feats, mask = data['features'], rec.disturbed_mask(data['times'], margin)
        if tuple(layout) != FEATURES:
            feats = rec.features(rate, layout)[1]
            missing = np.isnan(feats).any(axis=1)
            feats, mask = np.nan_to_num(feats), mask | missing
        seqs.append(feats.astype(np.float32))
        masks.append(mask)
        rates.add(rate)
    if len(rates) != 1:
        raise SystemExit(f'recordings have different feature rates: {sorted(rates)}')
    return seqs, masks, rates.pop()


@torch.no_grad()
def evaluate(model, loader, device, in_mask=1.0):
    model.eval()
    sq_err, count = 0.0, 0
    for x, y in loader:
        err = model(x.to(device) * in_mask) - y.to(device)
        sq_err = sq_err + err.pow(2).sum(dim=(0, 1))
        count += err.shape[0] * err.shape[1]
    return (sq_err / count).sqrt().cpu().numpy()   # per-channel RMSE (normalised units)


def linear_baseline(task: Task, train: list[np.ndarray], train_masks: list[np.ndarray],
                    val: list[np.ndarray], val_masks: list[np.ndarray],
                    input_mask: np.ndarray) -> np.ndarray:
    """Per-target validation MSE (normalised units) of a least-squares linear predictor
    that sees, for each head, the same input channels as the model at the current row
    only (no history): the floor a learned dynamics model has to beat."""

    def rows(seqs, masks):
        h = task.horizon
        xs, ys = [], []
        for s, m in zip(seqs, masks):
            ok = ~(m[:len(s) - h] | m[h:])
            xs.append(s[:len(s) - h][ok] * input_mask)
            ys.append(s[h:][ok][:, task.target_idx])
        return np.concatenate(xs), np.concatenate(ys)

    xt, yt = rows(train, train_masks)
    xv, yv = rows(val, val_masks)
    pred = np.empty_like(yv)
    col = 0
    for head, mask in zip(task.heads, task.head_masks()):
        cols = [j for j, keep in enumerate(np.asarray(mask) * input_mask) if keep]
        n = len(head.targets)
        a = np.column_stack([xt[:, cols], np.ones(len(xt))])
        coef = np.linalg.lstsq(a, yt[:, col:col + n], rcond=None)[0]
        pred[:, col:col + n] = np.column_stack([xv[:, cols], np.ones(len(xv))]) @ coef
        col += n
    return ((pred - yv) ** 2).mean(axis=0)


def _valid_ends(mask: np.ndarray, window: int, horizon: int) -> np.ndarray:
    """Rows t whose window [t - window + 1, t + horizon] has no disturbed row."""
    bad = np.concatenate([[0], np.cumsum(mask)])
    t = np.arange(window - 1, len(mask) - horizon)
    return t[bad[t + horizon + 1] == bad[t - window + 1]]


def lagged_linear_mse(task: Task, train: list[np.ndarray], train_masks: list[np.ndarray],
                      val: list[np.ndarray], val_masks: list[np.ndarray],
                      input_mask: np.ndarray, lags: int, window: int,
                      ridge: float = 1e-6, per_run: bool = False):
    """Per-target validation MSE of a linear predictor that sees each head's inputs at the
    last ``lags`` rows (finite impulse response), scored on the rows that end a full,
    undisturbed ``window``: the rows on which a model of that window is used.

    With ``per_run`` also returns the per-target MSE of each validation sequence,
    shape (len(val), n_targets), NaN for sequences without a scorable row."""
    lags = min(lags, window)
    out, runs, col = [], [], 0
    for head, head_mask in zip(task.heads, task.head_masks()):
        cols = np.flatnonzero(np.asarray(head_mask) * input_mask)
        idx = task.target_idx[col:col + len(head.targets)]
        col += len(head.targets)

        def rows(s, m):
            t = _valid_ends(m, window, task.horizon)
            x = s[t[:, None] - np.arange(lags)][:, :, cols].reshape(len(t), -1)
            return (np.column_stack([x, np.ones(len(t))]).astype(np.float64),
                    s[t + task.horizon][:, idx].astype(np.float64))

        n = lags * len(cols) + 1
        xx, xy, count = np.zeros((n, n)), np.zeros((n, len(idx))), 0
        for s, m in zip(train, train_masks):          # normal equations, one run at a time
            x, y = rows(s, m)
            xx += x.T @ x
            xy += x.T @ y
            count += len(x)
        coef = np.linalg.solve(xx + ridge * max(count, 1) * np.eye(n), xy)
        err = [y - x @ coef for x, y in (rows(s, m) for s, m in zip(val, val_masks))]
        out.append((np.concatenate(err) ** 2).mean(axis=0))
        runs.append(np.array([(e ** 2).mean(axis=0) if len(e) else np.full(len(idx), np.nan)
                              for e in err]).reshape(len(err), len(idx)))
    if per_run:
        return np.concatenate(out), np.concatenate(runs, axis=1)
    return np.concatenate(out)


HISTORY_LAGS = (1, 20, 100)
SIGNIFICANCE_LAGS = 20      # linear+history predictor scored per recording (see analysis)


@torch.no_grad()
def history_baseline(ckpt_path: str, data: list[str], device: str = 'auto',
                     lags=HISTORY_LAGS, batch_size: int = 512,
                     cache: dict | None = None) -> dict:
    """Compare a trained model with linear predictors that also see past samples.

    Both are scored on identical validation rows, using the model's output at the end of
    a full window, as the filter does. Returns MSEs averaged over targets (normalised
    units): ``net`` and ``linear`` = {lags: mse}, plus ``per_recording``: the same MSEs
    per validation segment (the held-out tail of each training recording), for the net
    and the ``SIGNIFICANCE_LAGS``-lag linear predictor, as lists aligned with
    ``per_recording['recordings']`` (NaN: no scorable row). Needs no retraining. The
    linear fits do not depend on architecture or seed; pass a dict as ``cache`` to reuse
    them.
    """
    device = torch.device(device if device != 'auto'
                          else 'cuda' if torch.cuda.is_available() else 'cpu')
    model, ckpt = load_checkpoint(ckpt_path, device)
    cfg = TrainConfig(**ckpt['train_config'])
    task, window, h = TASKS[ckpt['task']], cfg.window, ckpt['horizon']
    runs = select_runs(data, cfg.train_runs)
    seqs, masks, _ = load_sequences(runs, cfg.label_margin, task.features)
    mean, std = np.asarray(ckpt['feature_mean']), np.asarray(ckpt['feature_std'])
    seqs = [((s - mean) / std).astype(np.float32) for s in seqs]
    split = [int(len(s) * (1.0 - cfg.val_fraction)) for s in seqs]
    train, val = [s[:k] for s, k in zip(seqs, split)], [s[k:] for s, k in zip(seqs, split)]
    train_m, val_m = [m[:k] for m, k in zip(masks, split)], [m[k:] for m, k in zip(masks, split)]
    input_mask = np.asarray(ckpt['input_mask'], dtype=np.float32)

    sq, n, net_runs = 0.0, 0, []
    for s, m in zip(val, val_m):
        ends = _valid_ends(m, window, h)
        run_sq = np.zeros(len(task.target_idx))
        for i in range(0, len(ends), batch_size):
            t = ends[i:i + batch_size]
            x = torch.from_numpy(s[t[:, None] + np.arange(1 - window, 1)] * input_mask)
            err = model(x.to(device))[:, -1].cpu().numpy() - s[t + h][:, task.target_idx]
            run_sq = run_sq + (err ** 2).sum(axis=0)
        sq = sq + run_sq
        n += len(ends)
        net_runs.append(float(np.mean(run_sq / len(ends))) if len(ends) else float('nan'))
    cache = {} if cache is None else cache
    key = (tuple(data), task.name, window, cfg.train_runs, cfg.val_fraction,
           cfg.label_margin, tuple(input_mask.tolist()), tuple(lags))
    if key not in cache:
        linear = {k: float(lagged_linear_mse(task, train, train_m, val, val_m, input_mask,
                                             k, window).mean()) for k in lags}
        _, per_run = lagged_linear_mse(task, train, train_m, val, val_m, input_mask,
                                       SIGNIFICANCE_LAGS, window, per_run=True)
        cache[key] = (linear, [float(v) for v in per_run.mean(axis=1)])
    linear, linear_runs = cache[key]
    return {'net': float(np.mean(sq / n)), 'linear': linear, 'rows': n,
            'per_recording': {'recordings': [Path(p).stem for p in runs],
                              'lags': SIGNIFICANCE_LAGS, 'net': net_runs,
                              'linear': linear_runs}}


def select_runs(data: list[str], n: int) -> list[str]:
    """The first ``n`` recordings of a fixed shuffle, so smaller sets are subsets of larger
    ones (1 in 2 in 4 ...) and a training-data-size sweep varies only the amount of data."""
    if not n:
        return list(data)
    if n > len(data):
        raise ValueError(f'train_runs={n} but only {len(data)} training recordings')
    order = np.random.default_rng(0).permutation(len(data))
    return [sorted(data)[i] for i in order[:n]]


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train_model(data: list[str], cfg: TrainConfig, out: str, log=print) -> dict:
    """Train one model and save it to ``out``. Returns a summary dict."""
    unknown = set(cfg.drop_features) - set(FEATURES)
    if unknown:
        raise ValueError(f'unknown features to drop: {sorted(unknown)}')
    if cfg.task not in TASKS:
        raise ValueError(f'unknown task {cfg.task!r}; expected one of {sorted(TASKS)}')
    task = TASKS[cfg.task]
    target_idx = task.target_idx
    seed_everything(cfg.seed)
    device = torch.device(cfg.device if cfg.device != 'auto'
                          else 'cuda' if torch.cuda.is_available() else 'cpu')

    data = select_runs(data, cfg.train_runs)
    seqs, masks, rate_hz = load_sequences(data, cfg.label_margin, task.features)
    split = [int(len(s) * (1.0 - cfg.val_fraction)) for s in seqs]
    train_raw = [s[:k] for s, k in zip(seqs, split)]
    val_raw = [s[k:] for s, k in zip(seqs, split)]
    train_mask = [m[:k] for m, k in zip(masks, split)]
    val_mask = [m[k:] for m, k in zip(masks, split)]

    stacked = np.concatenate([s[~m] for s, m in zip(train_raw, train_mask)])
    mean = stacked.mean(axis=0)
    std = np.maximum(stacked.std(axis=0), 1e-6)
    input_mask = np.array([f not in cfg.drop_features for f in task.features], dtype=np.float32)

    def normalise(s):
        return (s - mean) / std

    train_norm = [normalise(s) for s in train_raw]
    val_norm = [normalise(s) for s in val_raw]
    train_ds = WindowDataset(train_norm, cfg.window, cfg.stride, train_mask,
                             target_idx, task.horizon)
    val_ds = WindowDataset(val_norm, cfg.window, cfg.window, val_mask,
                           target_idx, task.horizon)
    if len(train_ds) == 0 or len(val_ds) == 0:
        raise ValueError('not enough data for the chosen window / validation split')
    gen = torch.Generator().manual_seed(cfg.seed)
    train_dw = train_ds.on_device(device)
    n_batches = len(train_dw) // cfg.batch_size
    val_dl = DataLoader(val_ds, batch_size=cfg.batch_size)

    backend = 'auto' if device.type == 'cuda' else 'ref'
    heads = None
    if len(task.heads) > 1:
        heads = [{'n_out': len(h.targets), 'input_mask': m}
                 for h, m in zip(task.heads, task.head_masks())]
    elif task.heads[0].inputs != task.features:
        input_mask = input_mask * np.asarray(task.head_masks()[0], dtype=np.float32)
    in_mask = torch.from_numpy(input_mask).to(device)
    model = build_model(cfg.arch, len(task.features), len(target_idx), backend=backend,
                        heads=heads, **cfg.model).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs)
    log(f'{cfg.arch} ({cfg.task}) seed={cfg.seed}: '
        f'{len(train_ds)} train / {len(val_ds)} val windows, '
        f'{count_parameters(model)} params, {model.backend} backend on {device}')

    best, best_state, history = float('inf'), None, []
    start = time.perf_counter()
    for epoch in range(cfg.epochs):
        model.train()
        total = torch.zeros((), device=device)    # summed on the device: no sync per step
        for x, y in train_dw.batches(cfg.batch_size, gen):
            loss = torch.nn.functional.mse_loss(model(x * in_mask), y)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.detach()
        sched.step()
        train_loss = float(total) / n_batches
        val_rmse = evaluate(model, val_dl, device, in_mask)
        score = float(np.mean(val_rmse ** 2))
        history.append({'epoch': epoch + 1, 'train': train_loss, 'val': score})
        log(f'epoch {epoch + 1:3d}  train {train_loss:.4f}  val {score:.4f}')
        if score < best:
            best = score
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    train_seconds = time.perf_counter() - start

    model.load_state_dict(best_state)
    val_rmse = evaluate(model, val_dl, device, in_mask)
    residual_std = val_rmse * std[target_idx]                 # physical units
    linear = linear_baseline(task, train_norm, train_mask, val_norm, val_mask, input_mask)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    summary = {'val_mse': best, 'params': count_parameters(model),
               'train_seconds': train_seconds,
               'linear_val_mse': float(linear.mean()),
               # 1 - model / linear: > 0 means the network beats the linear predictor
               'skill': float(1.0 - best / max(float(linear.mean()), 1e-12)),
               'val_mse_per_target': dict(zip(task.targets, map(float, val_rmse ** 2))),
               'linear_mse_per_target': dict(zip(task.targets, map(float, linear)))}
    save_checkpoint(out, model, mean, std, residual_std, extra={
        'window': cfg.window, 'rate_hz': rate_hz, 'input_mask': input_mask,
        'task': task.name, 'targets': list(task.targets), 'horizon': task.horizon,
        'train_config': asdict(cfg), 'history': history, **summary})
    log(f'saved {out}; residual std per target: {np.round(residual_std, 4)}; '
        f'val mse {best:.4f} vs linear {linear.mean():.4f} (skill {summary["skill"]:+.2f})')
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('data', nargs='+', help='.npz files from bag_to_npz')
    ap.add_argument('-o', '--out', default='models/dynamics.pt')
    ap.add_argument('--task', default='consistency', choices=sorted(TASKS),
                    help='consistency: each sensor from the commands and the other sensor; '
                         'autoregressive: every channel one step ahead (legacy)')
    ap.add_argument('--arch', default='mamba', choices=sorted(ARCHS))
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--window', type=int, default=100)
    ap.add_argument('--stride', type=int, default=10)
    ap.add_argument('--val-fraction', type=float, default=0.15)
    ap.add_argument('--label-margin', type=float, default=2.0,
                    help='also exclude this many seconds around disturbances')
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--batch-size', type=int, default=64)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--d-model', type=int, default=64)
    ap.add_argument('--n-layers', type=int, default=2)
    ap.add_argument('--d-state', type=int, help='Mamba state size (mamba only)')
    ap.add_argument('--lags', type=int, default=20, help='FIR length (linear only)')
    ap.add_argument('--drop-features', default='',
                    help=f'comma-separated inputs to zero out, from {",".join(FEATURES)}')
    ap.add_argument('--device', default='auto')
    args = ap.parse_args()

    model_kwargs = ({'lags': args.lags} if args.arch == 'linear'
                    else {'d_model': args.d_model, 'n_layers': args.n_layers})
    if args.d_state is not None:
        model_kwargs['d_state'] = args.d_state
    cfg = TrainConfig(
        task=args.task, arch=args.arch, model=model_kwargs, window=args.window, stride=args.stride,
        val_fraction=args.val_fraction, label_margin=args.label_margin, epochs=args.epochs,
        batch_size=args.batch_size, lr=args.lr, seed=args.seed, device=args.device,
        drop_features=[f for f in args.drop_features.split(',') if f])
    try:
        train_model(args.data, cfg, args.out)
    except ValueError as e:
        raise SystemExit(str(e))


if __name__ == '__main__':
    main()
