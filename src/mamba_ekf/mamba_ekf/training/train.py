"""Train the Mamba dynamics model on feature arrays from bag_to_npz.

The model sees a window of features and predicts the target channels one step
ahead at every position. The last ``--val-fraction`` of each recording is held
out; residual std on that split becomes the nominal mismatch scale. Windows
overlapping labelled disturbances are excluded: the model learns nominal
behaviour only.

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

from mamba_ekf.features import FEATURES, TARGET_IDX
from mamba_ekf.models import ARCHS, build_model, count_parameters, save_checkpoint
from mamba_ekf.recording import Recording


class WindowDataset(Dataset):
    """Sliding windows over normalised sequences: input x[t:t+L], target x[t+1:t+L+1]."""

    def __init__(self, sequences: list[np.ndarray], window: int, stride: int,
                 masks: list[np.ndarray] | None = None):
        self.sequences = sequences
        self.window = window
        masks = masks or [np.zeros(len(s), dtype=bool) for s in sequences]
        self.index = [(i, s) for i, seq in enumerate(sequences)
                      for s in range(0, len(seq) - window - 1, stride)
                      if not masks[i][s:s + window + 1].any()]

    def __len__(self):
        return len(self.index)

    def __getitem__(self, k):
        i, s = self.index[k]
        chunk = self.sequences[i][s:s + self.window + 1]
        return torch.from_numpy(chunk[:-1]), torch.from_numpy(chunk[1:, TARGET_IDX])


def load_sequences(paths: list[str], margin: float):
    """Returns (feature sequences, disturbed masks, sample rate)."""
    seqs, masks, rates = [], [], set()
    for p in paths:
        data = np.load(p)
        if tuple(data['feature_names']) != FEATURES:
            raise SystemExit(f'{p}: feature layout {tuple(data["feature_names"])} != {FEATURES}')
        seqs.append(data['features'].astype(np.float32))
        masks.append(Recording.load(p).disturbed_mask(data['times'], margin))
        rates.add(float(data['rate_hz']))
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


@dataclass
class TrainConfig:
    arch: str = 'mamba'
    model: dict = field(default_factory=dict)     # architecture kwargs (d_model, ...)
    window: int = 100
    stride: int = 10
    val_fraction: float = 0.15
    label_margin: float = 2.0
    epochs: int = 30
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 0.01
    seed: int = 0
    drop_features: list[str] = field(default_factory=list)   # input ablation
    device: str = 'auto'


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
    seed_everything(cfg.seed)
    device = torch.device(cfg.device if cfg.device != 'auto'
                          else 'cuda' if torch.cuda.is_available() else 'cpu')

    seqs, masks, rate_hz = load_sequences(data, cfg.label_margin)
    split = [int(len(s) * (1.0 - cfg.val_fraction)) for s in seqs]
    train_raw = [s[:k] for s, k in zip(seqs, split)]
    val_raw = [s[k:] for s, k in zip(seqs, split)]
    train_mask = [m[:k] for m, k in zip(masks, split)]
    val_mask = [m[k:] for m, k in zip(masks, split)]

    stacked = np.concatenate([s[~m] for s, m in zip(train_raw, train_mask)])
    mean = stacked.mean(axis=0)
    std = np.maximum(stacked.std(axis=0), 1e-6)
    input_mask = np.array([f not in cfg.drop_features for f in FEATURES], dtype=np.float32)

    def normalise(s):
        return (s - mean) / std

    train_ds = WindowDataset([normalise(s) for s in train_raw], cfg.window, cfg.stride,
                             train_mask)
    val_ds = WindowDataset([normalise(s) for s in val_raw], cfg.window, cfg.window, val_mask)
    if len(train_ds) == 0 or len(val_ds) == 0:
        raise ValueError('not enough data for the chosen window / validation split')
    gen = torch.Generator().manual_seed(cfg.seed)
    train_dl = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, drop_last=True,
                          generator=gen)
    val_dl = DataLoader(val_ds, batch_size=cfg.batch_size)
    in_mask = torch.from_numpy(input_mask).to(device)

    backend = 'auto' if device.type == 'cuda' else 'ref'
    model = build_model(cfg.arch, len(FEATURES), len(TARGET_IDX), backend=backend,
                        **cfg.model).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs)
    log(f'{cfg.arch} seed={cfg.seed}: {len(train_ds)} train / {len(val_ds)} val windows, '
        f'{count_parameters(model)} params, {model.backend} backend on {device}')

    best, best_state, history = float('inf'), None, []
    start = time.perf_counter()
    for epoch in range(cfg.epochs):
        model.train()
        total = 0.0
        for x, y in train_dl:
            loss = torch.nn.functional.mse_loss(model(x.to(device) * in_mask), y.to(device))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item()
        sched.step()
        val_rmse = evaluate(model, val_dl, device, in_mask)
        score = float(np.mean(val_rmse ** 2))
        history.append({'epoch': epoch + 1, 'train': total / len(train_dl), 'val': score})
        log(f'epoch {epoch + 1:3d}  train {total / len(train_dl):.4f}  val {score:.4f}')
        if score < best:
            best = score
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    train_seconds = time.perf_counter() - start

    model.load_state_dict(best_state)
    residual_std = evaluate(model, val_dl, device, in_mask) * std[TARGET_IDX]  # physical units
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    summary = {'val_mse': best, 'params': count_parameters(model),
               'train_seconds': train_seconds}
    save_checkpoint(out, model, mean, std, residual_std, extra={
        'window': cfg.window, 'rate_hz': rate_hz, 'input_mask': input_mask,
        'train_config': asdict(cfg), 'history': history, **summary})
    log(f'saved {out}; residual std per target: {np.round(residual_std, 4)}')
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('data', nargs='+', help='.npz files from bag_to_npz')
    ap.add_argument('-o', '--out', default='models/dynamics.pt')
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
    ap.add_argument('--drop-features', default='',
                    help=f'comma-separated inputs to zero out, from {",".join(FEATURES)}')
    ap.add_argument('--device', default='auto')
    args = ap.parse_args()

    model_kwargs = {'d_model': args.d_model, 'n_layers': args.n_layers}
    if args.d_state is not None:
        model_kwargs['d_state'] = args.d_state
    cfg = TrainConfig(
        arch=args.arch, model=model_kwargs, window=args.window, stride=args.stride,
        val_fraction=args.val_fraction, label_margin=args.label_margin, epochs=args.epochs,
        batch_size=args.batch_size, lr=args.lr, seed=args.seed, device=args.device,
        drop_features=[f for f in args.drop_features.split(',') if f])
    try:
        train_model(args.data, cfg, args.out)
    except ValueError as e:
        raise SystemExit(str(e))


if __name__ == '__main__':
    main()
