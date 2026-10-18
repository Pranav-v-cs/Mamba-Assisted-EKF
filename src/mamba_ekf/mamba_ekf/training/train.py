"""Train the Mamba dynamics model on feature arrays from bag_to_npz.

The model sees a window of features and predicts the target channels one step
ahead at every position. The last ``--val-fraction`` of each recording is held
out; residual std on that split becomes the nominal mismatch scale.

    ros2 run mamba_ekf train_dynamics data/*.npz -o models/dynamics.pt
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from mamba_ekf.features import FEATURES, TARGET_IDX
from mamba_ekf.models import MambaDynamics, save_checkpoint


class WindowDataset(Dataset):
    """Sliding windows over normalised sequences: input x[t:t+L], target x[t+1:t+L+1]."""

    def __init__(self, sequences: list[np.ndarray], window: int, stride: int):
        self.sequences = sequences
        self.window = window
        self.index = [(i, s) for i, seq in enumerate(sequences)
                      for s in range(0, len(seq) - window - 1, stride)]

    def __len__(self):
        return len(self.index)

    def __getitem__(self, k):
        i, s = self.index[k]
        chunk = self.sequences[i][s:s + self.window + 1]
        return torch.from_numpy(chunk[:-1]), torch.from_numpy(chunk[1:, TARGET_IDX])


def load_sequences(paths: list[str]) -> list[np.ndarray]:
    seqs = []
    for p in paths:
        data = np.load(p)
        if tuple(data['feature_names']) != FEATURES:
            raise SystemExit(f'{p}: feature layout {tuple(data["feature_names"])} != {FEATURES}')
        seqs.append(data['features'].astype(np.float32))
    return seqs


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    sq_err, count = 0.0, 0
    for x, y in loader:
        err = model(x.to(device)) - y.to(device)
        sq_err = sq_err + err.pow(2).sum(dim=(0, 1))
        count += err.shape[0] * err.shape[1]
    return (sq_err / count).sqrt().cpu().numpy()   # per-channel RMSE (normalised units)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('data', nargs='+', help='.npz files from bag_to_npz')
    ap.add_argument('-o', '--out', default='models/dynamics.pt')
    ap.add_argument('--window', type=int, default=100)
    ap.add_argument('--stride', type=int, default=10)
    ap.add_argument('--val-fraction', type=float, default=0.15)
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--batch-size', type=int, default=64)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--d-model', type=int, default=64)
    ap.add_argument('--n-layers', type=int, default=2)
    ap.add_argument('--d-state', type=int, default=16)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--backend', default='auto', choices=['auto', 'cuda', 'ref'])
    args = ap.parse_args()

    seqs = load_sequences(args.data)
    split = [int(len(s) * (1.0 - args.val_fraction)) for s in seqs]
    train_raw = [s[:k] for s, k in zip(seqs, split)]
    val_raw = [s[k:] for s, k in zip(seqs, split)]

    stacked = np.concatenate(train_raw)
    mean = stacked.mean(axis=0)
    std = np.maximum(stacked.std(axis=0), 1e-6)
    norm = [(s - mean) / std for s in train_raw], [(s - mean) / std for s in val_raw]

    train_ds = WindowDataset(norm[0], args.window, args.stride)
    val_ds = WindowDataset(norm[1], args.window, args.window)
    if len(train_ds) == 0 or len(val_ds) == 0:
        raise SystemExit('not enough data for the chosen window / validation split')
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True)
    val_dl = DataLoader(val_ds, batch_size=args.batch_size)

    device = torch.device(args.device)
    backend = args.backend
    if backend == 'auto' and device.type != 'cuda':
        backend = 'ref'
    model = MambaDynamics(len(FEATURES), len(TARGET_IDX), d_model=args.d_model,
                          n_layers=args.n_layers, d_state=args.d_state,
                          backend=backend).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    print(f'{len(train_ds)} train / {len(val_ds)} val windows, {model.backend} backend on {device}')

    best, best_state = float('inf'), None
    for epoch in range(args.epochs):
        model.train()
        total = 0.0
        for x, y in train_dl:
            loss = torch.nn.functional.mse_loss(model(x.to(device)), y.to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()
        sched.step()
        val_rmse = evaluate(model, val_dl, device)
        score = float(np.mean(val_rmse ** 2))
        print(f'epoch {epoch + 1:3d}  train {total / len(train_dl):.4f}  val {score:.4f}')
        if score < best:
            best = score
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    residual_std = evaluate(model, val_dl, device) * std[TARGET_IDX]   # physical units
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    save_checkpoint(args.out, model, mean, std, residual_std,
                    extra={'window': args.window})
    print(f'saved {args.out}; residual std per target: {np.round(residual_std, 4)}')


if __name__ == '__main__':
    main()
