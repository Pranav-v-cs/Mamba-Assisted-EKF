"""Training configuration (torch-free, so experiment configs load without torch)."""

from dataclasses import dataclass, field


@dataclass
class TrainConfig:
    task: str = 'consistency'     # what the model predicts; see mamba_ekf.features.TASKS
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
    train_runs: int = 0           # use only this many recordings (0 = all); nested subsets
    device: str = 'auto'
