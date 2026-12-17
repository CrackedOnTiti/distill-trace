"""Black-box distillation, as an attacker would run it.

Used to produce stolen copies for testing provenance checks, and exposed in the CLI so
an owner can measure how a watermark holds up against realistic copying recipes.

Requires PyTorch (``pip install distill-trace[torch]``).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import asdict, dataclass

import numpy as np

try:
    import torch
    import torch.nn.functional as F
    from torch import nn
except ImportError as exc:  # pragma: no cover - exercised only without torch
    raise ImportError(
        "distill_trace.distill needs PyTorch: pip install distill-trace[torch]"
    ) from exc

Api = Callable[[np.ndarray], np.ndarray]


class SmallCNN(nn.Module):
    """Two conv/pool stages and a small head; about 0.1M parameters on 28x28 inputs.

    Inputs are expected in [0, 1]; normalisation happens inside the model so that every
    model in this package takes the same raw inputs.
    """

    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 10,
        size: int = 28,
        width: int = 16,
        hidden: int = 64,
        mean: float = 0.1307,
        std: float = 0.3081,
    ):
        super().__init__()
        self.register_buffer("mean", torch.tensor(mean))
        self.register_buffer("std", torch.tensor(std))
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, width, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(width, 2 * width, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(2 * width * (size // 4) ** 2, hidden),
            nn.ReLU(),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x):
        return self.head(self.features((x - self.mean) / self.std))


class SmallMLP(nn.Module):
    """Plain MLP on flattened inputs (used as a structurally different student)."""

    def __init__(self, in_features: int = 784, num_classes: int = 10, hidden=(256, 128)):
        super().__init__()
        layers, d = [nn.Flatten()], in_features
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        layers.append(nn.Linear(d, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


@dataclass
class DistillConfig:
    """Training recipe for a stolen copy.

    temperature : softening used inside the KL term.
    hard_weight : weight of the cross-entropy on the returned top-1 label.
    augment : strength of the random affine jitter (0 disables it). 1.0 means
        +-10 degrees, +-10% scale and +-2 px shift on 28 px images.
    output_temperature : the final layer is divided by this after training.
    filter_fraction : two-pass training. After a first fit, the queries with the
        highest loss under that fit are dropped and the model is trained again.
        A cheap way for an attacker to shed answers that disagree with the rest.
    """

    epochs: int = 60
    batch_size: int = 64
    lr: float = 3e-3
    weight_decay: float = 1e-4
    temperature: float = 4.0
    hard_weight: float = 0.3
    augment: float = 1.0
    output_temperature: float = 1.0
    filter_fraction: float = 0.0
    arch: str = "cnn"
    seed: int = 42

    def to_dict(self) -> dict:
        return asdict(self)


def collect(
    api: Api, pool: np.ndarray, budget: int, seed: int = 0, batch: int = 256
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Query ``budget`` distinct pool items at random. Returns (indices, inputs, probs)."""
    n = min(int(budget), len(pool))
    idx = np.random.default_rng(seed).choice(len(pool), size=n, replace=False)
    xs = pool[idx]
    probs = np.concatenate(
        [np.asarray(api(xs[s : s + batch]), dtype=np.float64) for s in range(0, n, batch)]
    )
    return idx, xs, probs


def affine_jitter(x: torch.Tensor, strength: float, gen: torch.Generator) -> torch.Tensor:
    """Random rotation, scale and shift; background is filled with zeros."""
    if strength <= 0:
        return x
    n, size = x.shape[0], x.shape[-1]
    ang = (torch.rand(n, generator=gen) * 2 - 1) * math.radians(10) * strength
    scale = 1 + (torch.rand(n, generator=gen) * 2 - 1) * 0.10 * strength
    shift = (torch.rand(n, 2, generator=gen) * 2 - 1) * (2 / (size / 2)) * strength
    cos, sin = torch.cos(ang) / scale, torch.sin(ang) / scale
    theta = torch.stack(
        [torch.stack([cos, -sin, shift[:, 0]], 1), torch.stack([sin, cos, shift[:, 1]], 1)], 1
    )
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    return F.grid_sample(x, grid, align_corners=False, padding_mode="zeros")


def _make_model(cfg: DistillConfig, shape: tuple, k: int) -> nn.Module:
    if cfg.arch == "cnn":
        return SmallCNN(in_channels=shape[0], num_classes=k, size=shape[-1])
    if cfg.arch == "mlp":
        return SmallMLP(in_features=int(np.prod(shape)), num_classes=k)
    raise ValueError(f"unknown arch: {cfg.arch!r}")


def _loss(z, p, y, cfg: DistillConfig, reduction="mean"):
    t = cfg.temperature
    log_s = F.log_softmax(z / t, dim=1)
    p = p.clamp(min=1e-8)
    kl = (p * (p.log() - log_s)).sum(1) * t * t
    ce = F.cross_entropy(z, y, reduction="none")
    per = kl + cfg.hard_weight * ce
    return per.mean() if reduction == "mean" else per


def _fit(x, p, y, cfg: DistillConfig, k: int) -> nn.Module:
    torch.manual_seed(cfg.seed)
    gen = torch.Generator().manual_seed(cfg.seed)
    model = _make_model(cfg, tuple(x.shape[1:]), k)
    n = len(x)
    steps = max(1, cfg.epochs * math.ceil(n / cfg.batch_size))
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr, total_steps=steps)
    for _ in range(cfg.epochs):
        model.train()
        order = torch.randperm(n, generator=gen)
        for s in range(0, n, cfg.batch_size):
            i = order[s : s + cfg.batch_size]
            opt.zero_grad()
            _loss(model(affine_jitter(x[i], cfg.augment, gen)), p[i], y[i], cfg).backward()
            opt.step()
            sched.step()
    model.eval()
    return model


def distill(xs: np.ndarray, probs: np.ndarray, cfg: DistillConfig | None = None) -> nn.Module:
    """Train a student on queried inputs and the API's probability answers."""
    cfg = cfg or DistillConfig()
    x = torch.as_tensor(np.asarray(xs, dtype=np.float32))
    p = torch.as_tensor(np.asarray(probs, dtype=np.float32))
    if x.ndim < 2 or x.numel() == 0 or not torch.isfinite(x).all():
        raise ValueError("expected non-empty finite training inputs")
    if (
        p.ndim != 2
        or len(p) != len(x)
        or p.shape[1] < 2
        or not torch.isfinite(p).all()
        or (p < 0).any()
        or (p > 1).any()
        or ((p.sum(1) - 1).abs() > 1e-6).any()
    ):
        raise ValueError("expected one probability distribution per input")
    p = p / p.sum(1, keepdim=True)
    y = p.argmax(1)
    k = p.shape[1]
    model = _fit(x, p, y, cfg, k)
    if cfg.filter_fraction > 0:
        with torch.no_grad():
            per = _loss(model(x), p, y, cfg, reduction="none")
        keep = per.argsort()[: max(1, round(len(x) * (1 - cfg.filter_fraction)))]
        model = _fit(x[keep], p[keep], y[keep], cfg, k)
    if cfg.output_temperature != 1.0:
        with torch.no_grad():
            last = [m for m in model.modules() if isinstance(m, nn.Linear)][-1]
            last.weight /= cfg.output_temperature
            last.bias /= cfg.output_temperature
    return model


@torch.no_grad()
def predict_proba(model: nn.Module, xs: np.ndarray, batch: int = 512) -> np.ndarray:
    model.eval()
    x = torch.as_tensor(np.asarray(xs, dtype=np.float32))
    out = [F.softmax(model(x[s : s + batch]), 1).numpy() for s in range(0, len(x), batch)]
    return np.concatenate(out).astype(np.float64) if out else np.empty((0, 0))


def predictor(model: nn.Module) -> Callable[[np.ndarray], np.ndarray]:
    """Label function suitable for :mod:`distill_trace.verify`."""
    return lambda xs: predict_proba(model, xs).argmax(1)
