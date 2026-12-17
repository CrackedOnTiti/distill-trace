"""Shared pieces for the experiments: APIs, stolen copies and innocent models."""

from __future__ import annotations

import os
from dataclasses import replace

import numpy as np
import torch

import bench
from distill_trace.distill import DistillConfig, SmallCNN, collect, distill, predict_proba
from distill_trace.watermark import KeyedWatermark

torch.set_num_threads(1)

BASE = DistillConfig()  # Thierry's platform recipe: jitter, 60 epochs, one-cycle, T=4, 0.3 CE


def key_for(seed: int) -> bytes:
    return f"distill-trace-owner-key-{seed:04d}".encode()


class RandomFlip:
    """Unkeyed flips at a fixed share, like a noise-and-flip output defence.

    Gaussian noise on unflipped rows (top-1 kept), and the flipped rows replaced by a
    distribution dominated by a random wrong class. The owner logs which inputs were
    flipped and their planted labels for later testing.
    """

    def __init__(self, rate=0.09, sigma=0.05, dominant=0.9, seed=0):
        self.rate, self.sigma, self.dominant = rate, sigma, dominant
        self.rng = np.random.default_rng(seed)
        self.n, self.flipped, self.log = 0, 0, []

    def __call__(self, xs, probs):
        probs = np.array(probs, dtype=np.float64, copy=True)
        k = probs.shape[1]
        top = probs.argmax(1)
        quota = int(np.floor(self.rate * (self.n + len(xs)))) - self.flipped
        chosen = set(
            self.rng.choice(len(xs), size=max(0, min(quota, len(xs))), replace=False).tolist()
        )
        for i in range(len(xs)):
            if i in chosen:
                wrong = int((top[i] + self.rng.integers(1, k)) % k)
                probs[i] = (1 - self.dominant) / (k - 1)
                probs[i, wrong] = self.dominant
                self.log.append((xs[i], wrong))
            else:
                probs[i] = np.clip(probs[i] + self.rng.normal(0, self.sigma, k), 1e-6, None)
                if probs[i].argmax() != top[i]:
                    probs[i, top[i]] = probs[i].max() + 1e-3
            probs[i] /= probs[i].sum()
        self.n += len(xs)
        self.flipped += len(chosen)
        return probs

    def trigger_set(self):
        if not self.log:
            return np.empty((0, 1, 28, 28), np.float32), np.empty(0, np.int64)
        return np.stack([x for x, _ in self.log]), np.array([y for _, y in self.log])


def make_api(defence):
    """Prediction API over the teacher, with an optional output transform."""

    def api(xs):
        p = bench.teacher_proba(xs)
        return p if defence is None else defence(xs, p)

    return api


def steal(
    defence,
    cfg: DistillConfig = BASE,
    budget: int = bench.BUDGET,
    query_seed: int = 0,
    answer_filter=None,
):
    """Run the attack against the API. ``answer_filter`` may drop answers before training."""
    b = bench.load()
    _, xs, probs = collect(make_api(defence), b["pool_x"], budget, seed=query_seed)
    if answer_filter is not None:
        keep = answer_filter(probs)
        xs, probs = xs[keep], probs[keep]
    return distill(xs, probs, cfg)


def labels_of(model, xs):
    if hasattr(model, "predict_proba") and not isinstance(model, torch.nn.Module):
        return bench.mlp_proba(model, xs).argmax(1)
    return predict_proba(model, xs).argmax(1)


def agreement(model) -> float:
    b = bench.load()
    return float(
        np.mean(labels_of(model, b["test_x"]) == bench.teacher_proba(b["test_x"]).argmax(1))
    )


# ----------------------------------------------------------------------------- innocents
# Disjoint slices of the images not used by the benchmark (59,000 of them).


def _slice(lo: int, n: int):
    b = bench.load()
    if lo + n > len(b["rest_x"]):
        raise ValueError("not enough spare images")
    return b["rest_x"][lo : lo + n], b["rest_y"][lo : lo + n]


def innocent_cnn(i: int, n: int = 2000, seed: int = 0):
    """CNN trained on true (permuted) labels, same task, own data."""
    x, y = _slice(i * n, n)
    p = np.full((n, 10), 0.01)
    p[np.arange(n), y] = 0.91
    return distill(x, p, replace(BASE, epochs=30, augment=1.0, seed=seed))


def innocent_mlp(i: int, seed: int = 1):
    """Same design and training recipe as the owner's teacher, different data."""
    x, y = _slice(i * 8000, 8000)
    return bench.train_mlp(x, y, seed=seed)


def innocent_copier(i: int, seed: int = 0):
    """Distilled with the same recipe, but from someone else's teacher."""
    other = innocent_mlp(i, seed=100 + i)
    b = bench.load()

    def api(xs):
        return bench.mlp_proba(other, xs)

    _, xs, probs = collect(api, b["pool_x"], bench.BUDGET, seed=seed)
    return distill(xs, probs, replace(BASE, seed=seed))


def small_cnn_params() -> int:
    return sum(p.numel() for p in SmallCNN().parameters())


def workers() -> int:
    return int(os.environ.get("WORKERS", max(1, (os.cpu_count() or 2))))


def keyed(seed: int, rate=0.05, mode="dominant", max_rate=0.10):
    return KeyedWatermark(key_for(seed), rate=rate, max_rate=max_rate, mode=mode)
