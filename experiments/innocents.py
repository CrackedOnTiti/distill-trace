"""Train the innocent models once and keep their labels on the pool and the test set.

Three families, none of which ever saw the owner's API:
  cnn     the attacker's architecture trained on 2,000 true-labelled images of its own
  mlp     the owner's own design and recipe trained on 8,000 images of its own
  copier  a CNN distilled, with the attacker's recipe, from someone else's MLP
The first six CNNs are the owner's reference panel; the rest are only used as suspects.
"""

from __future__ import annotations

import multiprocessing as mp

import numpy as np

import bench
import common
from runner import RUNS

PLAN = [("cnn", i) for i in range(12)] + [("mlp", i) for i in range(7)]
PLAN += [("copier", i) for i in range(6)]
PANEL = [f"cnn{i}" for i in range(6)]


def _fit(item):
    kind, i = item
    model = {
        "cnn": lambda: common.innocent_cnn(i, seed=i),
        "mlp": lambda: common.innocent_mlp(i, seed=1 + i),
        "copier": lambda: common.innocent_copier(i, seed=i),
    }[kind]()
    b = bench.load()
    return f"{kind}{i}", common.labels_of(model, b["pool_x"]), common.labels_of(model, b["test_x"])


def build() -> None:
    with mp.get_context("spawn").Pool(common.workers()) as pool:
        out = pool.map(_fit, PLAN)
    RUNS.mkdir(exist_ok=True)
    np.savez_compressed(
        RUNS / "innocents.npz",
        names=np.array([n for n, _, _ in out]),
        pool_labels=np.stack([p for _, p, _ in out]),
        test_labels=np.stack([t for _, _, t in out]),
    )


def load() -> dict:
    path = RUNS / "innocents.npz"
    if not path.exists():
        build()
    with np.load(path) as z:
        names = [str(n) for n in z["names"]]
        return {
            n: {"pool": z["pool_labels"][i], "test": z["test_labels"][i]}
            for i, n in enumerate(names)
        }


if __name__ == "__main__":
    build()
    b = bench.load()
    t = bench.teacher_proba(b["test_x"]).argmax(1)
    for n, d in load().items():
        print(
            f"{n:8s} accuracy {np.mean(d['test'] == b['test_y']):.3f} "
            f"agreement {np.mean(d['test'] == t):.3f}"
        )
