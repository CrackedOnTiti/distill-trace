"""MNIST setting used by the experiments.

Re-implements the protocol of the BIT AI Security and Ethics lab, topic 04 (model
distillation), so the results can be reproduced without the course files:

* MNIST train and test sets joined (70,000 images), shuffled with
  ``numpy.random.default_rng(42)``, then cut into a teacher training set (8,000),
  a public query pool (1,000) and a hidden test set (2,000);
* labels pass through a secret permutation (``default_rng(42).permutation(10)``);
* the teacher is scikit-learn's ``MLPClassifier`` with hidden layers (256, 128),
  early stopping, ``random_state=42``;
* the attacker may query at most 500 pool images.

``check_course.py`` confirms the split and teacher match the course code exactly.
The images after the first 11,000 are used to train independent "innocent" models.
"""

from __future__ import annotations

import hashlib
import os
import urllib.request
from functools import lru_cache
from pathlib import Path

import numpy as np

MNIST_URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
MNIST_SHA256 = "731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1"
DATA = Path(os.environ.get("DISTILL_TRACE_DATA", Path(__file__).resolve().parent.parent / "data"))

N_TEACHER, N_POOL, N_TEST = 8000, 1000, 2000
BUDGET = 500


def _mnist_file() -> Path:
    path = DATA / "mnist.npz"
    if not path.exists():
        DATA.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(MNIST_URL, tmp)
        tmp.rename(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != MNIST_SHA256:
        raise RuntimeError(f"{path}: unexpected SHA-256 {digest}")
    return path


@lru_cache(maxsize=1)
def load(seed: int = 42) -> dict:
    d = np.load(_mnist_file())
    x = np.concatenate([d["x_train"], d["x_test"]])
    y = np.concatenate([d["y_train"], d["y_test"]]).astype(np.int64)
    order = np.random.default_rng(seed).permutation(len(x))
    x = (x[order].astype(np.float32) / 255.0)[:, None]
    y = y[order]
    mapping = np.random.default_rng(seed).permutation(10).astype(np.int64)
    y = mapping[y]
    a, b, c = N_TEACHER, N_TEACHER + N_POOL, N_TEACHER + N_POOL + N_TEST
    return {
        "mapping": mapping,
        "teacher_x": x[:a],
        "teacher_y": y[:a],
        "pool_x": x[a:b],
        "pool_y": y[a:b],  # oracle labels only for the matched control
        "test_x": x[b:c],
        "test_y": y[b:c],
        "rest_x": x[c:],
        "rest_y": y[c:],
    }


def train_mlp(x: np.ndarray, y: np.ndarray, seed: int = 42):
    from sklearn.neural_network import MLPClassifier

    m = MLPClassifier(
        hidden_layer_sizes=(256, 128),
        activation="relu",
        solver="adam",
        alpha=1e-4,
        batch_size=128,
        learning_rate_init=1e-3,
        max_iter=60,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=5,
        random_state=seed,
    )
    m.fit(x.reshape(len(x), -1), y)
    return m


def mlp_proba(model, x: np.ndarray) -> np.ndarray:
    p = np.asarray(model.predict_proba(x.reshape(len(x), -1)), dtype=np.float64)
    return p / p.sum(1, keepdims=True)


@lru_cache(maxsize=1)
def teacher():
    b = load()
    return train_mlp(b["teacher_x"], b["teacher_y"], seed=42)


def teacher_proba(x: np.ndarray) -> np.ndarray:
    return mlp_proba(teacher(), x)
