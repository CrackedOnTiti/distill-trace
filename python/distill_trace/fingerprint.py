"""Natural fingerprints (Rust implementation). See ``fingerprint.rs`` for the reasoning.

``shared_errors`` is the intuitive check and an unreliable one; ``idiosyncrasy`` picks
probes with one group of reference models and measures the null on another.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from . import _core
from .evidence import Evidence

Predict = Callable[[np.ndarray], np.ndarray]


def _labels(f: Predict, xs) -> list[int]:
    return np.asarray(f(xs)).astype(np.int64).ravel().tolist()


def shared_errors(
    owner: Predict,
    suspect: Predict,
    references: Sequence[Predict],
    xs: np.ndarray,
    labels: np.ndarray,
    alpha: float = 0.01,
) -> Evidence:
    return Evidence.from_json(
        _core.shared_errors(
            _labels(owner, xs),
            _labels(suspect, xs),
            [_labels(f, xs) for f in references],
            np.asarray(labels).astype(np.int64).ravel().tolist(),
            alpha,
        )
    )


def idiosyncratic_probes(
    owner: Predict, select_refs: Sequence[Predict], xs: np.ndarray, min_agree: float = 0.5
) -> np.ndarray:
    return np.asarray(
        _core.idiosyncratic_probes(
            _labels(owner, xs), [_labels(f, xs) for f in select_refs], min_agree
        ),
        dtype=np.int64,
    )


def idiosyncrasy(
    owner: Predict,
    suspect: Predict,
    select_refs: Sequence[Predict],
    calib_refs: Sequence[Predict],
    xs: np.ndarray,
    alpha: float = 0.01,
    min_agree: float = 0.5,
) -> Evidence:
    if any(c is s for c in calib_refs for s in select_refs):
        raise ValueError("calibration and selection references must be different models")
    return Evidence.from_json(
        _core.idiosyncrasy(
            _labels(owner, xs),
            _labels(suspect, xs),
            [_labels(f, xs) for f in select_refs],
            [_labels(f, xs) for f in calib_refs],
            alpha,
            min_agree,
        )
    )
