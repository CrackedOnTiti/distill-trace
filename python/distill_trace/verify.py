"""Watermark verification (Rust implementation).

Functions take label-predicting callables, so the suspect can be a remote API.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from . import _core
from .evidence import Evidence

Predict = Callable[[np.ndarray], np.ndarray]


def _label_values(values) -> list[int]:
    a = np.asarray(values)
    if (
        a.dtype.kind not in "iuf"
        or not np.isfinite(a).all()
        or (a < 0).any()
        or (a >= 2**63).any()
        or (a != np.floor(a)).any()
    ):
        raise ValueError("expected finite non-negative integer labels")
    return a.astype(np.int64).ravel().tolist()


def _labels(predict: Predict, xs) -> list[int]:
    return _label_values(predict(xs))


def verify_watermark(
    predict: Predict,
    xs: np.ndarray,
    planted: np.ndarray,
    num_classes: int,
    references: Sequence[Predict] = (),
    alpha: float = 0.01,
    null: str = "max",
) -> Evidence:
    """One-sided exact binomial test of the suspect's hits on the trigger set.

    ``null`` is ``"chance"`` (1/(K-1)), ``"reference"`` (95% upper bound measured on
    ``references``) or ``"max"`` (the stricter of the two).
    """
    planted = _label_values(planted)
    if len(xs) == 0:
        raise ValueError("empty trigger set: nothing to verify")
    if len(planted) != len(xs):
        raise ValueError("one planted label required per trigger")
    refs = [_labels(f, xs) for f in references]
    return Evidence.from_json(
        _core.verify_watermark(_labels(predict, xs), planted, num_classes, refs, alpha, null)
    )


def triggers_needed(
    hit_rate: float, null_rate: float, alpha: float = 0.01, max_n: int = 100_000, power: float = 0.8
) -> int | None:
    """Smallest trigger set reaching the target binomial power."""
    return _core.triggers_needed(hit_rate, null_rate, alpha, max_n, power)


def trigger_plan(
    hit_rate: float, null_rate: float, alpha: float = 0.01, power: float = 0.8, max_n: int = 100_000
) -> tuple[int, int] | None:
    """Minimum (independent triggers, rejecting hits) for p < alpha, or None."""
    return _core.trigger_plan(hit_rate, null_rate, alpha, power, max_n)
