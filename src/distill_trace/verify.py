"""Watermark verification: did a suspect model learn the planted labels?

The test counts how many marked inputs the suspect labels with the planted class and
asks how surprising that count is for a model that never saw the watermarked answers.

The null hit rate matters more than anything else here. Two choices are offered:

* ``chance``: 1 / (K - 1), a model that guesses among the wrong classes. Conservative
  for well-trained models, which almost never pick one specific wrong class.
* ``reference``: measured on independently trained models the owner controls, then
  replaced by its one-sided upper confidence bound so a small reference sample does
  not make the test look stronger than it is.

The stricter (larger) of the two is used unless the caller says otherwise.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field

import numpy as np

from .stats import binom_sf, clopper_pearson, upper_bound_rate

Predict = Callable[[np.ndarray], np.ndarray]


def hits(predict: Predict, xs: np.ndarray, planted: np.ndarray) -> int:
    """Number of marked inputs labelled with the planted class."""
    if len(xs) == 0:
        return 0
    return int(np.sum(np.asarray(predict(xs)) == np.asarray(planted)))


@dataclass
class WatermarkEvidence:
    n_triggers: int
    hits: int
    hit_rate: float
    hit_rate_ci95: tuple[float, float]
    null_rate: float
    null_source: str
    p_value: float
    alpha: float
    decision: str
    reference_hits: list[int] = field(default_factory=list)
    reference_trials: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


def null_from_references(ref_predicts: Sequence[Predict], xs: np.ndarray,
                         planted: np.ndarray, confidence: float = 0.95) -> tuple[float, list[int]]:
    """Upper confidence bound on the hit rate of models that never saw the marks."""
    ref_hits = [hits(f, xs, planted) for f in ref_predicts]
    trials = len(ref_predicts) * len(xs)
    return upper_bound_rate(sum(ref_hits), trials, confidence), ref_hits


def verify_watermark(predict: Predict, xs: np.ndarray, planted: np.ndarray,
                     num_classes: int, references: Sequence[Predict] = (),
                     alpha: float = 0.01, null: str = "max") -> WatermarkEvidence:
    """One-sided exact binomial test of the suspect's hit count.

    ``null`` is one of ``"chance"``, ``"reference"`` or ``"max"`` (the larger of both).
    """
    n = len(xs)
    if n == 0:
        raise ValueError("empty trigger set: nothing to verify")
    k = hits(predict, xs, planted)

    chance = 1.0 / (num_classes - 1)
    ref_rate, ref_hits = (None, [])
    if references:
        ref_rate, ref_hits = null_from_references(references, xs, planted)

    if null == "chance" or (null == "max" and ref_rate is None):
        p0, source = chance, "chance 1/(K-1)"
    elif null == "reference":
        if ref_rate is None:
            raise ValueError("null='reference' needs reference models")
        p0, source = ref_rate, f"reference models (95% upper bound, {len(references)} models)"
    elif null == "max":
        if ref_rate >= chance:
            p0, source = ref_rate, f"reference models (95% upper bound, {len(references)} models)"
        else:
            p0, source = chance, "chance 1/(K-1), stricter than the reference bound"
    else:
        raise ValueError(f"unknown null: {null!r}")

    p = binom_sf(k, n, p0)
    return WatermarkEvidence(
        n_triggers=n, hits=k, hit_rate=k / n, hit_rate_ci95=clopper_pearson(k, n),
        null_rate=p0, null_source=source, p_value=p, alpha=alpha,
        decision="watermark detected" if p < alpha else "not detected",
        reference_hits=ref_hits, reference_trials=n * len(references),
    )


def triggers_needed(hit_rate: float, null_rate: float, alpha: float = 0.01,
                    max_n: int = 100_000) -> int | None:
    """Smallest trigger set where a model with ``hit_rate`` is expected to pass.

    Uses the expected hit count (rounded down), so it is a planning figure, not a
    guarantee for any single model.
    """
    for n in range(1, max_n + 1):
        k = int(np.floor(hit_rate * n))
        if k > 0 and binom_sf(k, n, null_rate) < alpha:
            return n
    return None
