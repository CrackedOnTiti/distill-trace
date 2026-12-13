"""Natural fingerprints: provenance signals that need no preparation.

A watermark has to be planted before the copying happens. A fingerprint uses what
the teacher already does. Two checks are provided, and they behave very differently:

``shared_errors``
    How often the suspect repeats the owner's exact wrong answer on inputs the owner
    gets wrong. Intuitive, and unreliable: errors cluster on genuinely hard inputs,
    so an independent model with a similar design can share them at a high rate.
    Kept here because it is the check people reach for first, and the reference
    calibration shows when it would accuse the wrong party.

``idiosyncrasy``
    Inputs where the owner disagrees with the consensus of models it is not related
    to. Agreeing with the owner there is unusual for an independent model and
    expected for a copy. The probe set is chosen with one group of reference models
    and the null is measured on a second, disjoint group, so the selection does not
    bias the test.

Every function takes label-predicting callables, so the suspect can be a remote API.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field

import numpy as np

from .stats import binom_sf, clopper_pearson, upper_bound_rate

Predict = Callable[[np.ndarray], np.ndarray]


@dataclass
class FingerprintEvidence:
    method: str
    n_probes: int
    suspect_matches: int
    suspect_rate: float
    suspect_rate_ci95: tuple[float, float]
    reference_rates: list[float]
    null_rate: float
    p_value: float
    empirical_rank_p: float
    alpha: float
    decision: str
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def _evidence(method, matches_s, n, ref_matches, alpha, notes) -> FingerprintEvidence:
    ref_rates = [m / n for m in ref_matches] if n else []
    pooled = upper_bound_rate(sum(ref_matches), n * len(ref_matches)) if ref_matches else 1.0
    p = binom_sf(matches_s, n, pooled) if n else 1.0
    rate = matches_s / n if n else 0.0
    # rank of the suspect among references: small only if it beats most of them
    rank_p = (1 + sum(r >= rate for r in ref_rates)) / (1 + len(ref_rates))
    if ref_rates and max(ref_rates) >= rate:
        notes = [*notes, "an unrelated reference model scores at least as high as the suspect"]
    decided = p < alpha and rank_p <= max(alpha, 1.0 / (1 + len(ref_rates)))
    return FingerprintEvidence(
        method=method, n_probes=n, suspect_matches=matches_s, suspect_rate=rate,
        suspect_rate_ci95=clopper_pearson(matches_s, n), reference_rates=ref_rates,
        null_rate=pooled, p_value=p, empirical_rank_p=rank_p, alpha=alpha,
        decision="fingerprint match" if decided else "no conclusion", notes=notes,
    )


def shared_errors(owner: Predict, suspect: Predict, references: Sequence[Predict],
                  xs: np.ndarray, labels: np.ndarray, alpha: float = 0.01) -> FingerprintEvidence:
    """Rate at which a model repeats the owner's exact mistakes."""
    yo = np.asarray(owner(xs))
    wrong = yo != np.asarray(labels)
    xw, yw = xs[wrong], yo[wrong]
    n = int(wrong.sum())
    if n == 0:
        raise ValueError("the owner makes no mistakes on these inputs")
    m_s = int(np.sum(np.asarray(suspect(xw)) == yw))
    ref = [int(np.sum(np.asarray(f(xw)) == yw)) for f in references]
    return _evidence("shared_errors", m_s, n, ref, alpha,
                     ["errors concentrate on hard inputs; read together with the reference rates"])


def idiosyncratic_probes(owner: Predict, select_refs: Sequence[Predict], xs: np.ndarray,
                         min_agree: float = 0.5) -> np.ndarray:
    """Indices where the owner's label differs from the selection references' majority.

    ``min_agree`` is the share of selection references that must agree with each other
    on the majority label, so that the owner is the odd one out and not just one of
    many confused models.
    """
    if len(select_refs) < 2:
        raise ValueError("need at least two selection references")
    yo = np.asarray(owner(xs))
    preds = np.stack([np.asarray(f(xs)) for f in select_refs])
    k = int(max(preds.max(), yo.max())) + 1
    counts = np.stack([(preds == c).sum(0) for c in range(k)])
    maj = counts.argmax(0)
    share = counts.max(0) / len(select_refs)
    return np.flatnonzero((maj != yo) & (share >= min_agree))


def idiosyncrasy(owner: Predict, suspect: Predict, select_refs: Sequence[Predict],
                 calib_refs: Sequence[Predict], xs: np.ndarray, alpha: float = 0.01,
                 min_agree: float = 0.5) -> FingerprintEvidence:
    """Agreement with the owner where the owner is the odd one out."""
    if not calib_refs:
        raise ValueError("need calibration references, disjoint from the selection ones")
    if any(c is s for c in calib_refs for s in select_refs):
        raise ValueError("calibration and selection references must be different models")
    idx = idiosyncratic_probes(owner, select_refs, xs, min_agree)
    n = len(idx)
    if n == 0:
        raise ValueError("no idiosyncratic inputs found; use a larger or harder probe pool")
    xp, yo = xs[idx], np.asarray(owner(xs))[idx]
    m_s = int(np.sum(np.asarray(suspect(xp)) == yo))
    ref = [int(np.sum(np.asarray(f(xp)) == yo)) for f in calib_refs]
    return _evidence("idiosyncrasy", m_s, n, ref, alpha,
                     [(f"{n} probes selected with {len(select_refs)} references, "
                       f"null measured on {len(calib_refs)} others")])
