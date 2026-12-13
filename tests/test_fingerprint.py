import numpy as np
import pytest

from distill_trace.fingerprint import idiosyncrasy, idiosyncratic_probes, shared_errors

rng = np.random.default_rng(0)
N = 600
XS = np.arange(N).reshape(N, 1)
TRUTH = rng.integers(0, 10, N)


def _model(error_rate, seed, base=None, copy_rate=0.0):
    """Label function: truth with some errors; optionally copies `base`'s answers."""
    r = np.random.default_rng(seed)
    y = TRUTH.copy()
    flip = r.random(N) < error_rate
    y[flip] = (y[flip] + r.integers(1, 10, flip.sum())) % 10
    if base is not None:
        cp = r.random(N) < copy_rate
        y[cp] = base[cp]
    return lambda xs, y=y: y[np.asarray(xs).ravel()]


OWNER = _model(0.15, 1)
OWNER_Y = OWNER(XS)


def test_shared_errors_detects_a_close_copy():
    copy = _model(0.15, 2, base=OWNER_Y, copy_rate=0.9)
    refs = [_model(0.15, s) for s in range(10, 14)]
    ev = shared_errors(OWNER, copy, refs, XS, TRUTH)
    assert ev.decision == "fingerprint match"
    assert ev.suspect_rate > max(ev.reference_rates)


def test_shared_errors_flags_when_a_reference_matches_the_suspect():
    innocent = _model(0.15, 3)
    lookalike = _model(0.15, 4, base=OWNER_Y, copy_rate=0.5)
    ev = shared_errors(OWNER, innocent, [lookalike, _model(0.15, 5)], XS, TRUTH)
    assert ev.decision == "no conclusion"
    assert any("reference model scores" in n for n in ev.notes)


def test_idiosyncrasy_separates_copy_from_innocent():
    sel = [_model(0.15, s) for s in range(20, 25)]
    cal = [_model(0.15, s) for s in range(30, 35)]
    copy = _model(0.15, 6, base=OWNER_Y, copy_rate=0.8)
    innocent = _model(0.15, 7)
    ev_c = idiosyncrasy(OWNER, copy, sel, cal, XS)
    ev_i = idiosyncrasy(OWNER, innocent, sel, cal, XS)
    assert ev_c.decision == "fingerprint match"
    assert ev_i.decision == "no conclusion"


def test_probe_selection_requires_disagreement():
    sel = [_model(0.0, s) for s in range(3)]  # perfect models: all agree with truth
    idx = idiosyncratic_probes(OWNER, sel, XS)
    assert np.all(OWNER_Y[idx] != TRUTH[idx])


def test_reference_groups_must_be_disjoint():
    r = _model(0.1, 8)
    with pytest.raises(ValueError):
        idiosyncrasy(OWNER, r, [r, _model(0.1, 9)], [r], XS)


def test_no_owner_errors_refused():
    with pytest.raises(ValueError):
        shared_errors(lambda xs: TRUTH[np.asarray(xs).ravel()], OWNER, [OWNER], XS, TRUTH)
