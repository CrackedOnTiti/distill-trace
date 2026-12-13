import math

import numpy as np
import pytest

from distill_trace.stats import binom_sf, clopper_pearson, upper_bound_rate
from distill_trace.verify import triggers_needed, verify_watermark


def test_binom_sf_matches_direct_sum():
    n, p = 20, 0.3
    for k in range(22):
        direct = sum(math.comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(k, n + 1))
        assert binom_sf(k, n, p) == pytest.approx(direct, rel=1e-9, abs=1e-15)


def test_clopper_pearson_known_values():
    lo, hi = clopper_pearson(0, 10)
    assert lo == 0.0 and hi == pytest.approx(0.3085, abs=1e-3)
    lo, hi = clopper_pearson(5, 10)
    assert lo == pytest.approx(0.1871, abs=1e-3) and hi == pytest.approx(0.8129, abs=1e-3)


def test_rule_of_three():
    # zero events in n trials: 95% upper bound close to 3/n
    assert upper_bound_rate(0, 300) == pytest.approx(3 / 300, rel=0.02)


def _const(labels):
    return lambda xs: np.asarray(labels)


def test_copy_detected_innocent_not():
    planted = np.arange(40) % 10
    xs = np.zeros((40, 1))
    copy = _const(np.where(np.arange(40) < 15, planted, (planted + 1) % 10))
    innocent = _const((planted + 3) % 10)
    ev = verify_watermark(copy, xs, planted, 10, references=[innocent, innocent])
    assert ev.matches == 15 and ev.decision == "watermark detected"
    ev2 = verify_watermark(innocent, xs, planted, 10)
    assert ev2.matches == 0 and ev2.decision == "not detected"


def test_max_null_uses_reference_when_stricter():
    planted = np.zeros(20, dtype=int)
    xs = np.zeros((20, 1))
    noisy_ref = _const(np.r_[np.zeros(10), np.ones(10)].astype(int))  # 50% hits
    ev = verify_watermark(_const(planted), xs, planted, 10, references=[noisy_ref])
    assert ev.null_rate > 0.5 and "reference" in ev.null_source


def test_empty_trigger_set_refused():
    with pytest.raises(ValueError):
        verify_watermark(_const([]), np.zeros((0, 1)), np.zeros(0, dtype=int), 10)


def test_triggers_needed_monotone():
    a = triggers_needed(0.3, 1 / 9)
    b = triggers_needed(0.9, 1 / 9)
    assert a is not None and b is not None and b < a
