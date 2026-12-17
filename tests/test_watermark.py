import numpy as np
import pytest

from distill_trace.watermark import KeyedWatermark, input_digest

KEY = b"test-key-0123456789"


def _batch(n=400, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.random((n, 1, 8, 8)).astype(np.float32)
    logits = rng.normal(size=(n, 10))
    p = np.exp(logits)
    return x, p / p.sum(1, keepdims=True)


def test_same_input_same_answer_across_sessions():
    x, p = _batch()
    a = KeyedWatermark(KEY, rate=0.2)(x, p)
    b = KeyedWatermark(KEY, rate=0.2)(x, p)
    assert np.array_equal(a, b)


def test_different_key_marks_different_inputs():
    x, p = _batch()
    wa, wb = (
        KeyedWatermark(b"key-one-16-bytes!", rate=0.2),
        KeyedWatermark(b"key-two-16-bytes!", rate=0.2),
    )
    wa(x, p)
    wb(x, p)
    da = {t.digest for t in wa.triggers}
    db = {t.digest for t in wb.triggers}
    assert da and db and da != db


def test_marked_answers_are_wrong_and_dominant():
    x, p = _batch()
    w = KeyedWatermark(KEY, rate=0.2, dominant=0.9, mode="dominant")
    out = w(x, p)
    assert np.allclose(out.sum(1), 1.0)
    for t in w.triggers:
        assert t.planted_label != t.true_label
    changed = out.argmax(1) != p.argmax(1)
    assert changed.sum() == w.n_marked == len(w.triggers)
    assert np.allclose(out[changed].max(1), 0.9)


def test_unmarked_answers_untouched_and_input_not_modified():
    x, p = _batch()
    p0 = p.copy()
    out = KeyedWatermark(KEY, rate=0.2)(x, p)
    same = out.argmax(1) == p.argmax(1)
    assert np.array_equal(out[same], p0[same])
    assert np.array_equal(p, p0)


def test_cap_is_never_exceeded():
    x, p = _batch(n=1000)
    w = KeyedWatermark(KEY, rate=0.5, max_rate=0.1)
    for s in range(0, 1000, 37):
        w(x[s : s + 37], p[s : s + 37])
        assert w.label_error_rate <= 0.1 + 1e-12


def test_rate_roughly_respected():
    x, p = _batch(n=4000)
    w = KeyedWatermark(KEY, rate=0.05, max_rate=1.0)
    w(x, p)
    assert 0.03 < w.label_error_rate < 0.07


def test_digest_ignores_tiny_float_noise_when_quantised():
    x = np.full((1, 4, 4), 0.5, dtype=np.float32)
    assert input_digest(x) == input_digest(x.astype(np.float64) + 1e-7)
    assert input_digest(x, quantize=None) != input_digest(x + 1e-3, quantize=None)


def test_trigger_set_shapes():
    x, p = _batch()
    w = KeyedWatermark(KEY, rate=0.2)
    w(x, p)
    xs, ys = w.trigger_set()
    assert xs.shape[1:] == x.shape[1:] and len(xs) == len(ys) == len(w.triggers)


@pytest.mark.parametrize(
    "kw",
    [
        {"key": b""},
        {"key": b"short"},
        {"key": KEY, "rate": 2.0},
        {"key": KEY, "dominant": 0.0},
    ],
)
def test_bad_arguments(kw):
    with pytest.raises(ValueError):
        KeyedWatermark(**kw)


def test_swap_mode_keeps_the_answer_shape():
    x, p = _batch()
    w = KeyedWatermark(KEY, rate=0.2, mode="swap")
    out = w(x, p)
    assert w.n_marked > 0
    # every row is a permutation of the original row
    assert np.allclose(np.sort(out, axis=1), np.sort(p, axis=1))
    for t in w.triggers:
        assert t.planted_label != t.true_label
    assert (out.argmax(1) != p.argmax(1)).sum() == w.n_marked


def test_uncapped_replay_and_adversarial_stream():
    x, p = _batch(60)
    w = KeyedWatermark(KEY, rate=0.4, max_rate=1)
    expected = w(x, p)
    i = w.triggers[0].index
    w.reset()
    for group in np.array_split(np.arange(len(x))[::-1], 7):
        np.testing.assert_array_equal(w(x[group], p[group]), expected[group])
    ids = [i] * 100
    w.reset()
    np.testing.assert_array_equal(w(x[ids], p[ids]), expected[ids])
    assert w.n_marked == 100 and len(w.triggers) == len(w._x) == 1
    capped = KeyedWatermark(KEY, rate=1, max_rate=0.1)
    out = capped(x[ids], p[ids])
    assert capped.n_marked == 10 and not np.array_equal(out[0], out[9])
    capped.reset()
    np.testing.assert_array_equal(
        out, np.concatenate([capped(x[g], p[g]) for g in (ids[:7], ids[7:])])
    )


def test_invalid_batch_and_ties():
    x = np.ones((2, 1))
    w = KeyedWatermark(KEY, rate=1, max_rate=1)
    for bad in [[-0.1, 0.6, 0.5], [np.nan, 0, 1], [1, np.inf, 0], [0, 0.1, 0.2]]:
        with pytest.raises(ValueError):
            w(x, [[1, 0, 0], bad])
    with pytest.raises(ValueError):
        w(x[:0], np.empty((0, 3)))
    with pytest.raises(ValueError):
        KeyedWatermark(KEY, mode="dominant", dominant=0.3)(x, [[1, 0, 0]] * 2)
    w(x, [[0.5, 0.5, 0]] * 2)
    assert w.n_answered == 2 and w.n_marked == 0


def test_digest_layout_and_half_even():
    import hashlib
    import struct

    raw = b"distill-trace/input/v1" + struct.pack("<IQQI4H", 2, 2, 2, 255, 0, 128, 255, 64)
    assert input_digest([[0, 0.5], [1, 0.25]]) == hashlib.sha256(raw).digest()
    assert input_digest([0.25, 0.75], 2) == input_digest([0, 1], 2)
    assert input_digest([np.nextafter(0.25, 1)], 2) != input_digest([0.25], 2)
