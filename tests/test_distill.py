import numpy as np
import pytest

torch = pytest.importorskip("torch")

from distill_trace.distill import (
    DistillConfig,
    SmallCNN,
    affine_jitter,
    collect,
    distill,
    predict_proba,
    predictor,
)


def _toy(n=300, seed=0):
    """Two classes: bright blob top-left vs bottom-right, on 28x28."""
    rng = np.random.default_rng(seed)
    x = rng.random((n, 1, 28, 28)).astype(np.float32) * 0.1
    y = rng.integers(0, 2, n)
    for i, c in enumerate(y):
        r = slice(2, 12) if c == 0 else slice(16, 26)
        x[i, 0, r, r] += 0.8
    return x, y


def _teacher(x):
    # "API": class 0 if top-left is brighter, as 10-class probabilities
    tl = x[:, 0, 2:12, 2:12].mean((1, 2))
    br = x[:, 0, 16:26, 16:26].mean((1, 2))
    p = np.full((len(x), 10), 0.01)
    p[:, 0] = np.where(tl > br, 0.9, 0.01)
    p[:, 1] = np.where(tl > br, 0.01, 0.9)
    return p / p.sum(1, keepdims=True)


def test_collect_respects_budget_and_uniqueness():
    x, _ = _toy()
    calls = []

    def api(b):
        calls.append(len(b))
        return _teacher(b)

    idx, xs, p = collect(api, x, budget=120, batch=50)
    assert sum(calls) == 120 and len(set(idx.tolist())) == 120
    assert xs.shape == (120, 1, 28, 28) and p.shape == (120, 10)


def test_student_learns_the_teacher():
    x, _ = _toy()
    _, xs, p = collect(_teacher, x, budget=200)
    m = distill(xs, p, DistillConfig(epochs=8, augment=0.5))
    xt, _ = _toy(seed=1)
    agree = np.mean(predictor(m)(xt) == _teacher(xt).argmax(1))
    assert agree > 0.95


def test_output_temperature_keeps_labels():
    x, _ = _toy(n=100)
    _, xs, p = collect(_teacher, x, budget=100)
    a = distill(xs, p, DistillConfig(epochs=3))
    b = distill(xs, p, DistillConfig(epochs=3, output_temperature=8.0))
    pa, pb = predict_proba(a, xs), predict_proba(b, xs)
    assert np.array_equal(pa.argmax(1), pb.argmax(1))
    assert pb.max(1).mean() < pa.max(1).mean()


def test_filter_and_mlp_run():
    x, _ = _toy(n=80)
    _, xs, p = collect(_teacher, x, budget=80)
    m = distill(xs, p, DistillConfig(epochs=2, filter_fraction=0.2, arch="mlp"))
    assert predict_proba(m, xs).shape == (80, 10)


def test_jitter_is_identity_at_zero_and_keeps_shape():
    x = torch.rand(4, 1, 28, 28)
    g = torch.Generator().manual_seed(0)
    assert torch.equal(affine_jitter(x, 0.0, g), x)
    assert affine_jitter(x, 1.0, g).shape == x.shape


def test_param_count_close_to_course_student():
    n = sum(p.numel() for p in SmallCNN().parameters())
    assert 100_000 < n < 110_000


@pytest.mark.parametrize("row", [[0, 0], [np.nan, 1], [-1, 2], [0.1, 0.1]])
def test_distill_rejects_bad_probabilities(row):
    x, _ = _toy(1)
    with pytest.raises(ValueError):
        distill(x, [row])
