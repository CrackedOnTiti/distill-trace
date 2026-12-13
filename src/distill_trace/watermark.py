"""Keyed label watermark for a prediction API.

The owner wraps the model's output. For a small, key-dependent share of inputs the
API answers with a chosen wrong class instead of the model's own top-1. Selection and
the planted class both come from an HMAC of the input, so:

* the same input always gets the same answer (re-querying reveals nothing),
* without the key nobody can tell which inputs are marked,
* the owner can rebuild the trigger set from the query log at any time.

A model distilled from these answers tends to repeat the planted labels on the
marked inputs, while an independently trained model has no reason to.
This follows the idea of DAWN (Szyller et al., 2021), adapted to soft-label APIs.

Two ways to write the marked answer:

* ``dominant``: the planted class gets ``dominant`` probability and the rest is spread
  evenly. Strong signal, but the flat tail is easy to spot in the answers.
* ``swap``: the planted class and the model's top-1 swap probabilities. The answer has
  the same shape as an honest one, so it cannot be filtered on its shape alone.
"""

from __future__ import annotations

import hashlib
import hmac
from dataclasses import dataclass, field

import numpy as np


def input_digest(x: np.ndarray, quantize: int | None = 255) -> bytes:
    """Stable digest of one input.

    With ``quantize`` set, values in [0, 1] are rounded to that many levels first, so
    tiny float differences (float32 vs float64, re-encoding) do not change the digest.
    """
    a = np.asarray(x)
    if quantize:
        a = np.clip(np.rint(a.astype(np.float64) * quantize), 0, quantize).astype(np.uint16)
    else:
        a = np.ascontiguousarray(a, dtype=np.float32)
    h = hashlib.sha256()
    h.update(str(a.shape).encode())
    h.update(np.ascontiguousarray(a).tobytes())
    return h.digest()


@dataclass
class Trigger:
    """One marked query: the input, the model's own label and the planted one."""

    digest: str
    true_label: int
    planted_label: int
    x: np.ndarray = field(repr=False)


class KeyedWatermark:
    """Output transform that plants keyed wrong labels on a share of queries.

    Parameters
    ----------
    key : secret bytes. Keep it out of the code base; anyone with it can find the marks.
    rate : expected share of inputs that are marked.
    max_rate : hard cap on the share of answers whose label differs from the model's
        (the course benchmark allows at most 10%). Once the cap would be exceeded,
        further marked inputs are answered honestly.
    dominant : probability given to the planted class in ``dominant`` mode.
    mode : ``"dominant"`` or ``"swap"`` (see module docstring).
    quantize : passed to :func:`input_digest`.
    """

    def __init__(self, key: bytes, rate: float = 0.05, max_rate: float = 0.10,
                 dominant: float = 0.9, mode: str = "dominant",
                 quantize: int | None = 255):
        if not key:
            raise ValueError("key must not be empty")
        if not 0.0 <= rate <= 1.0 or not 0.0 <= max_rate <= 1.0:
            raise ValueError("rate and max_rate must be in [0, 1]")
        if not 0.0 < dominant <= 1.0:
            raise ValueError("dominant must be in (0, 1]")
        if mode not in ("dominant", "swap"):
            raise ValueError("mode must be 'dominant' or 'swap'")
        self.mode = mode
        self._key = bytes(key)
        self.rate = float(rate)
        self.max_rate = float(max_rate)
        self.dominant = float(dominant)
        self.quantize = quantize
        self.reset()

    def reset(self) -> None:
        """Start a new session: clears counters and the trigger log."""
        self.n_answered = 0
        self.n_marked = 0
        self.triggers: list[Trigger] = []
        self._seen: set[str] = set()

    def _mac(self, digest: bytes) -> bytes:
        return hmac.new(self._key, digest, hashlib.sha256).digest()

    def decide(self, x: np.ndarray, label: int, num_classes: int) -> int | None:
        """Planted class for this input, or None if it is not marked."""
        mac = self._mac(input_digest(x, self.quantize))
        u = int.from_bytes(mac[:8], "big") / 2.0**64
        if u >= self.rate:
            return None
        offset = 1 + int.from_bytes(mac[8:12], "big") % (num_classes - 1)
        return (int(label) + offset) % num_classes

    def __call__(self, inputs: np.ndarray, probs: np.ndarray) -> np.ndarray:
        """Return watermarked probabilities for a batch. Input arrays are not modified."""
        probs = np.array(probs, dtype=np.float64, copy=True)
        if probs.ndim != 2 or len(probs) != len(inputs):
            raise ValueError("probs must be [N, K] with one row per input")
        k = probs.shape[1]
        labels = probs.argmax(axis=1)
        for i in range(len(probs)):
            self.n_answered += 1
            planted = self.decide(inputs[i], labels[i], k)
            if planted is None:
                continue
            if (self.n_marked + 1) > self.max_rate * self.n_answered:
                continue
            if self.mode == "swap":
                top = labels[i]
                if probs[i, planted] == probs[i, top]:
                    continue  # tie: a swap would not change the label
                probs[i, top], probs[i, planted] = probs[i, planted], probs[i, top]
            else:
                probs[i] = (1.0 - self.dominant) / (k - 1)
                probs[i, planted] = self.dominant
            self.n_marked += 1
            d = input_digest(inputs[i], self.quantize).hex()
            if d not in self._seen:
                self._seen.add(d)
                self.triggers.append(Trigger(d, int(labels[i]), planted, np.array(inputs[i])))
        return probs

    @property
    def label_error_rate(self) -> float:
        return self.n_marked / self.n_answered if self.n_answered else 0.0

    def trigger_set(self) -> tuple[np.ndarray, np.ndarray]:
        """Marked inputs and their planted labels, ready for :mod:`distill_trace.verify`."""
        if not self.triggers:
            return np.empty((0,)), np.empty((0,), dtype=np.int64)
        xs = np.stack([t.x for t in self.triggers])
        ys = np.array([t.planted_label for t in self.triggers], dtype=np.int64)
        return xs, ys
