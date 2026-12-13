"""Keyed label watermark for a prediction API (Rust implementation).

See the crate documentation for the design. In short: an HMAC of each input decides
whether the answer is marked and which wrong class it gets, so the same input always
gets the same answer and the owner can rebuild the trigger set from a query log.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import _core


def input_digest(x: np.ndarray, quantize: int | None = 255) -> bytes:
    """Stable SHA-256 digest of one input (see ``digest.rs`` for the exact layout)."""
    return _core.input_digest(np.ascontiguousarray(x, dtype=np.float64), quantize)


@dataclass
class Trigger:
    index: int
    digest: bytes
    true_label: int
    planted_label: int
    x: np.ndarray = field(repr=False)


class KeyedWatermark:
    """Output transform that plants keyed wrong labels on a share of queries.

    ``wm(inputs, probs)`` returns the answers to send back; the inputs and probabilities
    passed in are not modified. Keep the key out of the code base.
    """

    def __init__(
        self,
        key: bytes,
        rate: float = 0.05,
        max_rate: float = 0.10,
        dominant: float = 0.9,
        mode: str = "dominant",
        quantize: int | None = 255,
    ):
        self._wm = _core.Watermark(bytes(key), rate, max_rate, dominant, mode, quantize)
        self.rate, self.max_rate, self.mode = rate, max_rate, mode
        self._x: dict[int, np.ndarray] = {}

    def __repr__(self) -> str:
        return repr(self._wm)

    def reset(self) -> None:
        self._wm.reset()
        self._x.clear()

    def __call__(self, inputs: np.ndarray, probs: np.ndarray) -> np.ndarray:
        x = np.ascontiguousarray(inputs, dtype=np.float64)
        p = np.ascontiguousarray(probs, dtype=np.float64)
        start = self._wm.n_answered
        out, planted = self._wm.apply(x, p)
        for i, c in enumerate(planted):
            if c is not None:
                self._x.setdefault(start + i, np.array(inputs[i]))
        return out

    @property
    def n_answered(self) -> int:
        return self._wm.n_answered

    @property
    def n_marked(self) -> int:
        return self._wm.n_marked

    @property
    def label_error_rate(self) -> float:
        return self._wm.label_error_rate

    @property
    def triggers(self) -> list[Trigger]:
        return [Trigger(i, d, t, p, self._x[i]) for i, d, t, p in self._wm.triggers()]

    def trigger_set(self) -> tuple[np.ndarray, np.ndarray]:
        """Marked inputs and their planted labels, ready for :func:`verify_watermark`."""
        ts = self.triggers
        if not ts:
            return np.empty((0,)), np.empty((0,), dtype=np.int64)
        return np.stack([t.x for t in ts]), np.array([t.planted_label for t in ts], dtype=np.int64)
