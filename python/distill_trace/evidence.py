"""Evidence records returned by the checks (the schema is defined in Rust)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field


@dataclass(frozen=True)
class Evidence:
    check: str
    n_probes: int
    matches: int
    rate: float
    rate_ci95: tuple[float, float]
    null_rate: float
    null_source: str
    p_value: float
    alpha: float
    positive: bool
    decision: str
    reference_matches: list[int] = field(default_factory=list)
    reference_rates: list[float] = field(default_factory=list)
    empirical_rank_p: float | None = None
    notes: list[str] = field(default_factory=list)

    @classmethod
    def from_json(cls, text: str) -> Evidence:
        d = json.loads(text)
        d["rate_ci95"] = tuple(d["rate_ci95"])
        return cls(**d)

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict())
