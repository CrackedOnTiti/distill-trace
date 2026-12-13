"""Evidence reports (Rust implementation, same output as the CLI)."""

from __future__ import annotations

import json
from pathlib import Path

from . import _core
from .evidence import Evidence


def build(
    evidence: Evidence,
    inputs: dict[str, str | Path],
    command: str,
    extra_limits: list[str] | None = None,
) -> dict:
    """Report record: input hashes, evidence, strength, limits, reproduce line."""
    pairs = [(role, str(p)) for role, p in inputs.items()]
    return json.loads(_core.build_report(evidence.to_json(), pairs, command, extra_limits or []))


def to_markdown(record: dict) -> str:
    return _core.report_markdown(json.dumps(record))


def write(
    record: dict, json_path: str | Path | None = None, md_path: str | Path | None = None
) -> None:
    if json_path:
        Path(json_path).write_text(json.dumps(record, indent=2) + "\n")
    if md_path:
        Path(md_path).write_text(to_markdown(record))
