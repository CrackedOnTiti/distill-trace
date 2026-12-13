"""Evidence reports: the result of a check, written so someone else can audit it.

A p-value on its own is not evidence anyone can act on. The report records what was
tested, on which files (by SHA-256), under which null hypothesis, what was found,
what the result does not show, and how to reproduce it.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import uuid
from pathlib import Path

from . import __version__

STANDARD_LIMITS = [
    "The test shows the suspect behaves like a model trained on this API's answers. "
    "It does not show who trained it, when, or under which agreement.",
    "Reference models stand in for innocent models. If they are weaker or different "
    "from realistic independent models, the null rate may be too low.",
    "The suspect was queried as a black box; a suspect that recognises the probe "
    "inputs could answer differently.",
]


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def strength(p: float) -> str:
    """Plain-language strength for a p-value. Wording is deliberately cautious."""
    if p < 1e-9:
        return "very strong"
    if p < 1e-4:
        return "strong"
    if p < 1e-2:
        return "moderate"
    if p < 5e-2:
        return "weak"
    return "none"


def build(kind: str, evidence: dict, inputs: dict[str, str], command: str,
          extra_limits: list[str] | None = None) -> dict:
    """Assemble the report record. ``inputs`` maps a role to a file path."""
    return {
        "report_id": str(uuid.uuid4()),
        "generated_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "tool": f"distill-trace {__version__}",
        "check": kind,
        "inputs": {role: {"path": str(p), "sha256": sha256_file(p)} for role, p in inputs.items()},
        "evidence": evidence,
        "strength": strength(float(evidence["p_value"])),
        "limitations": [*(extra_limits or []), *STANDARD_LIMITS],
        "reproduce": command,
    }


def _fmt_p(p: float) -> str:
    return f"{p:.3g}" if p >= 1e-300 else "< 1e-300"


def to_markdown(rec: dict) -> str:
    ev = rec["evidence"]
    lines = [
        f"# Provenance evidence: {rec['check']}",
        "",
        f"- Report: `{rec['report_id']}`",
        f"- Generated: {rec['generated_utc']} with {rec['tool']}",
        "",
        "## Question",
        "",
        "Does the suspect model reproduce behaviour that an independently trained model "
        "would rarely show, at a rate that is unlikely under the null hypothesis below?",
        "",
        "## Inputs",
        "",
        "| Role | File | SHA-256 |",
        "|---|---|---|",
    ]
    lines += [f"| {r} | `{v['path']}` | `{v['sha256'][:16]}…` |" for r, v in rec["inputs"].items()]
    n = ev.get("n_triggers", ev.get("n_probes"))
    k = ev.get("hits", ev.get("suspect_matches"))
    rate = ev.get("hit_rate", ev.get("suspect_rate"))
    lo, hi = ev.get("hit_rate_ci95", ev.get("suspect_rate_ci95"))
    lines += [
        "",
        "## Result",
        "",
        "| | |",
        "|---|---|",
        f"| Probes | {n} |",
        f"| Suspect matches | {k} ({rate:.1%}, 95% CI {lo:.1%} to {hi:.1%}) |",
        f"| Null rate | {ev['null_rate']:.4f} ({ev.get('null_source', 'pooled reference upper bound')}) |",
        f"| p-value (one-sided exact binomial) | {_fmt_p(ev['p_value'])} |",
        f"| Threshold | {ev['alpha']} |",
        f"| Decision | **{ev['decision']}** |",
        f"| Strength | {rec['strength']} |",
    ]
    if ev.get("reference_rates"):
        rr = ", ".join(f"{r:.1%}" for r in ev["reference_rates"])
        lines.append(f"| Reference model rates | {rr} |")
    if ev.get("reference_hits"):
        lines.append(f"| Reference model hits | {', '.join(map(str, ev['reference_hits']))} |")
    if ev.get("notes"):
        lines += ["", "## Notes", ""] + [f"- {x}" for x in ev["notes"]]
    lines += ["", "## What this does not show", ""] + [f"- {x}" for x in rec["limitations"]]
    lines += ["", "## Reproduce", "", "```", rec["reproduce"], "```", ""]
    return "\n".join(lines)


def write(rec: dict, json_path: str | None = None, md_path: str | None = None) -> None:
    if json_path:
        Path(json_path).write_text(json.dumps(rec, indent=2, default=float) + "\n")
    if md_path:
        Path(md_path).write_text(to_markdown(rec))
