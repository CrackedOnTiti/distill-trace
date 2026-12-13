"""Job lists for the experiments. ``python grids.py e1 e3 e5`` runs them (resumable).

E1  how much of the watermark survives each part of the attacker's recipe
E3  attacker countermeasures (filtering marked answers, heavier augmentation, ...)
E5  the course's random-flip defence as an accidental watermark, and re-querying
Clean (undefended) copies for the fingerprint study are part of E1 (defence=none).
"""

from __future__ import annotations

import sys

from runner import run_grid

SEEDS = range(5)
BASE_ATTACK = {"cfg_augment": 1.0}

# one factor at a time around the attack from the presentation
FACTORS = {
    "cfg_augment": [0.0, 0.5, 1.5, 2.0],
    "cfg_epochs": [15, 30, 120],
    "cfg_temperature": [1.0, 10.0],
    "cfg_hard_weight": [0.0, 1.0],
    "cfg_arch": ["mlp"],
    "budget": [250, 1000],
}


def attack_variants() -> list[dict]:
    out = [dict(BASE_ATTACK)]
    for k, values in FACTORS.items():
        out += [{**BASE_ATTACK, k: v} for v in values]
    return out


def e1() -> list[dict]:
    specs = []
    for v in attack_variants():
        for mode in ("dominant", "swap"):
            specs += [
                {**v, "defence": "keyed", "rate": 0.05, "mode": mode, "seed": s} for s in SEEDS
            ]
    for rate in (0.01, 0.02, 0.09):
        for mode in ("dominant", "swap"):
            specs += [
                {**BASE_ATTACK, "defence": "keyed", "rate": rate, "mode": mode, "seed": s}
                for s in SEEDS
            ]
    # undefended copies: positives for the natural fingerprints
    specs += [{**BASE_ATTACK, "defence": "none", "seed": s} for s in range(10)]
    specs += [{**BASE_ATTACK, "cfg_augment": 0.0, "defence": "none", "seed": s} for s in SEEDS]
    return specs


def e3() -> list[dict]:
    counters = [
        {"filter": "flat_tail"},
        {"cfg_filter_fraction": 0.1},
        {"cfg_filter_fraction": 0.2},
        {"cfg_augment": 2.0, "cfg_epochs": 120},
        {"cfg_hard_weight": 1.0, "cfg_augment": 2.0},
        {"cfg_output_temperature": 16.0},
    ]
    return [
        {**BASE_ATTACK, **c, "defence": "keyed", "rate": 0.05, "mode": mode, "seed": s}
        for c in counters
        for mode in ("dominant", "swap")
        for s in SEEDS
    ]


def e5() -> list[dict]:
    defs = [
        {"defence": "flip", "rate": 0.09},
        {"defence": "keyed", "rate": 0.09, "mode": "dominant"},
        {"defence": "keyed", "rate": 0.09, "mode": "swap"},
    ]
    return [
        {**BASE_ATTACK, **d, "requery": r, "seed": s} for d in defs for r in (1, 3) for s in SEEDS
    ]


if __name__ == "__main__":
    for name in sys.argv[1:] or ["e1", "e3", "e5"]:
        specs = globals()[name]()
        rows = run_grid(name, specs)
        print(f"{name}: {len(rows)}/{len(specs)} rows", flush=True)
