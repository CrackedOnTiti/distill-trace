"""Paired E2 controls and E5 response replay. No oracle labels enter the attack."""

from dataclasses import replace

import numpy as np

import bench
import common
from distill_trace import verify_watermark
from runner import RESULTS, write_csv


def replay(b, seed):
    idx = np.random.default_rng(seed).choice(len(b["pool_x"]), 166, replace=False)
    x = b["pool_x"][idx]
    p = bench.teacher_proba(x)
    for mode in ("dominant", "swap"):
        for cap in (0.108, 1.0):
            wm = common.keyed(seed, 0.09, mode, cap)
            answers = np.stack([wm(x, p).argmax(1) for _ in range(3)])
            yield {
                "seed": seed,
                "mode": mode,
                "max_rate": cap,
                "inputs": len(x),
                "changed": wm.n_marked,
                "inconsistent": int((answers != answers[0]).any(0).sum()),
            }


def matched(b, seed):
    idx = np.random.default_rng(seed).choice(len(b["pool_x"]), 500, replace=False)
    x = b["pool_x"][idx]
    other = common.innocent_mlp(seed, seed=100 + seed)
    wm = common.keyed(1000 + seed, mode="swap")
    marked = wm(x, bench.teacher_proba(x))
    probes, planted = wm.trigger_set()
    for source, p in [
        ("truth", np.eye(10)[b["pool_y"][idx]]),
        ("unrelated", bench.mlp_proba(other, x)),
        ("marked", marked),
    ]:
        model = common.distill(x, p, replace(common.BASE, seed=seed, augment=1.0))
        ev = verify_watermark(
            lambda xs, model=model: common.labels_of(model, xs), probes, planted, 10, null="chance"
        )
        print(seed, source, ev.matches, flush=True)
        yield {
            "seed": seed,
            "source": source,
            "agreement": common.agreement(model),
            "triggers": len(planted),
            "matches": ev.matches,
            "p_value": ev.p_value,
            "positive": ev.positive,
        }


if __name__ == "__main__":
    b = bench.load()
    for name, study in [("e5_replay", replay), ("e2_matched", matched)]:
        write_csv(RESULTS / f"{name}.csv", [row for seed in range(5) for row in study(b, seed)])
