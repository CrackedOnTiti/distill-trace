"""Run attack jobs in parallel and keep what the analyses need.

Each job steals a copy of the teacher through the API (with or without a defence) and
saves, in ``runs/<exp>/<key>.npz``: the pool indices in query order, the label the API
planted on each query (-1 if the answer kept the teacher's label) and the copy's labels on
the query pool and on the hidden test set. Everything statistical is computed afterwards
from these files, so analyses can change without retraining.
"""

from __future__ import annotations

import csv
import json
import multiprocessing as mp
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

import bench
import common
from distill_trace.distill import collect, distill

ROOT = Path(__file__).resolve().parent
RUNS = ROOT.parent / "runs"
RESULTS = ROOT / "results"


def job_key(spec: dict) -> str:
    return "_".join(f"{k}={spec[k]}" for k in sorted(spec))


def make_defence(spec: dict):
    kind = spec.get("defence", "none")
    if kind == "none":
        return None
    if kind == "keyed":
        return common.keyed(
            spec["seed"],
            rate=spec["rate"],
            mode=spec.get("mode", "dominant"),
            max_rate=max(0.10, spec["rate"] * 1.2),
        )
    if kind == "flip":
        return common.RandomFlip(rate=spec["rate"], seed=spec["seed"])
    raise ValueError(kind)


def flat_tail(probs: np.ndarray) -> np.ndarray:
    """True where every class but the top one has the same probability (a dominant mark)."""
    rest = np.sort(probs, axis=1)[:, :-1]
    return (rest.max(1) - rest.min(1)) < 1e-9


def run(spec: dict) -> dict:
    b = bench.load()
    cfg_over = {k[4:]: v for k, v in spec.items() if k.startswith("cfg_")}
    cfg = replace(common.BASE, seed=spec["seed"], **cfg_over)
    defence = make_defence(spec)
    api = common.make_api(defence)
    budget = spec.get("budget", bench.BUDGET)
    requery = spec.get("requery", 1)
    t0 = time.time()

    if requery == 1:
        idx, xs, probs = collect(api, b["pool_x"], budget, seed=spec["seed"])
        q_idx, answers = idx, probs
    else:
        # same budget, spent on budget // requery distinct inputs asked requery times each
        uniq = np.random.default_rng(spec["seed"]).choice(
            len(b["pool_x"]), size=budget // requery, replace=False
        )
        q_idx = np.tile(uniq, requery)
        answers = np.concatenate(
            [api(b["pool_x"][q_idx[s : s + 256]]) for s in range(0, len(q_idx), 256)]
        )
        idx = uniq
        xs = b["pool_x"][uniq]
        probs = answers.reshape(requery, len(uniq), -1).mean(0)

    clean_top = bench.teacher_proba(b["pool_x"][q_idx]).argmax(1)
    got_top = answers.argmax(1)
    planted = np.where(got_top != clean_top, got_top, -1)

    train_x, train_p = xs, probs
    dropped_marks = dropped = 0
    if spec.get("filter") == "flat_tail":
        keep = ~flat_tail(probs)
        if requery == 1:
            dropped_marks = int(((planted >= 0) & ~keep).sum())
        dropped = int((~keep).sum())
        train_x, train_p = xs[keep], probs[keep]

    model = distill(train_x, train_p, cfg)
    pool_lab = common.labels_of(model, b["pool_x"])
    test_lab = common.labels_of(model, b["test_x"])
    teacher_test = bench.teacher_proba(b["test_x"]).argmax(1)

    key = job_key(spec)
    out = RUNS / spec["exp"]
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out / f"{key}.npz", idx=q_idx, planted=planted, pool_labels=pool_lab, test_labels=test_lab
    )
    return {
        **spec,
        "key": key,
        "agreement": float((test_lab == teacher_test).mean()),
        "accuracy": float((test_lab == b["test_y"]).mean()),
        "n_queries": len(q_idx),
        "n_marked": int((planted >= 0).sum()),
        "dropped": dropped,
        "dropped_marks": dropped_marks,
        "seconds": round(time.time() - t0, 1),
    }


def _safe(spec):
    try:
        return run(spec)
    except Exception as e:  # noqa: BLE001  (keep the grid going, report at the end)
        return {**spec, "key": job_key(spec), "error": repr(e)}


def run_grid(exp: str, specs: list[dict]) -> list[dict]:
    """Resume only when both the summary and the local predictions exist."""
    RESULTS.mkdir(exist_ok=True)
    log = RESULTS / f"{exp}.jsonl"
    done = {}
    if log.exists():
        for line in log.read_text().splitlines():
            r = json.loads(line)
            if "error" not in r and (RUNS / exp / f"{r['key']}.npz").is_file():
                done[r["key"]] = r
    todo = [dict(s, exp=exp) for s in specs if job_key(dict(s, exp=exp)) not in done]
    print(f"{exp}: {len(done)} done, {len(todo)} to run on {common.workers()} workers", flush=True)
    with mp.get_context("spawn").Pool(common.workers()) as pool, log.open("a") as f:
        for i, row in enumerate(pool.imap_unordered(_safe, todo), 1):
            f.write(json.dumps(row) + "\n")
            f.flush()
            if "error" in row:
                print("  error:", row["key"], row["error"], file=sys.stderr, flush=True)
            else:
                done[row["key"]] = row
            if i % 10 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)}", flush=True)
    rows = [done[job_key(dict(s, exp=exp))] for s in specs if job_key(dict(s, exp=exp)) in done]
    write_csv(RESULTS / f"{exp}.csv", rows)
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    cols = []
    for r in rows:
        cols += [c for c in r if c not in cols]
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def load_run(exp: str, key: str) -> dict:
    with np.load(RUNS / exp / f"{key}.npz") as z:
        return {k: z[k] for k in z.files}
