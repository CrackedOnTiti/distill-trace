"""End-to-end use of the command-line tool on the course benchmark.

Takes one stolen copy from E1 (base recipe, swap mode, 5%) and one innocent model, and
does what an owner would do with the CLI: rebuild the trigger set from the query log and
the key, ask the suspects for labels on the trigger inputs, verify against the reference
panel and write evidence reports. Needs the E1 runs and the innocents; writes case/.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

import bench
import common
import innocents
from runner import job_key, load_run

OUT = Path(__file__).resolve().parent / "case"
CLI = shutil.which("distill-trace") or "distill-trace"


def cli(*args: str) -> int:
    print("$ distill-trace", " ".join(a if "/" not in a else Path(a).name for a in args))
    res = subprocess.run([CLI, *args], capture_output=True, text=True, check=False)
    print(res.stdout + res.stderr, end="")
    return res.returncode


def main() -> int:
    OUT.mkdir(exist_ok=True)
    b = bench.load()
    seed = 0
    spec = {
        "cfg_augment": 1.0,
        "defence": "keyed",
        "rate": 0.05,
        "mode": "swap",
        "seed": seed,
        "exp": "e1",
    }
    run = load_run("e1", job_key(spec))

    # what the owner kept: the query log (inputs in order, raw answers) and the key
    idx = run["idx"]
    np.save(OUT / "log_x.npy", b["pool_x"][idx].astype(np.float64))
    np.save(OUT / "log_p.npy", bench.teacher_proba(b["pool_x"][idx]))
    (OUT / "owner.key").write_text(common.key_for(seed).hex() + "\n")

    rc = cli(
        "triggers",
        "--key",
        str(OUT / "owner.key"),
        "--inputs",
        str(OUT / "log_x.npy"),
        "--probs",
        str(OUT / "log_p.npy"),
        "--rate",
        "0.05",
        "--mode",
        "swap",
        "--out",
        str(OUT / "triggers.npz"),
        "--force",
    )
    if rc != 0:
        return rc
    with np.load(OUT / "triggers.npz") as z:
        trig_idx = idx[z["index"]]

    # the suspects answer on the trigger inputs (labels saved by the experiment run)
    inn = innocents.load()
    np.save(OUT / "suspect_copy.npy", run["pool_labels"][trig_idx])
    np.save(OUT / "suspect_innocent.npy", inn["mlp4"]["pool"][trig_idx])
    refs = []
    for n in innocents.PANEL:
        np.save(OUT / f"ref_{n}.npy", inn[n]["pool"][trig_idx])
        refs.append(str(OUT / f"ref_{n}.npy"))

    codes = {}
    for who in ("copy", "innocent"):
        codes[who] = cli(
            "verify",
            "--triggers",
            str(OUT / "triggers.npz"),
            "--suspect",
            str(OUT / f"suspect_{who}.npy"),
            "--reference",
            *refs,
            "--num-classes",
            "10",
            "--json",
            str(OUT / f"evidence_{who}.json"),
            "--report",
            str(OUT / f"evidence_{who}.md"),
            "--force",
        )
    print("exit codes:", codes)
    return 0 if codes == {"copy": 0, "innocent": 1} else 1


if __name__ == "__main__":
    sys.exit(main())
