"""Command line interface.

Every command reads and writes plain NumPy files, so it works with any framework:
the owner exports inputs and probabilities, and the suspect's answers are label arrays
obtained by querying it.
"""

from __future__ import annotations

import argparse
import json
import os
import secrets
import shlex
import sys

import numpy as np

from . import __version__, report
from .fingerprint import idiosyncrasy, shared_errors
from .verify import triggers_needed, verify_watermark
from .watermark import KeyedWatermark

# exit status 0 means the check found the mark; 1 means no conclusion
POSITIVE = {"watermark detected", "fingerprint match"}


def _read_key(path: str) -> bytes:
    with open(path) as f:
        text = f.read().strip()
    try:
        key = bytes.fromhex(text)
    except ValueError:
        raise SystemExit(f"{path}: key file must contain hex") from None
    if len(key) < 16:
        raise SystemExit(f"{path}: key is shorter than 16 bytes")
    return key


def _labels(path: str) -> np.ndarray:
    a = np.load(path)
    return a.argmax(1) if a.ndim == 2 else a.astype(np.int64)


def _lookup(arr: np.ndarray):
    return lambda idx: arr[np.asarray(idx).ravel()]


def _refuse_overwrite(paths, force: bool, inputs=()):
    for p in paths:
        if not p:
            continue
        if any(os.path.exists(i) and os.path.exists(p) and os.path.samefile(p, i) for i in inputs):
            raise SystemExit(f"refusing to overwrite an input file: {p}")
        if os.path.exists(p) and not force:
            raise SystemExit(f"{p} exists; pass --force to overwrite")


def cmd_keygen(a):
    _refuse_overwrite([a.out], a.force)
    fd = os.open(a.out, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(secrets.token_hex(32) + "\n")
    print(f"wrote a 256-bit key to {a.out} (keep it secret)")


def _apply(a, probs_path, inputs_path):
    xs = np.load(inputs_path)
    probs = np.load(probs_path)
    w = KeyedWatermark(_read_key(a.key), rate=a.rate, max_rate=a.max_rate,
                       dominant=a.dominant, mode=a.mode)
    out = np.empty_like(probs, dtype=np.float64)
    for s in range(0, len(xs), a.batch):
        out[s:s + a.batch] = w(xs[s:s + a.batch], probs[s:s + a.batch])
    return w, out


def _save_triggers(w: KeyedWatermark, path: str):
    xs, ys = w.trigger_set()
    true = np.array([t.true_label for t in w.triggers], dtype=np.int64)
    np.savez_compressed(path, x=xs, planted=ys, true=true,
                        digest=np.array([t.digest for t in w.triggers]))


def cmd_mark(a):
    _refuse_overwrite([a.out, a.triggers], a.force, inputs=[a.inputs, a.probs, a.key])
    w, out = _apply(a, a.probs, a.inputs)
    np.save(a.out, out)
    _save_triggers(w, a.triggers)
    print(f"answered {w.n_answered} queries, marked {w.n_marked} "
          f"({w.label_error_rate:.2%} label changes); triggers in {a.triggers}")


def cmd_triggers(a):
    _refuse_overwrite([a.out], a.force, inputs=[a.inputs, a.probs, a.key])
    w, _ = _apply(a, a.probs, a.inputs)
    _save_triggers(w, a.out)
    print(f"rebuilt {len(w.triggers)} triggers from {w.n_answered} logged queries -> {a.out}")


def _command_line():
    return "distill-trace " + " ".join(shlex.quote(x) for x in sys.argv[1:])


def _emit(kind, ev, inputs, a, limits=None):
    rec = report.build(kind, ev.to_dict(), inputs, _command_line(), limits)
    _refuse_overwrite([a.json, a.report], a.force, inputs=list(inputs.values()))
    report.write(rec, a.json, a.report)
    print(f"{kind}: {ev.decision} (p = {ev.p_value:.3g}, strength: {rec['strength']})")
    if not a.json and not a.report:
        print(json.dumps(ev.to_dict(), indent=2, default=float))
    return 0 if ev.decision in POSITIVE else 1


def cmd_verify(a):
    t = np.load(a.triggers)
    planted = t["planted"]
    n = len(planted)
    sus = _labels(a.suspect)
    if len(sus) != n:
        raise SystemExit(f"suspect has {len(sus)} answers for {n} triggers")
    refs = [_labels(r) for r in a.reference]
    for r, path in zip(refs, a.reference):
        if len(r) != n:
            raise SystemExit(f"{path} has {len(r)} answers for {n} triggers")
    idx = np.arange(n)
    ev = verify_watermark(_lookup(sus), idx, planted, a.num_classes,
                          references=[_lookup(r) for r in refs], alpha=a.alpha, null=a.null)
    inputs = {"triggers": a.triggers, "suspect answers": a.suspect}
    inputs.update({f"reference {i + 1}": p for i, p in enumerate(a.reference)})
    return _emit("watermark", ev, inputs, a)


def cmd_fingerprint(a):
    owner = _labels(a.owner)
    n = len(owner)
    sus = _labels(a.suspect)
    if len(sus) != n:
        raise SystemExit("owner and suspect answers differ in length")
    idx = np.arange(n)
    inputs = {"owner answers": a.owner, "suspect answers": a.suspect}
    if a.method == "shared-errors":
        if not a.labels:
            raise SystemExit("--labels is required for shared-errors")
        refs = [_labels(r) for r in a.reference]
        ev = shared_errors(_lookup(owner), _lookup(sus), [_lookup(r) for r in refs],
                           idx, _labels(a.labels), alpha=a.alpha)
        inputs["true labels"] = a.labels
        inputs.update({f"reference {i + 1}": p for i, p in enumerate(a.reference)})
    else:
        if not a.select or not a.reference:
            raise SystemExit("idiosyncrasy needs --select and --reference model answers")
        sel = [_lookup(_labels(p)) for p in a.select]
        cal = [_lookup(_labels(p)) for p in a.reference]
        ev = idiosyncrasy(_lookup(owner), _lookup(sus), sel, cal, idx, alpha=a.alpha)
        inputs.update({f"selection ref {i + 1}": p for i, p in enumerate(a.select)})
        inputs.update({f"calibration ref {i + 1}": p for i, p in enumerate(a.reference)})
    return _emit(f"fingerprint/{a.method}", ev, inputs, a)


def cmd_plan(a):
    n = triggers_needed(a.hit_rate, a.null_rate, a.alpha)
    if n is None:
        print("not reachable within 100000 triggers")
        return 1
    print(f"about {n} triggers for a model that repeats {a.hit_rate:.0%} of them "
          f"(null {a.null_rate:.3f}, alpha {a.alpha})")
    if a.mark_rate:
        print(f"at a mark rate of {a.mark_rate:.1%}, that is about "
              f"{int(np.ceil(n / a.mark_rate))} attacker queries")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="distill-trace", description="Provenance checks for models copied through a prediction API.")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    k = sub.add_parser("keygen", help="create a secret watermark key")
    k.add_argument("--out", required=True)
    k.add_argument("--force", action="store_true")
    k.set_defaults(fn=cmd_keygen)

    def wm_args(q):
        q.add_argument("--key", required=True, help="hex key file from keygen")
        q.add_argument("--inputs", required=True, help=".npy of query inputs, in query order")
        q.add_argument("--probs", required=True, help=".npy of the model's raw probabilities")
        q.add_argument("--rate", type=float, default=0.05)
        q.add_argument("--max-rate", type=float, default=0.10)
        q.add_argument("--dominant", type=float, default=0.9)
        q.add_argument("--mode", choices=["dominant", "swap"], default="dominant")
        q.add_argument("--batch", type=int, default=256)
        q.add_argument("--force", action="store_true")

    m = sub.add_parser("mark", help="watermark a batch of API answers")
    wm_args(m)
    m.add_argument("--out", required=True, help=".npy for the answers to return")
    m.add_argument("--triggers", required=True, help=".npz trigger set to keep")
    m.set_defaults(fn=cmd_mark)

    t = sub.add_parser("triggers", help="rebuild the trigger set from a query log")
    wm_args(t)
    t.add_argument("--out", required=True)
    t.set_defaults(fn=cmd_triggers)

    def out_args(q):
        q.add_argument("--alpha", type=float, default=0.01)
        q.add_argument("--json")
        q.add_argument("--report", help="Markdown evidence report")
        q.add_argument("--force", action="store_true")

    v = sub.add_parser("verify", help="test a suspect for the watermark")
    v.add_argument("--triggers", required=True)
    v.add_argument("--suspect", required=True, help=".npy of the suspect's labels or probabilities on the triggers")
    v.add_argument("--reference", nargs="*", default=[], help="same, for independent models")
    v.add_argument("--num-classes", type=int, required=True)
    v.add_argument("--null", choices=["max", "chance", "reference"], default="max")
    out_args(v)
    v.set_defaults(fn=cmd_verify)

    f = sub.add_parser("fingerprint", help="natural fingerprint check")
    f.add_argument("--method", choices=["idiosyncrasy", "shared-errors"], default="idiosyncrasy")
    f.add_argument("--owner", required=True)
    f.add_argument("--suspect", required=True)
    f.add_argument("--select", nargs="*", default=[], help="references used to pick probes")
    f.add_argument("--reference", nargs="*", default=[], help="references used for the null")
    f.add_argument("--labels", help="true labels (shared-errors only)")
    out_args(f)
    f.set_defaults(fn=cmd_fingerprint)

    pl = sub.add_parser("plan", help="how many triggers are needed")
    pl.add_argument("--hit-rate", type=float, required=True)
    pl.add_argument("--null-rate", type=float, required=True)
    pl.add_argument("--alpha", type=float, default=0.01)
    pl.add_argument("--mark-rate", type=float)
    pl.set_defaults(fn=cmd_plan)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.fn(args) or 0)


if __name__ == "__main__":
    sys.exit(main())
