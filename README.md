# distill-trace

Someone queried your model's prediction API and trained their own model on the answers.
You cannot stop that from the outputs alone: any answer good enough for a legitimate user
is also a training label. This project is about the next question. **Can you show
afterwards that a suspect model was distilled from yours, and how sure can you be?**

`distill-trace` is a command-line tool and a Python library (Rust core, PyO3 bindings) for:

- **keyed API watermarks**: answer a small, secret share of queries with a wrong label
  chosen by HMAC-SHA-256, so a distilled copy inherits a signature only you can check;
  the trigger set can be rebuilt later from the query log and the key
- **verification**: an exact binomial test of how often a suspect repeats the planted
  labels, against chance or against reference models you control
- **natural fingerprints**: shared-mistake and idiosyncrasy checks that need no
  preparation, calibrated on reference models (and labelled as screening, not proof)
- **evidence reports**: JSON and Markdown with input hashes, the decision, its strength,
  what the result does *not* show, and the command to reproduce it
- **planning**: how many triggers and attacker queries a check needs
- **a local web page** (`distill-trace serve`): the same checks and reports in a
  browser, with a built-in demo case

It comes with the experiments of the accompanying paper, *Theft You Can't Stop, Theft
You Can Prove: What Distilled Students Inherit From Their Teachers*, run on the
model-distillation benchmark of the course AI Security and Ethics (BIT, Fall 2026).

## What we found

On that benchmark (MNIST, a scikit-learn MLP teacher, 500 queries, a tuned
distillation attack reaching 94% agreement):

- **Natural fingerprints measure similarity, not copying.** Innocent models built the
  same way as the owner's, on other data, shared 60% of the owner's mistakes; real
  copies shared 41%. Agreement is no better: honest models agreed with the teacher
  more than the copies did.
- **The keyed watermark never accused an innocent model** (0 of 3,420 tests) and caught
  the course attack at a 5% marking rate (4/5 copies in dominant mode, 5/5 in swap mode).
- **It survives memorisation, not generalisation.** Without augmentation copies repeat
  95% of planted labels; with stronger augmentation, fewer epochs, or a 10% loss filter
  (drop the answers your first model finds least plausible, train again) they repeat
  none, at no cost in agreement.
- **Swap mode beats shape filters, keyed beats random flips.** A filter for flat-tailed
  answers removes every dominant mark and almost no swapped one. An attacker who asks
  each input three times sees and averages away random flips; keyed marks are the same
  every time.

The paper, the tables and the figures are in `paper/` and `experiments/`.

## Install

From a release: download the `distill-trace` binary for Linux or Windows, or the wheel,
from the [releases page](https://github.com/CrackedOnTiti/distill-trace/releases).

From source (Rust 1.80+, Python 3.10+):

```bash
cargo install --path crates/cli          # the command-line tool
pip install .                            # the Python package (builds the Rust core with maturin)
pip install ".[experiments]"             # plus torch, scikit-learn, matplotlib for the experiments
```

## Command line

```bash
distill-trace keygen --out owner.key                       # 256-bit key, owner-only file
distill-trace mark --key owner.key --inputs x.npy --probs p.npy \
    --out answers.npy --triggers triggers.npz              # watermark a batch of answers
distill-trace triggers --key owner.key --inputs log_x.npy --probs log_p.npy \
    --out triggers.npz                                     # rebuild triggers from a query log
distill-trace verify --triggers triggers.npz --suspect suspect.npy \
    --reference ref1.npy ref2.npy --num-classes 10 \
    --json evidence.json --report evidence.md              # test a suspect
distill-trace fingerprint --owner owner.npy --suspect suspect.npy \
    --select a.npy b.npy --reference c.npy d.npy           # screening without a watermark
distill-trace plan --hit-rate 0.3 --null-rate 0.111 --mark-rate 0.05
```

Inputs and outputs are NumPy `.npy` / `.npz` files. Exit codes: `0` positive result or
success, `1` no conclusion, `2` error. Outputs are never overwritten without `--force`.

Defaults follow the paper: swap mode, a 5% marking rate capped at 10% of answers,
inputs hashed after 8-bit quantisation, and a `max` null (the stricter of chance and the
reference models' 95% upper bound).

## Web page

```bash
distill-trace serve                # opens http://127.0.0.1:8080/ in your browser
distill-trace serve --port 0 --no-open
```

![Verify page with the demo case](docs/web.png)

The same binary serves a page with the four checks (verify, fingerprint, watermark, plan).
Drop in the same `.npy` / `.npz` files the command line takes; each result shows the
decision, the p-value, the match rates against the null and the reference models, what
the result does not show, the input hashes and the command that reproduces it, and offers
the JSON and Markdown evidence files for download. **Demo case** loads the paper's case
study (a stolen copy, an innocent model, six reference models, the owner's query log and
key), so you can see a detection without any files of your own.

There is nothing else to install: no Docker, no Node, no Python. The page, its script
and the demo are built into the binary and load nothing from the internet. The server
listens on 127.0.0.1 only, keeps the files you choose in memory, writes nothing to disk,
and refuses API calls that lack the page's session token or come through another host
name (see `SECURITY.md`). Stop it with Ctrl+C.

The demo uses 500 MNIST digits (Y. LeCun, C. Cortes and C. J. C. Burges, CC BY-SA 3.0)
and a public key: never use that key for real.

## Python

```python
from distill_trace import KeyedWatermark, verify_watermark

wm = KeyedWatermark(key, rate=0.05)          # key: bytes, at least 16
answers = wm(inputs, probs)                  # inside your API handler
xs, planted = wm.trigger_set()

ev = verify_watermark(suspect_predict, xs, planted, num_classes=10,
                      references=[ref_a, ref_b])
print(ev.decision, ev.p_value)
```

`distill_trace.distill` has the attacker side (query collection, distillation with
augmentation, loss filtering), used by the experiments.

## Reproducing the paper

```bash
pip install -e ".[experiments,dev]"
python experiments/check_course.py   # optional: compare with the course's reference code
python experiments/innocents.py      # 25 innocent models (about 10 minutes on 4 cores)
python experiments/grids.py          # E1, E3, E5: 285 attack runs (about 40 minutes)
python experiments/analysis.py       # tables, figures, results/summary.md
python experiments/case_study.py     # the CLI end to end on one copy and one innocent model
cd paper && latexmk -pdf main.tex
```

MNIST is downloaded once and checked against its SHA-256. The course's reference code is
not part of this repository; `check_course.py` uses it only if you point it at a copy.

## Governance

`docs/GRC.md` maps the controls onto MITRE ATLAS (AML.T0024.002), OWASP ML05:2023,
the NIST AI RMF and its generative AI profile, ISO/IEC 42001 and the EU AI Act, and has a
risk register and a control list an auditor can test. Read its last section before
using a result outside your team.

## Limits

The benchmark is small and the attacker in our experiments is not adaptive beyond the
countermeasures we tried. A positive test shows a model was trained on your API's
answers; it does not show who did it or under which agreement. A negative test does not
show innocence. Marking answers means some legitimate users get wrong answers: disclose
it, and do not use it where a wrong answer can cause harm.

## Licence

MIT, see `LICENSE`. Security issues: see `SECURITY.md`.
