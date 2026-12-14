<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/logo-dark.svg">
  <img src="docs/img/logo-light.svg" width="88" height="88" alt="">
</picture>

# distill-trace

**Theft you can't stop, theft you can prove.**<br>
Keyed watermarks, fingerprints and evidence reports for models copied through their prediction API.

[![CI](https://github.com/CrackedOnTiti/distill-trace/actions/workflows/ci.yml/badge.svg)](https://github.com/CrackedOnTiti/distill-trace/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/CrackedOnTiti/distill-trace?color=257de0)](https://github.com/CrackedOnTiti/distill-trace/releases/latest)
[![Licence: MIT](https://img.shields.io/badge/licence-MIT-257de0)](LICENSE)
![Rust 1.80+](https://img.shields.io/badge/rust-1.80%2B-555)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-555)

[Quick start](#quick-start) · [How it works](#how-it-works) · [Results](#what-we-found) · [Command line](#command-line) · [Web page](#web-page) · [Python](#python) · [Reproduce](#reproducing-the-paper) · [Governance](#governance)

</div>

---

Someone queried your model's prediction API and trained their own model on the answers.
You cannot stop that from the outputs alone: any answer good enough for a legitimate user
is also a training label. This project is about the next question. **Can you show
afterwards that a suspect model was distilled from yours, and how sure can you be?**

<table>
<tr>
<td width="50%" valign="top">

**Keyed API watermarks**<br>
A small, secret share of answers carries a wrong label chosen by HMAC-SHA-256. A
distilled copy inherits the signature, only the key holder can check it, and the
trigger set can be rebuilt later from the query log.

</td>
<td width="50%" valign="top">

**Verification with a p-value**<br>
An exact binomial test of how often a suspect repeats the planted labels, against chance
or against reference models you control.

</td>
</tr>
<tr>
<td valign="top">

**Natural fingerprints**<br>
Shared-mistake and idiosyncrasy checks that need no preparation, calibrated on reference
models, and labelled as screening, not proof.

</td>
<td valign="top">

**Evidence reports**<br>
JSON and Markdown with input hashes, the decision, its strength, what the result does
*not* show, and the command that reproduces it.

</td>
</tr>
<tr>
<td valign="top">

**Planning**<br>
How many triggers, and how many attacker queries, a check needs before you rely on it.

</td>
<td valign="top">

**A local web page**<br>
`distill-trace serve`: the same checks and reports in a browser, with a built-in demo
case. No Docker, no Node, no Python.

</td>
</tr>
</table>

It comes with the experiments of the accompanying paper, *Theft You Can't Stop, Theft
You Can Prove: What Distilled Students Inherit From Their Teachers*, run on the
model-distillation benchmark of the course AI Security and Ethics (BIT, Fall 2026).

## Quick start

One binary, nothing to set up. On Linux:

```bash
curl -LO https://github.com/CrackedOnTiti/distill-trace/releases/latest/download/distill-trace-linux-x86_64
chmod +x distill-trace-linux-x86_64
./distill-trace-linux-x86_64 serve
```

On Windows, download `distill-trace-windows-x86_64.exe` from the
[latest release](https://github.com/CrackedOnTiti/distill-trace/releases/latest) and run
`distill-trace-windows-x86_64.exe serve`. The page opens in your browser: next to
**Demo case**, click **Stolen copy**.

<p align="center">
  <img src="docs/web.png" width="860" alt="The verify page on the demo case: the stolen copy is detected at p = 5.37×10⁻⁶">
</p>

## How it works

```mermaid
flowchart LR
    K[(Owner key)]:::key --> A[Your API]
    Q[Queries] --> A
    A -- "answers, about 5% marked" --> L[(Query log)]
    A -- answers --> S[Attacker trains<br>a copy]
    S --> M[Suspect model]
    L --> T[Rebuild triggers]
    K --> T
    T --> V{Verify}
    M --> V
    R[Reference models] --> V
    V --> E[Evidence report<br>JSON + Markdown]
    classDef key fill:#257de0,color:#fff,stroke:#257de0
```

1. **Mark.** For each query, the key and a hash of the input decide whether the answer is
   marked and which wrong label it gets. The same input always gets the same answer, so
   asking again reveals nothing.
2. **Rebuild.** Later, the key and the query log give back the exact trigger set: there is
   no state to keep besides the log you already have.
3. **Verify.** Ask the suspect for its labels on the triggers. A copy repeats planted
   labels far more often than chance or your own reference models do; the test says how
   unlikely that would be for an innocent model.

## What we found

On that benchmark: MNIST, a scikit-learn MLP teacher, 500 queries, and a tuned
distillation attack reaching 94% agreement. The figures are built from
`experiments/results` by `experiments/readme_figures.py`.

### 1. A copy inherits the watermark when it memorises

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/inheritance-dark.png">
  <img src="docs/img/inheritance-light.png" alt="Share of planted labels repeated by copies trained with 15 recipes. Copies trained without augmentation repeat about 95%; the course attack repeats about 40% and is caught in 4 of 5 runs in dominant mode and 5 of 5 in swap mode; strong augmentation or fewer epochs bring copies down to chance.">
</picture>

The keyed watermark caught the course attack at a 5% marking rate (4/5 copies in dominant
mode, 5/5 in swap mode). **It survives memorisation, not generalisation:** without
augmentation copies repeat 95% of planted labels; with stronger augmentation or fewer
epochs they repeat about as many as an independent model would by chance.

### 2. Look-alikes fool fingerprints, not the keyed watermark

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/false-accusations-dark.png">
  <img src="docs/img/false-accusations-light.png" alt="Left: innocent models built like the owner's share 60% of its mistakes, real copies 41%. Right: all 180 copies and the innocent panel on the keyed watermark; 0 false accusations in 3,420 tests.">
</picture>

**Natural fingerprints measure similarity, not copying.** Innocent models built the same
way as the owner's, on other data, shared 60% of the owner's mistakes; real copies shared
41%. Agreement is no better: honest models agreed with the teacher more than the copies
did. **The keyed watermark never accused an innocent model** (0 of 3,420 tests).

### 3. What an informed attacker can do

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/countermeasures-dark.png">
  <img src="docs/img/countermeasures-light.png" alt="Left: a flat-tail filter removes every dominant mark but few swapped ones; a 10% or 20% loss filter removes both. Right: asking each input three times averages away random flips but not keyed marks.">
</picture>

**Swap mode beats shape filters, keyed beats random flips.** A filter for flat-tailed
answers removes every dominant mark and almost no swapped one. An attacker who asks each
input three times sees and averages away random flips; keyed marks are the same every
time. A 10% loss filter (drop the answers your first model finds least plausible, train
again) removes both modes at no cost in agreement: the watermark is evidence against
careless copies, not a lock.

### 4. How many triggers a verdict needs

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/plan-dark.png">
  <img src="docs/img/plan-light.png" alt="Triggers needed for p below 0.01 as a function of the share of planted labels a copy repeats, for nulls of 11.1% and 15%. Memorising copies need fewer than 10 triggers; a copy repeating 30% needs 27.">
</picture>

`distill-trace plan` answers this before you rely on a check. A copy that repeats 30% of
the planted labels needs about 27 triggers at the chance null, about 540 queries at a 5%
marking rate, which is close to the 500 the course gives the attacker. At the course
attack's 38 to 44%, 12 to 24 triggers are enough depending on the null.

The paper, the tables and the full figures are in `paper/` and `experiments/`.

## Install

From a release: the `distill-trace` binary for Linux or Windows, or the wheel, from the
[releases page](https://github.com/CrackedOnTiti/distill-trace/releases). Each release
comes with a `SHA256SUMS` file.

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

Inputs and outputs are NumPy `.npy` / `.npz` files, and outputs are never overwritten
without `--force`.

| Exit code | Meaning |
|:---:|---|
| `0` | positive result, or success |
| `1` | no conclusion |
| `2` | error |

Defaults follow the paper: swap mode, a 5% marking rate capped at 10% of answers, inputs
hashed after 8-bit quantisation, and a `max` null (the stricter of chance and the
reference models' 95% upper bound).

## Web page

```bash
distill-trace serve                # opens http://127.0.0.1:8080/ in your browser
distill-trace serve --port 0 --no-open
```

The same binary serves a page with the four checks (verify, fingerprint, watermark, plan).
Drop in the same `.npy` / `.npz` files the command line takes; each result shows the
decision, the p-value, the match rates against the null and the reference models, what
the result does not show, the input hashes and the command that reproduces it, and offers
the JSON and Markdown evidence files for download. **Demo case** loads the paper's case
study (a stolen copy, an innocent model, six reference models, the owner's query log and
key), so you can see a detection without any files of your own.

> [!NOTE]
> Nothing else to install, and nothing leaves the machine. The page, its script and the
> demo are built into the binary and load nothing from the internet. The server listens
> on 127.0.0.1 only, keeps the files you choose in memory, writes nothing to disk, and
> refuses API calls that lack the page's session token or come through another host name
> (see `SECURITY.md`). Stop it with Ctrl+C.

> [!WARNING]
> The demo uses 500 MNIST digits (Y. LeCun, C. Cortes and C. J. C. Burges, CC BY-SA 3.0)
> and a public key: never use that key for real.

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
python experiments/check_course.py    # optional: compare with the course's reference code
python experiments/innocents.py       # 25 innocent models (about 10 minutes on 4 cores)
python experiments/grids.py           # E1, E3, E5: 285 attack runs (about 40 minutes)
python experiments/analysis.py        # tables, figures, results/summary.md
python experiments/case_study.py      # the CLI end to end on one copy and one innocent model
python experiments/readme_figures.py  # the figures in this README, light and dark
cd paper && latexmk -pdf main.tex
```

MNIST is downloaded once and checked against its SHA-256. The course's reference code is
not part of this repository; `check_course.py` uses it only if you point it at a copy.

## Governance

[`docs/GRC.md`](docs/GRC.md) maps the controls onto the frameworks an auditor will ask
about, with a risk register and a control list they can test:

| Framework | What it covers here |
|---|---|
| MITRE ATLAS | AML.T0024.002, Extract AI Model |
| OWASP ML Security Top 10 (2023) | ML05:2023, Model Theft |
| NIST AI RMF 1.0 and AI 600-1 | map, measure, manage; model exfiltration in the generative AI profile |
| ISO/IEC 42001:2023 | risk treatment, operation and performance evaluation of the AI management system |
| EU AI Act, Reg. (EU) 2024/1689 | Art. 15(5), resilience against confidentiality attacks (our reading) |

Read its last section before using a result outside your team.

## Limits

The benchmark is small and the attacker in our experiments is not adaptive beyond the
countermeasures we tried. A positive test shows a model was trained on your API's
answers; it does not show who did it or under which agreement. A negative test does not
show innocence. Marking answers means some legitimate users get wrong answers: disclose
it, and do not use it where a wrong answer can cause harm.

## Licence

MIT, see [`LICENSE`](LICENSE). Security issues: see [`SECURITY.md`](SECURITY.md).
