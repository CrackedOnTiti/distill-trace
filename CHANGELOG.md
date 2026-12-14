# Changelog

## 1.1.0 (2026-12-15)

- `distill-trace serve`: the checks in a local web page (verify, fingerprint, watermark,
  plan), with the same evidence reports as the command line, a match-rate chart, the
  reproduce command for every result, and the paper's case study built in as a demo.
  Loopback only, files kept in memory, session token and Host checks on every API call
- `.npy` files that are too short now fail with "not a .npy file"
- Release workflow: notes come from the tag message without a checkout

## 1.0.0 (2026-12-13)

First release, submitted with the course paper.

- Keyed label watermark for prediction APIs: HMAC-SHA-256 selection over a quantised
  input digest, dominant and swap modes (swap by default), a cap on the share of
  marked answers, trigger sets rebuilt from a query log and the key alone
- Verification with an exact binomial test against chance, reference models, or the
  stricter of the two, with Clopper-Pearson intervals and a trigger planner
- Natural fingerprints (shared errors, idiosyncrasy) calibrated on reference models;
  their reports warn that a match measures similarity, not copying
- Evidence reports in JSON and Markdown with input hashes, strength, limits and a
  reproduce command
- `distill-trace` command line (keygen, mark, triggers, verify, fingerprint, plan) for
  Linux and Windows, Python package with the same core through PyO3
- Attacker simulation and the paper's experiments (E1 to E5) on a reimplementation of
  the course's MNIST distillation benchmark
- Governance notes: framework mapping, controls and risk register (`docs/GRC.md`)
