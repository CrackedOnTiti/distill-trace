# Governance, risk and compliance notes

This page is for the people who have to decide what to do about model theft through an
API, not only for the people who build the checks. It says which risk this tool addresses,
which controls it supports, what evidence it produces and what that evidence does not
establish.

## The risk in one paragraph

A paying or free user sends inputs to a prediction API, keeps the answers and trains a
model of their own on them (distillation, also called model extraction or model stealing).
Output perturbation can increase training cost while reducing service quality.
Account limits can slow collection. Here the objective is to detect possible
exposure and preserve records for an independent investigation.

## Framework mapping

The references were checked against the publishers' pages in December 2026. Control and
clause names are quoted loosely; read the source before citing them in an audit.

| Framework | Where model theft sits | What distill-trace supports |
|---|---|---|
| MITRE ATLAS | AML.T0024 *Exfiltration via AI Inference API*, sub-technique AML.T0024.002 *Extract AI Model*; related mitigations *Restrict Number of AI Model Queries* (AML.M0004) and *AI Telemetry Logging* (AML.M0024) | Detection after the fact; the query log the watermark needs is the telemetry AML.M0024 asks for |
| OWASP ML Security Top 10 (2023) | ML05:2023 *Model Theft*; the prevention list includes watermarking and monitoring model use | Keyed watermark, verification, evidence report |
| NIST AI RMF 1.0 (AI 100-1) | MAP (identify the API as an exposure), MEASURE (test controls), MANAGE (respond); security and resilience is one of the trustworthiness characteristics | MEASURE: observed detections and false positives in the tested panel, reproducible from the repository |
| NIST AI 600-1 (GenAI profile, 2024) | Information security risks of generative AI, including model exfiltration | Same, for score-returning APIs; the method itself is not specific to text generation |
| ISO/IEC 42001:2023 | Clause 6.1 (actions to address risks), clause 8 (operation), clause 9 (performance evaluation) of the AI management system | A documented control with an owner, a key-management procedure and a measurable test |
| EU AI Act, Reg. (EU) 2024/1689 | Art. 15(5): high-risk systems shall be resilient against attempts by unauthorised third parties to alter their use or outputs, and the technical solutions shall address, among others, *confidentiality attacks* | Model extraction is not named in Art. 15; treating it as a confidentiality attack is this project's reading, not the regulation's wording |

## Controls

| ID | Control | Owner | Evidence | Tested by |
|---|---|---|---|---|
| C1 | Answers from the prediction API go through the keyed watermark (rate 1 to 5%, swap mode) | ML platform | Service config, `n_marked / n_answered` metric | `tests/`, E1, E5 |
| C2 | The watermark key is generated with `distill-trace keygen`, stored in the secrets manager, never in code or logs, rotated yearly; old keys kept for verification | Security | Key inventory, access log | Manual review |
| C3 | Keep the replay records below under an approved retention policy | ML platform + Legal | Retention policy, log samples | `distill-trace triggers` rebuilds the trigger set from the log |
| C4 | Each verification is run against a reference panel of independently trained models the organisation controls, with the null set to `max` | ML security | Evidence report (JSON + Markdown) with input hashes | E2 |
| C5 | A positive result is reviewed by a second person, who re-runs the reproduce command from the report before anything leaves the organisation | ML security + Legal | Signed review note | Process |
| C6 | Rate limits and account checks on the API (they slow single accounts; they do not stop distributed collection) | ML platform | API gateway config | Out of scope here |

## Risk register (extract)

Likelihood and impact on a 1 to 5 scale; the residual column assumes C1 to C5 are in place.

| Risk | L | I | Inherent | Treatment | Residual |
|---|---|---|---|---|---|
| R1 Competitor distils a copy through the API and ships it | 4 | 4 | 16 | Accept that it can happen; detect with C1, C3, C4 | 12 (detectable, not prevented) |
| R2 We accuse an innocent model (false positive) | 2 | 5 | 10 | C4 reference panel and `max` null, C5 second review; never rely on agreement or shared mistakes alone | 4 |
| R3 Watermark key leaks, attacker removes or forges marks | 2 | 4 | 8 | C2; rotation; the key reveals which answers were marked, so a leak voids those triggers | 4 |
| R4 Marked answers hurt legitimate users | 3 | 2 | 6 | Low rate, `max_rate` cap, swap mode keeps the distribution shape; quality measured in E5 | 3 |
| R5 Attacker filters or washes out marks (augmentation, loss filtering, label smoothing) | 3 | 3 | 9 | Swap mode against shape filters; plan enough triggers (E4); keep natural fingerprints as a second line | 6 |
| R6 Query log not kept or not trustworthy, so triggers cannot be rebuilt | 3 | 4 | 12 | C3 with integrity protection; test a complete replay from reset | 6 |

## Replay and custody

Keep the account, time, session boundaries and actual processing order, including
duplicates and unmarked requests. Preserve exact input arrays and shapes, original
pre-marking probabilities, class mapping, model and preprocessing versions, tool
version, rate, cap, mode, dominant probability, quantisation and key identifier.
Retain the corresponding secret separately. With unique maxima a top label suffices
to compute a candidate offset given the digest, key and class count. A swap can skip
a tied maximum. The replay tool requires full probabilities and original inputs.
Regenerating outputs requires a frozen model and verified identical inference.
Replay from reset to reconstruct counters, indices and the first marked item per
digest. Run each session separately. A digest alone cannot query a suspect.

Minimise retention of sensitive inputs and restrict access. File hashes only check
bytes against a trusted record. Preserve authenticated, time-stamped logs, key access,
collection procedure and every transfer of custody. A local report timestamp or an
unsigned manifest cannot establish who collected the files or when.

## What an evidence report does and does not show

A significant watermark match supports possible exposure under the declared test.
Correlated probes and predictions can undermine binomial calibration. Record all
attempts and account for multiple testing. E2 observed zero flags in 19 held-out
models across 180 runs with 30 distinct sets. The population false-positive rate remains uncertain.
Indirect exposure is possible. Identity, ownership and breach require additional
records and legal advice. The report lists these limits in its "What this does not show" section on purpose:
an auditor should be able to read the report without the author in the room.
