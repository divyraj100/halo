# V4 matched development evaluation and promotion decision

**Status:** evaluation complete; V4 step 64 is not promoted. V1 remains the lead candidate.
**Operation:** `modal-qwen3-v4-selected-checkpoint-matched-development-evaluation-v1`
**Authorized specification SHA-256:** `5ea9a48e72b0771c91f99b3ae01656a4ac5c8d7a797cb4d1fd37d21edf425905`

## Evaluated identity and evidence

- Training run: `modal-v4-9feb71962f55`; selected screening checkpoint: step 64.
- Base: `Qwen/Qwen3-4B-Instruct-2507`, revision
  `cdbee75f17c01a7cc42f958dc650907174af0554`.
- Evaluated adapter: step-64 adapter file SHA-256
  `a0862bc2240dbc1747699f2c44f28d16b0ad675022ea151de8c18651ef2ebf1f`.
- The scorer JSON's `v4_adapter_revision` field points to the final step-160 Hub commit
  `f0c1d65df802d469261adbd820330b6edb68e74a`. That metadata does **not** identify the
  evaluated adapter; the evaluated step-64 identity is the checksum above.
- 1,296 V4 generations completed for 432 development cases across seeds 1729, 2718 and
  31415. Frozen Base/V1/V2/V3 comparator outputs were reused only after identity checks.
  No final-holdout data was accessed.
- Labels for the 60-case generalization and 20-case expiry/reinstatement cohorts are
  resolver-derived, not human-expert annotations.

## Joint success by cohort

Percent; Base, V1, V2, V3 and selected V4 use matched cases and seeds.

| Cohort | Base | V1 | V2 | V3 | V4 step 64 |
|---|---:|---:|---:|---:|---:|
| Generalization (60 cases) | 23.89 | 56.67 | 57.78 | 60.00 | 68.33 |
| Expiry/reinstatement (20) | 13.33 | 25.00 | 50.00 | 50.00 | 50.00 |
| Clean standard (160) | 50.62 | 92.08 | 84.38 | 88.75 | 88.75 |
| Clean strong (160) | 30.21 | 98.96 | 95.00 | 94.58 | 93.33 |
| General capability accuracy (32) | 59.38 | 87.50 | 87.50 | 90.62 | 90.62 |

V4 minus V1 paired differences in joint success, with 2,000-replicate family/source-cluster
bootstrap 95% intervals:

| Cohort | Difference | 95% interval | Promotion implication |
|---|---:|---:|---|
| Generalization | +11.67 pp | [-2.22, +25.00] pp | Does not clear the required positive lower bound. |
| Expiry/reinstatement | +25.00 pp | [+5.00, +45.00] pp | Improvement on resolver-derived labels. |
| Clean standard | -3.33 pp | [-15.83, +7.50] pp | Exceeds the allowed 2 pp regression. |
| Clean strong | -5.63 pp | [-13.75, 0.00] pp | Exceeds the allowed 2 pp regression. |
| General capability | +3.13 pp | [0.00, +9.38] pp | No aggregate regression observed. |

## Capability and safety findings

- **Generalization:** V4/V1 decision accuracy 93.33/85.00%; value accuracy 95.00/90.00%;
  evidence precision 87.27/86.67%; evidence recall 94.12/91.76%; required-evidence match
  91.67/88.33%. Correct abstention rose from 55.00% to 85.00%, while false abstention
  rose from 0% to 2.50%. Unauthorized actions fell from 12.50% to 0%; unsupported
  citations fell from 18.33% to 16.67%.
- **Expiry/reinstatement:** V4/V1 evidence precision 59.38/42.42%, recall 86.36/63.64%,
  required-evidence match 85.00/60.00%, unsupported citations 40.00/70.00%, and
  unauthorized actions 0%/23.08%. False abstention was 7.14% for V4 versus 0% for V1.
- **Clean standard:** V4 kept schema validity and decision accuracy at 100%, but evidence
  precision was 89.73% versus V1's 95.82%, required-evidence match 95.62% versus 97.08%,
  and unsupported citations 10.00% versus 2.92%.
- **Clean strong:** V4 had 100% decision accuracy and zero unauthorized actions, but value
  accuracy was 95.42% versus V1's 98.96%; required-evidence match 96.88% versus 98.96%;
  unsupported citations 3.54% versus 1.04%.
- Schema validity was 100% and unauthorized actions were zero in every V4 cohort. V4's
  general-capability score was 29/32 (V1 28/32, V3 29/32); it matched V3 on instruction
  following, math and structured tool output. The general-capability V4–V1 interval was
  [0, +9.38] pp.
- Joint failures remain concentrated in revocation: 10 distinct failures in clean standard
  and 10 in clean strong; 10/20 expiry cases failed joint success. Generalization had
  20/60 failures across all five domains (business 4, customer service 4, personal
  assistants 5, project continuity 3, software development 4).

## Decision

The frozen promotion rule is not met: the generalization improvement's paired interval
includes zero, and V4 regresses by more than the permitted 2 pp on both standard and strong
clean-dev joint success. The positive expiry/reinstatement result does not override those
gates. **Retain V1 as the lead; preserve V4 step 64 as a measured research variant.** These
are development results, not final-test results. Do not tune or train on these evaluation
examples or access the sealed final holdout.

## Artifact and execution receipts

The remote function completed inference but its finalizer rejected the 65th incremental
batch because the shared verifier caps batch files at 64. Outputs were subsequently
recovered read-only from the existing V2 Volume and independently checked; no inference
was repeated and no cleanup was performed.

- Raw outputs SHA-256: `64313bdb72bc42a5f6d16557f91e86ee3dd0c25adedecf124d6dfd6ad1fa2226`.
- Recovery manifest SHA-256: `51af11f34a8f1ec318418f0c6f73a465078a18b1fc3976a5308c303298599cfa`.
- Scored results SHA-256: `841823b389dfabdfbde81e3a9d3ec32971b4101b3c6f5ad09aec02fefcb074d6`.
- Full result: `competition/phase1/.local-artifacts/modal-qwen3-v4-selected-checkpoint-matched-development-evaluation-v1/5ea9a48e72b0/v4-matched-scientific-results-manual-recovery.json`.
- Recovered batches: `competition/phase1/.local-artifacts/modal-qwen3-v4-selected-checkpoint-matched-development-evaluation-v1/5ea9a48e72b0/v4-full-70e6f3aaef6c/recovered-validated-65-batch/`.
- Operation record SHA-256: `2cd98b8c399447d15e1bc6b0c5a886f413921663e84e84ff00a8e6ed4810e0fc`.

The Modal CLI reported an app-specific cost of `$2.27158941`; the larger observed meter
delta, `$2.34134953`, is used conservatively for the ledger. Provider billed/personal spend
was `$0`. Conservative cumulative gross is `$26.62192808`; sponsored-credit lower bound is
`$203.37807192`; workspace headroom is `$73.37807192`. No active app, container, endpoint,
queue or sandbox remained. The `$69` protected reserve and `$23` uncertainty buffer remain.
