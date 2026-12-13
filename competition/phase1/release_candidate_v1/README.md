# TheAgents V1 public release

This directory documents the submitted V1 model and its public reproduction path. The initial final hand-in is published on `submission/v1-release-phase2` with `final_review: true`. The official harness invocation contract remains unresolved and is disclosed in `competition/SUBMISSION.md` and the manifest; the project CLI is a documented fallback, not a claimed judge-specific interface.

## Published artifacts

- Model: [TheAgents Qwen3-4B V1](https://huggingface.co/divyraj0100/theagents-qwen3-4b-v1), immutable revision a0668f39b1b5a4579a4aea36a4d048cb9d9aef56.
- Training data: [616-row train-only dataset](https://huggingface.co/datasets/divyraj0100/halo-theagents-v1-dataset/tree/21fe3e0258abdc2075bd69f3d04c92cee26cd4c0).
- Clean-development data: [160-case dataset](https://huggingface.co/datasets/divyraj0100/halo-theagents-clean-dev-v1/tree/4832e4734edb6401d9dc86a8e748c3ea28fa84e7).
- Recorded research Space: [TheAgents Halo Space](https://huggingface.co/spaces/divyraj0100/theagents-halo).

## Candidate and evidence

V1 is the lead candidate under the frozen promotion rule. It uses the pinned Qwen/Qwen3-4B-Instruct-2507 base at revision cdbee75f17c01a7cc42f958dc650907174af0554, Halo/whitehalo 1.3.0, 616 synthetic training examples, and 77 LoRA optimizer steps on one H100.

| Development condition | Base | V1 | Difference |
|---|---:|---:|---:|
| Clean-dev, standard prompt joint success | 50.625% | 92.083% | +41.458 pp |
| Clean-dev, strong prompt joint success | 30.208% | 98.958% | +68.750 pp |
| Generalization development joint success | 23.89% | 56.67% | +32.78 pp |

The clean-development results use 160 cases and three matched seeds for each condition. The 60-case generalization labels are resolver-derived, not independent expert annotations. V1's unauthorized-action rate was 12.5% on the generalization cohort; clean standard and strong conditions recorded zero unauthorized actions. These are development measurements, not final-holdout results.

V4 checkpoint 64 reached 68.33% generalization joint success, but its paired family/source-cluster interval crossed zero and it regressed beyond the frozen tolerance on both clean prompt conditions. V1 remains the lead; V4 is a preserved research variant.

## Visual results

The figures below are generated from the sanitized, committed `space/research_results.json`; they show only Base and V1 development results. The generalization cohort has resolver-derived labels and is not an independent holdout.

![Base and V1 joint success across development conditions](space/figures/v1-joint-success.svg)

![Base and V1 generalization capability and safety profile](space/figures/v1-generalization-profile.svg)

## Reproduction and rights

See REPRODUCIBILITY.md for pinned artifact identities and executable training/evaluation commands. The public data fetcher downloads only immutable Hub revisions and verifies row counts and checksums; it packages the released files and does not regenerate them. The public evaluator is documented in ../../eval/JUDGE_EVALUATION_INTERFACE.md. Raw generations, V2–V4 weights, candidate datasets, credentials, unredacted trajectories, and final-holdout materials are excluded. The reviewed redacted Phase 3 process archive is published at an [immutable Hub revision](https://huggingface.co/datasets/divyraj0100/halo-competition-trajectories/resolve/de9dfcdb36de55c63dcb3a1c0f5e08afc072af76/halo-competition-trajectories-phase3-redacted.tar.gz), with the archive scope, redactions, omissions, and metadata limitations documented in its [dataset card](https://huggingface.co/datasets/divyraj0100/halo-competition-trajectories/tree/de9dfcdb36de55c63dcb3a1c0f5e08afc072af76).

Project-owned files under competition/phase1 use Apache-2.0 as approved by the participant. The original Halo root license and supplemental terms are preserved. The pinned Qwen base uses Apache-2.0; see the model card and notices.
