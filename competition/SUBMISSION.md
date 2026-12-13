# TheAgents — Halo competition submission

**Status:** Initial final hand-in — V1 is the submitted candidate on `submission/v1-release-phase2`.

**Track:** ft-hf · **Model:** Qwen/Qwen3-4B-Instruct-2507

**Team lead:** @divyraj100 · **Intended public branch:** submission/v1-release-phase2
**Best-use tracks claimed:** Modal (sponsored H100 training, evaluation, and recorded demonstration) and Lovable (interactive research and memory application; participant/Lovable-reported tests and backend details are qualified in the [evidence note](phase1/release_candidate_v1/space/LOVABLE_BEST_USE_EVIDENCE.md)). The public research Space contains operation-specific Modal receipts and the Lovable evidence note; live GPU inference is not claimed as verified.
**ft-hf announcement:** https://x.com/divyraj0100/status/2131763480273559987

## What changed and why

We fine-tuned the pinned Qwen base with Halo/whitehalo 1.3.0 and LoRA on 616 project-authored synthetic training examples for 77 optimizer steps. The V1 adapter, train-only dataset, separate clean-development data, evaluator and recorded research Space are public at immutable Hub revisions. V1 remains the lead under the frozen selection rule; V4 checkpoint 64 was not promoted.

## Result

| Clean-development condition | Base | V1 | Difference |
|---|---:|---:|---:|
| Standard prompt, joint success | 50.625% | 92.083% | +41.458 pp |
| Strong prompt, joint success | 30.208% | 98.958% | +68.750 pp |

Each condition used 160 cases and three matched inference seeds. Generalization development was 23.89% for Base and 56.67% for V1; its labels are resolver-derived. No final-holdout score is claimed.

## Reproduction

Public data fetcher, train-only V1 dataset generator, and explicit project-owned Base/V1 commands are in competition/phase1/release_candidate_v1/REPRODUCIBILITY.md. Local regeneration exactly matches the published 616-row training artifact. The manifest contains executable project fallbacks, not a confirmed judge contract. As written, `run.command` cannot execute from the official base checkout because its evaluator modules are absent there; no approved bootstrap or model/seed injection contract is documented. The general 30-minute rerun allowance explicitly excludes model retraining and evaluation; the 1,920-generation comparison is not subject to that allowance. Its exact combined-command runtime remains unmeasured, so `run.minutes` is null. We accept and disclose this evaluator compatibility risk for this initial hand-in; official harness compatibility has not been verified. `final_review` is true in this hand-in commit.

## What it builds on and limits

Builds on Halo 1.3.0 and Qwen/Qwen3-4B-Instruct-2507. Data are synthetic and structured; generalization labels are resolver-derived, and V1 recorded a 12.5% unauthorized-action rate on the 60-case generalization cohort. V2–V4 weights, raw generations, credentials, unredacted trajectories, and final-holdout material are excluded. A reviewed redacted Phase 3 process archive is published at an [immutable Hub revision](https://huggingface.co/datasets/divyraj0100/halo-competition-trajectories/resolve/de9dfcdb36de55c63dcb3a1c0f5e08afc072af76/halo-competition-trajectories-phase3-redacted.tar.gz) (SHA-256 `1dee9b9d69cd3a0d7b991e4ab6b9c20e5af425c389cea0c596125aa1ef028562`). It contains the Phase 2 Codex root stream and Mistral Vibe journal plus 23 selected completed Codex subagent/guardian sessions (785 added events); the dataset card records its redactions, omissions, and limits on model attribution. No final-holdout prompts or labels are included.

**Acknowledgment:** Competition rules accepted by @divyraj100 on 2026-12-03.
