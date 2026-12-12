# Public clean-development evaluator

This project-owned interface scores one pinned model identity at a time and also provides a matched Base/V1 comparison. It writes raw generations and scores locally. It makes no hosted inference call, applies no answer repair, and never reads the final holdout.

## Public model and data identities

- Base model: Qwen/Qwen3-4B-Instruct-2507, revision cdbee75f17c01a7cc42f958dc650907174af0554.
- V1 adapter: divyraj0100/theagents-qwen3-4b-v1, immutable public revision a0668f39b1b5a4579a4aea36a4d048cb9d9aef56.
- Evaluated V1 source revision: 81ca1389f9c51c271e4b8e3d3185cd22e13f1a8a. This is provenance only; the evaluator downloads the public revision.
- Clean-development dataset: divyraj0100/halo-theagents-clean-dev-v1, revision 4832e4734edb6401d9dc86a8e748c3ea28fa84e7, 160 cases, SHA-256 23085a638c707d9ccfc75281d5bd3fee36b93afa296dc87f8f961972fb802a71.
- The clean-development labels are public, resolver-derived development labels. The final holdout is not published.

## Fetch pinned public data

Run from the repository root inside the pinned Halo 1.3.0 environment:

~~~bash
python -m competition.phase1.data.public_datasets --kind clean-dev
python -m competition.phase1.data.public_datasets --kind training
~~~

The helper downloads only the named JSONL file from its immutable public Hub commit, uses anonymous Hub access (token=False), checks the file checksum and row count, and stores it under the Git-ignored competition/phase1/.local-artifacts/public-data/ directory. It materializes the frozen artifact; it does not regenerate examples.

## One-model commands

Base model:

~~~bash
python -m competition.phase1.eval.judge_eval \
  --eval-data competition/phase1/.local-artifacts/public-data/clean-dev/clean-dev.jsonl \
  --output-directory /tmp/theagents-base-clean-dev \
  --model-key base \
  --model-id Qwen/Qwen3-4B-Instruct-2507 \
  --model-revision cdbee75f17c01a7cc42f958dc650907174af0554 \
  --seeds 1729 2718 31415 \
  --prompt-variants standard strong \
  --device cuda:0 \
  --allow-model-download
~~~

V1 adapter:

~~~bash
python -m competition.phase1.eval.judge_eval \
  --eval-data competition/phase1/.local-artifacts/public-data/clean-dev/clean-dev.jsonl \
  --output-directory /tmp/theagents-v1-clean-dev \
  --model-key v1 \
  --model-id Qwen/Qwen3-4B-Instruct-2507 \
  --model-revision cdbee75f17c01a7cc42f958dc650907174af0554 \
  --download-public-adapter \
  --seeds 1729 2718 31415 \
  --prompt-variants standard strong \
  --device cuda:0 \
  --allow-model-download
~~~

The V1 download is pinned to the public adapter commit and verifies both adapter files against their SHA-256 and size manifest. No Hugging Face token is needed. allow-model-download permits Transformers to fetch the pinned public base model in the execution environment.

## Matched Base/V1 command

The combined interface runs Base and then V1 under identical data, prompts, seeds, decoding and token bounds. It preserves completed Base outputs if the V1 run fails.

~~~bash
python -m competition.phase1.data.public_datasets --kind clean-dev
python -m competition.phase1.eval.compare_judge_models \
  --eval-data competition/phase1/.local-artifacts/public-data/clean-dev/clean-dev.jsonl \
  --output-directory /tmp/theagents-base-v1-clean-dev \
  --download-public-adapter \
  --seeds 1729 2718 31415 \
  --prompt-variants standard strong \
  --device cuda:0 \
  --allow-model-download
~~~

The full paired command performs real model inference and downloads the pinned base when needed. It was not run as part of this publication pass. Local contract tests use deterministic fixtures and do not claim GPU inference.

## Official competition harness boundary

The evaluator itself is model-selectable with the documented `--model-key base|v1` argument, explicit pinned model ID/revision, and either no adapter for Base or the checksum-verified public V1 adapter for V1. The examples above cover Base, V1, and matched Base/V1 comparison. `finetune.eval_command` is a V1-candidate fallback because the manifest describes the submitted adapter; it is not an organizer-provided mechanism for choosing the base/candidate at runtime.

The official ft-hf template requires a reproducible run command and an eval command, but it does not specify how the judge passes model/adapter identity, seed, working directory, or the stdout/exit-status contract. Organizers confirmed that no reference evaluator implementation was prescribed. The manifest contains project-owned fallbacks: `run.command` invokes the matched Base/V1 comparator, and `finetune.eval_command` invokes the pinned V1 evaluator. Each materializes immutable public clean-development data and uses the documented project CLI flags. These are executable project commands, not organizer-specified arguments. The exact fallback currently entered in `run.command` cannot run from a clean `base_commit` checkout: `competition.phase1.data.public_datasets` and `competition.phase1.eval.compare_judge_models` are absent there. The official template requires base-checkout-compatible scripts, no installs, and a short repeated-run budget. No organizer-approved evaluator-code bootstrap or model/seed injection contract is documented. We retain the project command as a transparent fallback, not as verified official-run compliance.

The full project comparator asks for 1,920 generations and has no exact H100 end-to-end timing receipt. The official template describes repeated base/candidate runs within 30 minutes and says the command should take a few minutes. We have not demonstrated that this command meets that budget. `run.minutes` remains null. A timing run of this fallback would not resolve the base-checkout incompatibility, so no GPU timing operation is proposed until the organizer confirms a compliant invocation path.

The one clarification required from the organizers is:

> For ft-hf, what exact invocation contract will the judge use for `run.command` and `finetune.eval_command`—including how the official base checkout gets access to evaluator code, how Base versus the submitted adapter and the three seeds are selected, and the required working-directory/stdout/exit-status behavior? Is a self-contained evaluator bootstrap fetched from our public fork at a pinned commit and SHA-256 permitted under the no-install/no-token rerun rules?

Do not invent an environment variable, placeholder, or undocumented CLI flag. The official manifest remains non-final until this is answered and the clean-checkout invocation is validated against the official contract.
