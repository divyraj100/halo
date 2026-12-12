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

The official ft-hf template requires a reproducible run command and an eval command, but it does not specify how the judge passes model/adapter identity, seed, working directory, or the stdout/exit-status contract. Organizers confirmed that no reference evaluator implementation was prescribed. The manifest now contains project-owned fallbacks: run.command invokes the matched Base/V1 comparator, and finetune.eval_command invokes the pinned V1 evaluator. Each first materializes the immutable public clean-development dataset and uses only documented project CLI flags. These are executable project commands, not organizer-specified arguments. The official base commit does not contain the project evaluator, so running the same run.command from the base checkout remains unverified. run.minutes remains null because the exact end-to-end command was not measured and no GPU run is authorized for this update.

The one clarification required from the organizers is:

> For ft-hf, what exact invocation contract does the judge use for run.command and finetune.eval_command, including how it supplies the base versus submitted model or adapter and each of the three seeds, the working directory, and the required stdout/exit-status contract? May a self-contained script download only the public pinned base/adapter and score both conditions on the supplied evaluation data?

Do not invent an environment variable, placeholder, or undocumented CLI flag. The official manifest remains non-final until this is answered and the clean-checkout invocation is validated against the official contract.
