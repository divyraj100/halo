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

## Official ft-hf harness boundary

The [official competition template](https://raw.githubusercontent.com/whitecircle/halo/competition/competition/submission.yaml) says `finetune.eval_command` is one command that scores a model and that organizers run it on the base model and the submitted model for three seeds. It separately says the generic 30-minute rerun allowance applies **apart from retraining and model evaluation**. That 30-minute limit therefore does not cap the full model evaluation or our 1,920-generation Base/V1 comparison. The [public FAQ](https://whitecircle.com/halo/competition/) explains that submissions are rerun for verification and that non-optimization tracks are judged by White Circle and the partner; it does not add an ft-hf command-injection contract. Organizers also confirmed that no reference evaluator implementation was prescribed.

This repository provides two project-owned fallback paths:

- `judge_eval.py` loads the pinned Base or V1 adapter locally through Transformers. Its explicit `--model-key base|v1`, model revision, data, seed, and prompt arguments are documented above. `compare_judge_models.py` runs matched Base/V1 evaluations. Both expect the evaluator package to be present in the working checkout.
- `competition_eval.py` is the existing model-independent scorer for an already-running OpenAI-compatible vLLM endpoint. Each invocation scores the 160 clean-dev cases for one explicit `--model-id`, immutable `--model-revision`, `--served-model-name`, `--base-url`, `--seed`, and `--prompt-variant`. It checks that the served name appears at `/v1/models`, then uses `/v1/chat/completions`; it records raw outputs and a JSON summary. The caller owns the endpoint lifecycle and must ensure the endpoint actually serves the declared model/adapter. The CLI does not carry separate adapter repository/revision fields or attest to endpoint weights; it only checks that the served name is listed. The scorer does not launch vLLM or select Base versus candidate on behalf of the judge. Its `VLLM_API_KEY` default is only a project CLI option, not an organizer-provided environment variable.

Neither path currently proves the official injection contract. The official `base_commit` does not contain this project's evaluator or public-data helper, while the template says `run.command` is also run from that clean base checkout, uses only scripts/config keys present there, and installs nothing. We have not been told whether the official ft-hf harness instead runs `finetune.eval_command` from the submission checkout, injects model identity/seed arguments, supplies a vLLM endpoint, or accepts a pinned public evaluator bootstrap. Do not infer any of those behaviors. The manifest commands and the commands in `REPRODUCIBILITY.md` are executable project fallbacks, not verified organizer arguments.

## Runtime evidence

The 1,920-generation comparator's exact end-to-end duration has not been measured. Existing operation receipts record related, separate 480-generation V1 runs: the standard-prompt run reports 50.84 seconds to load and 792.90 seconds of inference; the strong-prompt run reports 34.00 seconds to load and 657.64 seconds of inference. Those Modal worker measurements came from separate operations and are not an end-to-end timing of `compare_judge_models.py`; do not sum or relabel them as that command's runtime. The `run.minutes` field remains `null` until the exact declared `run.command` has a defensible timing receipt. No new GPU timing operation is required to resolve the 30-minute allowance, because that allowance explicitly excludes model retraining and evaluation.

The single remaining organizer clarification is: **For ft-hf, what exact runner contract invokes `finetune.eval_command` on the base and submitted model for three seeds—especially the working checkout, model/adapter and seed delivery, and whether an already-running vLLM endpoint or a pinned public evaluator bootstrap is supported?** Until answered, the reproducibility commands above are the strongest executable fallback; running them requires a clean checkout of this submission, public data access, and the stated CUDA/endpoint environment. No judge-specific argument is claimed.
