# V1 reproducibility

## Frozen model and dataset identities

- Base: Qwen/Qwen3-4B-Instruct-2507, revision cdbee75f17c01a7cc42f958dc650907174af0554.
- Public V1 adapter: divyraj0100/theagents-qwen3-4b-v1, revision a0668f39b1b5a4579a4aea36a4d048cb9d9aef56.
- Original evaluated V1 source revision: 81ca1389f9c51c271e4b8e3d3185cd22e13f1a8a.
- Adapter config SHA-256: 80b1a65b08fd621a208d1cea5dfbeec4f4859b6f1a11949029fb9a1b0eedff10.
- Adapter weights SHA-256: dc3d3f2d34c45fb1eb678d24958c0644c92e17147979fe3980a5c05ab31a3186; 264,309,400 bytes.
- Training dataset: divyraj0100/halo-theagents-v1-dataset at revision 21fe3e0258abdc2075bd69f3d04c92cee26cd4c0; file train.jsonl; 616 rows; SHA-256 5d75beb64cf739d7ea91ad72b0baa36706d827c00ef50dc3a1c8c0460efe4e47.
- Clean-development dataset: divyraj0100/halo-theagents-clean-dev-v1 at revision 4832e4734edb6401d9dc86a8e748c3ea28fa84e7; file clean-dev.jsonl; 160 rows; SHA-256 23085a638c707d9ccfc75281d5bd3fee36b93afa296dc87f8f961972fb802a71.

The public dataset helper is competition/phase1/data/public_datasets.py. It fetches a single file anonymously from each immutable Hub commit, verifies bytes and row count, and writes under the Git-ignored competition/phase1/.local-artifacts/public-data tree. It materializes the published frozen artifacts and does not regenerate examples or read the holdout.

## Executable training reproduction

Run in the Halo 1.3.0 image/runtime from the repository root:

~~~bash
python -m competition.phase1.data.public_datasets --kind training
python -m halo.cli launch sft competition/phase1/release_candidate_v1/configs/qwen3-4b-lora-v1.yaml
~~~

The public config pins the base revision, dataset path, LoRA parameters, sequence length, optimizer steps, checkpoint cadence, and seed. The dataset/output paths differ from the run-scoped paths in the consumed Modal operation; training semantics match the preserved V1 recipe. The original V1 recipe hash is f247336af5238640018d5bf9a6120d8bab72e03c84073c21febdff67fcb2be77. The public path-adjusted config hash is recorded in the release manifest. The V1 run used Halo/whitehalo 1.3.0 and a matching pinned image on one H100. Its receipt records 77 completed steps; the last captured loss was at step 75 (0.0018096963), not a step-77 final loss.

This command is the public reproduction command for Halo training; the execution receipt came from the native Halo CLI invoked inside the approved Modal runner. No complete clean-room retraining rerun is claimed here.

## Executable evaluation reproduction

Materialize the evaluation data, then run the matched Base/V1 project interface in a Halo-compatible environment with a CUDA device:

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

The one-model interface is competition/phase1/eval/judge_eval.py. It accepts the pinned base or V1 identity; raw responses are scored without correction. The commands use public artifacts and no token. These commands are project-owned invocation examples, not confirmed judge-injected arguments. Full model inference was not launched in this publication pass.

## Results and boundaries

V1 clean standard joint success was 92.083% versus base 50.625%; strong-prompt joint success was 98.958% versus 30.208%, each over 160 cases and three matched seeds. Generalization joint success was 56.67% versus 23.89% on 60 resolver-labeled cases. V1 remains lead candidate after V4 step 64 failed the frozen promotion rule. No final-holdout inference or score is included.

Local contract tests use deterministic fixtures. They verify parsing, pinned identities, label-free inference inputs, progress persistence and checksums but do not download model weights or validate a fresh GPU run. The official competition evaluator's model/seed injection and output contract remain unresolved; see the evaluator interface.

## Rebuild the research figures

From the repository root, run:

~~~bash
python competition/phase1/release_candidate_v1/space/generate_v1_research_figures.py
~~~

The standard-library script reads only the committed sanitized metrics summary, checks the Base/V1 cohort counts and the recorded absence of final-holdout access, and writes SVG figures under `space/figures/`. It reports no confidence interval for Base-versus-V1 because the released summary does not contain that paired interval.

## Dataset-generation source boundary

The V1 dataset can be regenerated without reading or creating development/test rows. From the repository root:

~~~bash
python -m competition.phase1.data.generate_v1_training --output /tmp/theagents-v1-train.jsonl
~~~

The original synthetic-eval-v3 construction is recorded in private Git history at `f5866614b530a92b9f70901cab70697a9894c214` (`generate_eval_suite.py`); the reviewed train-only SFT conversion is at `4fabbd2582f9d2982c07fcfe4f8cefd0c1a1bd48` (`prepare_reviewed_sft.py`). The standalone generator reconstructs the 40-pairs-per-category design with seed 1729, selects the seven train template groups per category (77 groups total), derives labels through the deterministic `scenario.py` resolver, formats assistant-supervised SFT messages with the strong prompt, and applies eight deterministic false-premise wording corrections. It writes no dev/test rows and reads no holdout files. Local regeneration produced exactly 616 rows with SHA-256 `5d75beb64cf739d7ea91ad72b0baa36706d827c00ef50dc3a1c8c0460efe4e47`, matching the published V1 training artifact. The published artifact is not modified by this process.

`competition/phase1/data/public_datasets.py` remains the separate anonymous Hub materializer; it verifies and downloads the immutable artifact. The generator is project-authored and uses the same public schema/resolver and prompt code. The final-holdout material is neither needed nor included.
