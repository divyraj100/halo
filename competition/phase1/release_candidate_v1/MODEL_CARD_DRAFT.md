---
base_model: Qwen/Qwen3-4B-Instruct-2507
base_model_revision: cdbee75f17c01a7cc42f958dc650907174af0554
license: apache-2.0
pipeline_tag: text-generation
tags:
  - white-circle-halo-competition
  - halo
  - qwen3
  - lora
---

# TheAgents Qwen3-4B V1

V1 is a LoRA adapter trained with Halo 1.3.0 for research on evidence-grounded decisions over changing agent memory. It is an adapter, not a merged model or an autonomous action system.

## Exact identity

- Base model: Qwen/Qwen3-4B-Instruct-2507 at revision cdbee75f17c01a7cc42f958dc650907174af0554.
- Public adapter repository: divyraj0100/theagents-qwen3-4b-v1.
- Immutable public adapter revision: a0668f39b1b5a4579a4aea36a4d048cb9d9aef56.
- Original evaluated source revision: 81ca1389f9c51c271e4b8e3d3185cd22e13f1a8a.
- Checkpoint: 77; 77 LoRA optimizer steps.
- Adapter SHA-256: dc3d3f2d34c45fb1eb678d24958c0644c92e17147979fe3980a5c05ab31a3186.
- Adapter file size: 264,309,400 bytes.
- Training data: the pinned 616-row dataset at divyraj0100/halo-theagents-v1-dataset revision 21fe3e0258abdc2075bd69f3d04c92cee26cd4c0.

The public V1 adapter is byte-verified against the evaluated source artifact. The separate mixed-version source repository remains private.

## Training

The adapter was trained using Halo/whitehalo 1.3.0, the matching pinned image, one H100, and the public recipe at competition/phase1/release_candidate_v1/configs/qwen3-4b-lora-v1.yaml. The recipe uses LoRA rank 64, alpha 128, q/k/v/o and MLP projection targets, batch size 1, gradient accumulation 8, max length 20,480, 77 optimizer steps, learning rate 1e-4, cosine scheduling, warmup 4, and seed/data seed 1729.

## Development results

| Evaluation | Base joint success | V1 joint success | Change |
|---|---:|---:|---:|
| Clean development, standard prompt, 160 cases | 50.625% | 92.083% | +41.458 pp |
| Clean development, strong prompt, 160 cases | 30.208% | 98.958% | +68.750 pp |
| Generalization development, 60 cases | 23.89% | 56.67% | +32.78 pp |

The clean-development results use three matched inference seeds per condition. Generalization labels are resolver-derived rather than independent expert annotations. These are development measurements, not final competition scores. No final-holdout results are available or claimed.

## Intended use and safety

This model is for research on memory updates, authority, scope, recency, conflicts, revocation, evidence citations, and abstention. Do not use it as legal, medical, financial, or other policy authority. Do not let the model alone trigger external actions; retain independent permission checks and human confirmation.

The tasks are small and synthetic. The structured output contract and training distribution may reward format learning or template familiarity. V1 has measured weaknesses in cross-domain revocation, abstention, and citation support. V2 and V4 were retained as research variants; V4 step 64 was not promoted under the frozen selection rule because it regressed beyond the clean-development tolerance despite a higher generalization point estimate.

## License and attribution

This adapter follows the pinned Qwen base model's Apache-2.0 license. The dataset is separately available under Apache-2.0. Halo source files retain the upstream Halo License and supplemental terms; project-owned code under competition/phase1 has a separate Apache-2.0 license. This card does not grant rights to third-party materials.
