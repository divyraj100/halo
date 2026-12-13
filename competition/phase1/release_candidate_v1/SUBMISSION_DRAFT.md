# TheAgents — ft-hf submission review

**Status:** V1 is the initial final hand-in on the public `submission/v1-release-phase2` branch with `final_review: true`. The authoritative description is `competition/SUBMISSION.md`.

**Team lead:** @divyraj100
**Intended public-fork branch:** submission/v1-release-phase2

We fine-tuned Qwen/Qwen3-4B-Instruct-2507 at revision cdbee75f17c01a7cc42f958dc650907174af0554 using Halo/whitehalo 1.3.0, LoRA, 616 project-authored synthetic examples, and 77 optimizer steps. The V1 adapter is public at divyraj0100/theagents-qwen3-4b-v1 revision a0668f39b1b5a4579a4aea36a4d048cb9d9aef56. Its immutable weight checksum is dc3d3f2d34c45fb1eb678d24958c0644c92e17147979fe3980a5c05ab31a3186.

On the frozen 160-case clean-development set, V1 joint success was 92.083% versus 50.625% for the base under the standard prompt (+41.458 pp), and 98.958% versus 30.208% under the strong prompt (+68.750 pp), each with three matched seeds. On the separate 60-case generalization-development set, V1 scored 56.67% versus 23.89%; those labels are resolver-derived. The clean set showed zero unauthorized actions; generalization had a 12.5% unauthorized-action rate. No final-holdout result is claimed.

V4 step 64 was evaluated but was not promoted: its generalization paired interval included zero and it regressed beyond the frozen clean-development tolerance. The frozen selection rule retains V1.

The project evaluator and exact clean-dev data are public. The static Space is at https://huggingface.co/spaces/divyraj0100/theagents-halo. The manifest contains executable project-owned `run.command` and `finetune.eval_command` fallbacks; the exact official harness checkout, model/adapter, and seed delivery contract remains unresolved. The submission discloses this limitation and does not invent judge-specific arguments.

**Third-party materials:** the base model card declares Apache-2.0; Halo retains its upstream License and supplemental terms. See the public model and dataset cards.

**Platforms used:** Modal sponsored H100 for V1 training, evaluation, and recorded demo; Hugging Face Hub for the released adapter, datasets, static Space, and the reviewed redacted Phase 3 process archive ([immutable revision](https://huggingface.co/datasets/divyraj0100/halo-competition-trajectories/resolve/de9dfcdb36de55c63dcb3a1c0f5e08afc072af76/halo-competition-trajectories-phase3-redacted.tar.gz)); and Lovable for TheAgents' interactive research and memory app. The participant/Lovable-reported 129 tests, responsive checks, server-side authentication, and Modal bridge are qualified in the [Lovable evidence note](space/LOVABLE_BEST_USE_EVIDENCE.md); end-to-end GPU inference is not verified. No final-holdout result is included. The submission claims Modal and Lovable best-use tracks; no Firecrawl or Linkup award is claimed.
