# TheAgents — public research summary

**Halo track:** ft-hf

**Team lead:** @divyraj100

**Base:** Qwen/Qwen3-4B-Instruct-2507 at revision cdbee75f17c01a7cc42f958dc650907174af0554
**Lead candidate:** TheAgents V1, public adapter revision a0668f39b1b5a4579a4aea36a4d048cb9d9aef56

TheAgents studies whether a model can maintain useful agent memory while respecting authority, scope, recency, revocation, and evidence. We fine-tuned the pinned Qwen base with Halo/whitehalo 1.3.0 using LoRA on 616 project-authored synthetic training examples for 77 optimizer steps.

On the frozen 160-case clean-development set, V1 joint success was 92.083% with the standard prompt versus 50.625% for the base (+41.458 percentage points), and 98.958% with the strong prompt versus 30.208% (+68.750 pp), each with three matched seeds. On the separate 60-case generalization-development set, V1 scored 56.67% versus 23.89% for the base. Those labels are resolver-derived, not independent expert annotations. V1 recorded unauthorized actions on 12.5% of the generalization cases; no unauthorized actions were observed in the clean standard/strong evaluations.

We screened V4 checkpoints and selected step 64 for matched evaluation. Its generalization point estimate was higher than V1, but the paired family/source-cluster interval included zero and it exceeded the frozen regression tolerance on the clean standard and strong conditions. V1 therefore remains the lead. No final-holdout score is reported.

The public model and separate train/dev datasets are linked from README.md. The Hugging Face Space contains genuine recorded Base/V1 examples and a metrics dashboard; it performs no hosted live inference. See REPRODUCIBILITY.md for the public artifact fetcher and project-owned commands. The final manifest contains executable project-owned `run.command` and `finetune.eval_command` fallbacks and sets `final_review: true`; neither command is claimed as the official judge invocation. The judge's model/seed delivery contract remains unresolved and is disclosed in `competition/SUBMISSION.md`.

## Platforms used

- Halo 1.3.0 and Modal sponsored H100 compute: V1 training, matched development evaluations, and the bounded 10-generation recorded demo. The V1 training receipt records $0.77317397 gross operation usage; the demo receipt records a $0.18607353 metered delta. Those are operation-specific figures, not a consolidated total for all evaluations. Personal expenditure was $0.
- Hugging Face Hub: public V1 adapter, training dataset, clean-development dataset, and static recorded Space. No live inference endpoint is deployed.
- Separate later research used Mistral API, Firecrawl, and Linkup for candidate production/source discovery; those candidate outputs were not included in the V1 training data or V1 weights. No partner best-use entry is claimed by this review draft.

## Third-party materials and limitations

The pinned Qwen base and V1 adapter follow Apache-2.0. Project-owned code/data released here use Apache-2.0. Halo's original License and supplemental terms remain intact. No third-party source text or provider-generated data is included in V1. Synthetic, structured cases are limited evidence of transfer; fresh independent final validation remains outstanding.
