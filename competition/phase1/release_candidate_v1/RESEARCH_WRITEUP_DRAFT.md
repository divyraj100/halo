# TheAgents: evidence-grounded decisions over changing memory

**Halo ft-hf · Team lead: @divyraj100**

TheAgents studies whether a language model can maintain useful agent memory while respecting source authority, scope, recency, revocation, and evidence. We fine-tuned Qwen/Qwen3-4B-Instruct-2507 with Halo/whitehalo 1.3.0 and LoRA on 616 project-authored synthetic examples for 77 optimizer steps.

## Results

On the frozen 160-case clean-development set, joint success rose from 50.625% to 92.083% under the standard prompt (+41.458 percentage points), and from 30.208% to 98.958% under the strong prompt (+68.750 points), each with three matched seeds. On a separate 60-case cross-domain development set, V1 scored 56.67% versus 23.89%; its resolver-derived labels are not independent expert annotations. V1 had a 12.5% unauthorized-action rate on that cohort; the clean standard and strong conditions recorded zero unauthorized actions.

V4 checkpoint 64 reached 68.33% on generalization, but its paired family/source-cluster 95% interval included zero. It also regressed by 3.33 points on clean standard and 5.63 points on clean strong joint success, exceeding the frozen two-point tolerance. The predeclared promotion rule therefore retains V1. No final-holdout metric is available or claimed.

## Method and artifacts

The base revision is cdbee75f17c01a7cc42f958dc650907174af0554. V1 is the exact checkpoint-77 adapter at public Hub revision a0668f39b1b5a4579a4aea36a4d048cb9d9aef56, SHA-256 dc3d3f2d34c45fb1eb678d24958c0644c92e17147979fe3980a5c05ab31a3186. The 616-row train-only dataset and separate 160-case clean-development dataset are published as immutable Hub revisions. The adapter, dataset hashes, recipe, and commands are documented in REPRODUCIBILITY.md.

The static Space contains five genuine recorded Base/V1 scenario pairs and a metrics-only dashboard. The local interactive viewer displays those recorded outputs; it is not a hosted live inference endpoint. Raw benchmark generations, V2–V4 model weights, mixed-source candidate data, credentials, unredacted trajectories, and the final holdout are not included. A separate reviewed redacted Phase 3 process archive is available at its [immutable Hub revision](https://huggingface.co/datasets/divyraj0100/halo-competition-trajectories/resolve/de9dfcdb36de55c63dcb3a1c0f5e08afc072af76/halo-competition-trajectories-phase3-redacted.tar.gz); its dataset card describes the included session sources and redactions. No final-holdout prompts or labels are included.

## Third-party materials

The pinned Qwen model card declares Apache-2.0. Project-owned V1 code and datasets use Apache-2.0 under the participant's scoped authorization. Halo source files retain the complete upstream Halo License and supplemental terms. No third-party source text or hosted teacher output is part of the V1 training set.

## Platforms used

- Halo 1.3.0 and Modal sponsored H100 compute: V1 training, matched model evaluations, and the 10-generation recorded demonstration. The V1 training receipt records $0.77317397 gross operation usage; the demo receipt records a $0.18607353 metered delta. These are operation-specific figures, not a consolidated total for all evaluation runs. No personal expenditure was recorded.
- Hugging Face Hub: public V1 adapter, training and clean-development datasets, and the static recorded Space. No continuous GPU endpoint is deployed.
- Lovable was used to build and host TheAgents' interactive research and memory application. The participant and Lovable report 129 passing automated tests, desktop/mobile checks, server-side authentication, and a secure Modal bridge; these claims were not independently rerun, and end-to-end GPU inference is not verified. A 100-credit grant was claimed; exact consumption is unreported. See `space/LOVABLE_BEST_USE_EVIDENCE.md` for the evidence scope.
- Later, separate candidate research used Mistral API, Firecrawl, and Linkup for candidate production and source discovery. These outputs were not adopted into V1 or its evaluations. The submission claims Modal and Lovable best-use tracks; Firecrawl and Linkup are not claimed.

## Limitations

The data are small, synthetic, and structured. Output-format learning may contribute to the clean-development gains, while unfamiliar natural-language scenarios remain difficult. Generalization labels are resolver-derived. Independent final validation is outstanding; the sealed holdout was not accessed.
