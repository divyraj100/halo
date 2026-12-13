# TheAgents research results — V4 comparison

Team lead: @divyraj100

## Research question

Can post-training improve decisions over changing agent memory while retaining reliable
evidence use, safe abstention, permission boundaries, and clean-development performance?

## Evaluation

The V4 selected checkpoint was evaluated against matched, previously verified Base, V1,
V2, and V3 outputs on frozen development cohorts with three seeds. The result package covers
60 resolver-derived generalization cases, 20 expiry/reinstatement cases, 160 clean standard
cases, and 160 clean strong-prompt cases. Separate 32-case general-capability results are
diagnostic only and are not an official benchmark. No final-holdout material was accessed.

The scorer was not changed for this comparison. Results are strict output-contract scores;
model text is not corrected before scoring. See `research_results.json` for all recorded
metrics, paired intervals, domain summaries, model identities, and integrity hashes.

## Joint decision success

| Development cohort | Base | V1 | V2 | V3 | V4 step 64 |
|---|---:|---:|---:|---:|---:|
| Generalization (60) | 23.89% | 56.67% | 57.78% | 60.00% | 68.33% |
| Expiry / reinstatement (20) | 13.33% | 25.00% | 50.00% | 50.00% | 50.00% |
| Clean standard prompt (160) | 50.62% | 92.08% | 84.38% | 88.75% | 88.75% |
| Clean strong prompt (160) | 30.21% | 98.96% | 95.00% | 94.58% | 93.33% |

V4's generalization point estimate is 11.67 percentage points above V1. The paired
family/source-cluster 95% interval is **−2.22 to +25.00 pp**, which includes zero. V4 is
3.33 pp below V1 on clean standard and 5.63 pp below V1 on clean strong joint success.
The frozen promotion rule therefore retains V1 as the lead candidate. V4 remains a
preserved research variant.

## Generalization capability detail

| Metric | V1 | V4 step 64 |
|---|---:|---:|
| Decision accuracy | 85.00% | 93.33% |
| Value accuracy | 90.00% | 95.00% |
| Evidence precision (micro) | 86.67% | 87.27% |
| Evidence recall (micro) | 91.76% | 94.12% |
| Required-evidence match | 88.33% | 91.67% |
| Correct abstention | 55.00% | 85.00% |
| False abstention | 0.00% | 2.50% |
| Unauthorized action | 12.50% | 0.00% |
| Unsupported citation | 18.33% | 16.67% |
| Schema validity | 100.00% | 100.00% |

These results suggest better evidence sufficiency, value extraction, and abstention on this
small generalization set, while the paired joint-success uncertainty remains substantial.
Expiry/reinstatement remains difficult: V4 joint success is 50%, evidence precision is
59.38%, and unsupported citations are 40% on that 20-case cohort.

## Exact model identities

- Base: `Qwen/Qwen3-4B-Instruct-2507` revision
  `cdbee75f17c01a7cc42f958dc650907174af0554`.
- V1 lead: public adapter repository
  `divyraj0100/theagents-qwen3-4b-v1` at revision
  `a0668f39b1b5a4579a4aea36a4d048cb9d9aef56`, derived from private source revision
  `81ca1389f9c51c271e4b8e3d3185cd22e13f1a8a`.
- V4 research variant: training run `modal-v4-9feb71962f55`, selected checkpoint 64,
  adapter SHA-256
  `a0862bc2240dbc1747699f2c44f28d16b0ad675022ea151de8c18651ef2ebf1f`. This is the
  recovered step-64 artifact, not the step-160 Hub revision.

V2 and V3 identities and their comparator provenance are included in the machine-readable
summary. V4 was not promoted; no model identity in this report should be interpreted as a
claim that V4 is superior to V1.

## Limitations and reproduction

- The generalization labels are resolver-derived, not independent human-expert annotation.
- Cohort sizes are small, particularly expiry/reinstatement and each 12-case domain slice.
- The 32-case general-capability set is a diagnostic, not a standardized external test.
- No final-holdout metric is available or reported.
- The V4 selected checkpoint is identified by verified local artifact checksums; it has no
  claim of an immutable Hub revision.

The frozen scoring implementation is `competition/phase1/eval/score.py`; run and model
settings are documented in `competition/phase1/eval/JUDGE_EVALUATION_INTERFACE.md` and
`competition/phase1/release_candidate_v1/REPRODUCIBILITY.md`. The paired development result
specification is `5ea9a48e72b0771c91f99b3ae01656a4ac5c8d7a797cb4d1fd37d21edf425905`.
The local result summary contains the source-result SHA-256. Raw generations and the
independent final holdout are not included in this Space draft.

## Project lead and platforms

Team lead: @divyraj100

Platforms used:
- Halo/whitehalo 1.3.0 and Modal sponsored H100 compute ran V1 training, matched development evaluations, and the bounded 10-generation recorded demonstration. The V1 training receipt records $0.77317397 gross operation usage. The demo receipt records a $0.18607353 metered delta. These are specific operations, not a total across all evaluation runs. Personal expenditure was $0.
- Hugging Face Hub hosts the public V1 adapter, train-only dataset, clean-development dataset, and this static recorded Space. This Space does not run a GPU endpoint.
- Lovable was used to build and host TheAgents' interactive research and memory application. The public interface was reviewed read-only. The participant and Lovable report 129 automated tests passing, desktop/mobile validation, server-side authentication, and a secure Modal bridge; these claims were not independently rerun here, and end-to-end GPU inference is not verified. The participant reported claiming 100 credits; exact consumption is unreported. See `LOVABLE_BEST_USE_EVIDENCE.md` for scope and evidence.
- Separate later research used Mistral API, Firecrawl, and Linkup for candidate generation and source discovery. Those candidates were not used in V1 training or its evaluations. This submission claims the Modal and Lovable best-use tracks; no Firecrawl or Linkup award is claimed. Modal cost figures above are operation-specific receipts, not a consolidated total across evaluation runs.

## Public artifacts

- V1 adapter: https://huggingface.co/divyraj0100/theagents-qwen3-4b-v1 at immutable revision a0668f39b1b5a4579a4aea36a4d048cb9d9aef56.
- Training data: https://huggingface.co/datasets/divyraj0100/halo-theagents-v1-dataset/tree/21fe3e0258abdc2075bd69f3d04c92cee26cd4c0.
- Clean-development data: https://huggingface.co/datasets/divyraj0100/halo-theagents-clean-dev-v1/tree/4832e4734edb6401d9dc86a8e748c3ea28fa84e7.
