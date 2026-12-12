---
title: TheAgents — Decisions over changing memory
emoji: 🧠
colorFrom: blue
colorTo: green
sdk: static
app_file: index.html
short_description: Recorded model comparison and research results.
license: apache-2.0
---

# TheAgents — a research playground

This is a static Hugging Face Space containing a recorded walkthrough and a
metrics-only research dashboard. The recorded walkthrough replays five genuine Base/V1
scenario pairs from `theagents-demo-2026-12-10-v1` (10 completed generations). The V4
card is deliberately marked unavailable for those same walkthrough inputs because no
matching V4 generations were recorded. No model response is fabricated or substituted.

## Exact evaluated models

- Base: `Qwen/Qwen3-4B-Instruct-2507` at revision
  `cdbee75f17c01a7cc42f958dc650907174af0554`.
- V1 lead: the exact checkpoint-77 adapter, published at
  [divyraj0100/theagents-qwen3-4b-v1](https://huggingface.co/divyraj0100/theagents-qwen3-4b-v1),
  public revision `a0668f39b1b5a4579a4aea36a4d048cb9d9aef56`. Original private source revision:
  `81ca1389f9c51c271e4b8e3d3185cd22e13f1a8a`; adapter SHA-256
  `dc3d3f2d34c45fb1eb678d24958c0644c92e17147979fe3980a5c05ab31a3186`.
- V1 train-only data: [616 synthetic examples](https://huggingface.co/datasets/divyraj0100/halo-theagents-v1-dataset/tree/21fe3e0258abdc2075bd69f3d04c92cee26cd4c0),
  SHA-256 `5d75beb64cf739d7ea91ad72b0baa36706d827c00ef50dc3a1c8c0460efe4e47`.
- Clean-development data: [160 cases](https://huggingface.co/datasets/divyraj0100/halo-theagents-clean-dev-v1/tree/4832e4734edb6401d9dc86a8e748c3ea28fa84e7),
  SHA-256 `23085a638c707d9ccfc75281d5bd3fee36b93afa296dc87f8f961972fb802a71`.
- V4 research comparison: the same base plus selected checkpoint 64 from run
  `modal-v4-9feb71962f55`, adapter SHA-256
  `a0862bc2240dbc1747699f2c44f28d16b0ad675022ea151de8c18651ef2ebf1f`. This is the
  recovered step-64 artifact identity, not the final step-160 Hub adapter revision.
- V2 and V3 appear only in the measured results table with their documented immutable
  comparator identities. V1 remains the lead; V4 was not promoted.

## Recorded results

`research_results.json` is a sanitized, metrics-only summary derived from the completed
matched V4 development evaluation. It contains no prompts, labels, scenario IDs, raw
responses, or final-holdout material. Generalization labels are resolver-derived, not
independent human-expert annotation. The evaluation source digest and operation spec hash
are included in the JSON. `RESEARCH_SUMMARY.md` gives the outcome, limitations and local
reproduction references.

The results section also includes Base/V1 SVG figures generated from that same summary.
They add no model outputs; the generalization labels remain resolver-derived and no
final-holdout result is shown.

## Live inference

This static Space does not contain weights and does not perform inference. The local
TheAgents app is a separate demonstration and is not part of this Space package. A hosted
live endpoint is not included. Do not put inference credentials, tokens, or model-provider
keys in this frontend. This recorded-only Space is hosted at
[divyraj0100/theagents-halo](https://huggingface.co/spaces/divyraj0100/theagents-halo).

## Local validation

From this directory, run `python generate_v1_research_figures.py` and
`python verify_recorded_demo.py`. The static frontend has no third-party runtime
dependencies. The verifier checks the genuine recorded responses and their integrity; the
figure generator uses only the committed metrics summary. The public deployment is
available at the Space link above.
