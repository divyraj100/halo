---
license: apache-2.0
language:
  - en
tags:
  - halo-competition
  - synthetic-data
  - agent-memory
---

# TheAgents V1 training dataset

This repository contains only the frozen training split used for the V1 adapter. It includes no development or final-holdout examples.

## Identity

- Repository: divyraj0100/halo-theagents-v1-dataset
- Immutable revision: 21fe3e0258abdc2075bd69f3d04c92cee26cd4c0
- File: train.jsonl
- Rows: 616
- SHA-256: 5d75beb64cf739d7ea91ad72b0baa36706d827c00ef50dc3a1c8c0460efe4e47
- License: Apache-2.0 for this project-owned dataset package.

## Lineage and format

The examples are project-authored synthetic Halo conversational SFT scenarios with assistant supervision and the frozen decision/value/evidence/next-state response contract. A deterministic resolver produced labels over synthetic evidence records. The released file is the train-only corrected export from the synthetic-eval-v3 dataset generator, seed 1729. Its recorded lineage reports that only training inputs and training labels were read; evaluation and holdout rows are not in this package. The 616 rows were not human annotated.

The dataset was uploaded as a byte-preserved frozen artifact. The public helper fetches and verifies that artifact; it does not regenerate examples. No hosted teacher-model output, third-party source text, or provider candidate data was used in V1 training according to the reviewed lineage.

## Intended use and limitations

Use for research on agent memory, evidence-grounded decisions, authority, scope, recency, revocation, citation, and abstention. The data are synthetic and structured; template learning may contribute to measured gains and transfer to natural records is not established by this package alone.

This release is specific to the White Circle Halo Competition. It contains training data only and must not be treated as evaluation data. No final-holdout material is included.
