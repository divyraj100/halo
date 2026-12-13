# Lovable best-use evidence

**Application:** [TheAgents research application](https://theagents.lovable.app)

**Competition use:** an interactive research and memory-decision demonstration, paired with the static Hugging Face research presentation.
**Evidence date:** 2026-12-13

## What the application does

The public application presents six sections: Overview, Model Playground, Memory Laboratory, Research Analytics, Model Evolution, and Research & Documentation. It supports an interactive recorded Base/V1 comparison on identical synthetic inputs, and explains memory updates, authority changes, revocation, scope and evidence-grounded decisions. Recorded output is visibly distinct from inference; a missing V4 response is not filled with a substitute. The research views link model behavior to the measured development results and their limitations.

## Evidence and scope

The public application was inspected read-only for this entry. Its six-section navigation, recorded Base/V1 examples, explicit no-inference memory-lab state, research metrics, model-evolution view, and documentation links were visible. No live inference request was submitted as part of this review.

The participant and Lovable report 129 passing automated tests, desktop and mobile validation, server-side authentication, and a secure Modal backend integration. Those test and backend claims were not independently rerun or exercised here. In particular, this evidence does **not** establish successful end-to-end GPU inference.

The participant previously reported claiming 100 Lovable credits. Exact credits consumed or remaining were not supplied, so this submission does not state an amount used. No personal expenditure is claimed.

## Why this is a best-use entry

The application uses Lovable to present the project’s research as an accessible tool rather than as a results-only page: visitors can compare authentic recorded model outputs, inspect evolving-memory scenarios, review measurements, and follow the reproducibility and artifact links. It is an evidence-led interface for the Halo post-training work. The static Hugging Face Space is the publication-quality research report; this Lovable application is the interactive companion.

## Boundaries

- The application’s recorded responses are genuine outputs from a completed sponsored Modal run; they are not generated or rewritten by the page.
- Live inference is not claimed as verified by this report.
- The public results are development results. No independent final-holdout result is included.
- V1 remains the submitted lead candidate. V2–V4 weights and private raw evaluation artifacts are not released.
- Credentials stay server-side; no credentials are present in this evidence or the static research Space.

## Platform disclosure

Lovable was used to build and host the interactive application. Modal supplied the sponsored compute used for V1 training, matched evaluations, and the recorded demonstration. The specific V1 training receipt records $0.77317397 gross usage and the bounded demonstration receipt records a $0.18607353 metered delta; these operation-specific receipts are not a consolidated total for all evaluation workloads. Hugging Face hosts the model, datasets, trajectories, and static research Space. The project reports zero personal expenditure.
