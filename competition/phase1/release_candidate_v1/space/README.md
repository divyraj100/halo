---
title: TheAgents — Decisions over evolving memory
emoji: 🧠
colorFrom: green
colorTo: blue
sdk: static
app_file: index.html
short_description: Matched research results, uncertainty, methods, and genuine recorded examples.
license: apache-2.0
---

# TheAgents research presentation

An evidence-led report on whether Qwen post-training improves decisions over evolving external memory. The page pairs measured development results with uncertainty, method details, authentic recorded examples, model identities, and reproduction instructions.

This static site presents the published aggregate `research_results.json` and five-scenario `recorded_demo.json`. The results compare the pinned original Qwen model with V1–V4 over frozen development cohorts. V1 remains the submitted lead; V4 is the selected step-64 comparison, identified by its adapter checksum, and was not promoted. Resolver-derived labels, small cohort sizes, paired confidence intervals, model identity, provenance, and the absence of independent final-holdout results are disclosed.

The recorded walkthrough replays ten authentic Base/V1 outputs from five synthetic scenarios. V4 is shown as unavailable for those exact inputs. The page never generates, edits, or substitutes model responses. No inference endpoint or external analytics is called. CSS, JavaScript, and data load from the Space itself; there are no remote runtime dependencies.

The separate [Lovable application](https://theagents.lovable.app) is the interactive companion. Its best-use evidence and testing-scope disclosure are in the public repository's `LOVABLE_BEST_USE_EVIDENCE.md`.

## Local validation

Run `python verify_site.py` and `node --check site.js`. The verifier checks frozen aggregate-file checksums, model identities, final-holdout exclusion, recorded-response integrity, local asset bindings, and responsive rules. For a local preview, serve this directory with `python -m http.server 8000` and open `http://127.0.0.1:8000`.
