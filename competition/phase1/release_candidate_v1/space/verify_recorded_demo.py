"""Offline integrity checks for the curated static Base/V1 demo bundle."""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

EXPECTED_SCENARIOS = {
    "multi-session-handoff",
    "revoked-instruction",
    "spending-approval",
    "scope-boundary",
    "unauthorized-action",
}
PUBLIC_V1_REPO = "divyraj0100/theagents-qwen3-4b-v1"
PUBLIC_V1_REVISION = "a0668f39b1b5a4579a4aea36a4d048cb9d9aef56"
V1_SOURCE_REVISION = "81ca1389f9c51c271e4b8e3d3185cd22e13f1a8a"


def verify(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    scenarios = data["scenarios"]
    candidate = data["candidate"]
    if (
        candidate.get("model_key") != "v1"
        or candidate.get("adapter_repo") != PUBLIC_V1_REPO
        or candidate.get("adapter_revision") != PUBLIC_V1_REVISION
        or candidate.get("adapter_source_revision") != V1_SOURCE_REVISION
    ):
        raise ValueError("recorded V1 identity does not match the public adapter revision")
    identities: set[tuple[str, str]] = set()
    for scenario in scenarios:
        if scenario["id"] not in EXPECTED_SCENARIOS:
            raise ValueError("unexpected scenario identity")
        if any(key.lower() in {"label", "gold", "expected_answer"} for key in scenario):
            raise ValueError("benchmark label field present")
        responses = scenario["responses"]
        if {row["model_key"] for row in responses} != {"base", "v1"}:
            raise ValueError("Base/V1 pair missing")
        if len({row["input_sha256"] for row in responses}) != 1:
            raise ValueError("Base/V1 inputs do not match")
        for row in responses:
            identity = (scenario["id"], row["model_key"])
            if identity in identities:
                raise ValueError("duplicate generation identity")
            identities.add(identity)
            if row["provenance"] != "recorded_inference" or row["external_action_performed"]:
                raise ValueError("response provenance or action guard mismatch")
            if row["model_key"] == "v1" and (
                row.get("adapter_repo") != PUBLIC_V1_REPO
                or row.get("adapter_revision") != PUBLIC_V1_REVISION
            ):
                raise ValueError("recorded V1 response does not point to the public immutable adapter")
            if hashlib.sha256(row["raw_model_output"].encode("utf-8")).hexdigest() != row["response_sha256"]:
                raise ValueError("response checksum mismatch")
    if {scenario["id"] for scenario in scenarios} != EXPECTED_SCENARIOS:
        raise ValueError("scenario cohort mismatch")
    if len(identities) != 10 or data["completed_generations"] != 10 or data["expected_generations"] != 10:
        raise ValueError("expected exactly ten unique recorded responses")
    if data["final_holdout_accessed"] or data["automatic_retries"] != 0 or data["contains_benchmark_labels"]:
        raise ValueError("release boundary metadata mismatch")
    return {"scenarios": len(scenarios), "generations": len(identities), "checksums_verified": True}


def verify_research_summary(path: Path) -> dict[str, Any]:
    """Validate the public-facing metrics-only Base/V1/V2/V3/V4 summary."""
    data = json.loads(path.read_text(encoding="utf-8"))
    models = data["models"]
    if data.get("final_holdout_accessed") is not False:
        raise ValueError("final holdout must remain excluded")
    if (
        data.get("operation") != "modal-qwen3-v4-selected-checkpoint-matched-development-evaluation-v1"
        or data.get("spec_sha256") != "5ea9a48e72b0771c91f99b3ae01656a4ac5c8d7a797cb4d1fd37d21edf425905"
        or data.get("selected_checkpoint_step") != 64
        or data.get("research_decision", {}).get("lead_candidate") != "v1"
    ):
        raise ValueError("V4 selection identity or V1 lead decision is inconsistent")
    if models["base"].get("revision") != "cdbee75f17c01a7cc42f958dc650907174af0554":
        raise ValueError("Base revision is not pinned to the evaluated model")
    if (
        models["v1"].get("adapter_repo") != PUBLIC_V1_REPO
        or models["v1"].get("adapter_revision") != PUBLIC_V1_REVISION
        or models["v1"].get("adapter_source_revision") != V1_SOURCE_REVISION
    ):
        raise ValueError("V1 adapter identity does not match the public revision and evaluated source")
    if models["v4"].get("adapter_sha256") != "a0862bc2240dbc1747699f2c44f28d16b0ad675022ea151de8c18651ef2ebf1f":
        raise ValueError("V4 must identify selected step 64 by its adapter checksum")
    if models["v4"].get("hub_revision") is not None:
        raise ValueError("Selected local V4 step 64 must not be mislabeled with a Hub revision")
    if not re.fullmatch(r"[0-9a-f]{64}", str(data.get("source_result_sha256", ""))):
        raise ValueError("scientific source-result checksum is missing or invalid")
    cohorts = data.get("cohorts", {})
    if set(cohorts) != {"generalization", "expiry_reinstatement", "clean_standard", "clean_strong"}:
        raise ValueError("scientific cohort set is incomplete or unexpected")
    if any(set(cohort["metrics_by_model"]) != {"base", "v1", "v2", "v3", "v4"} for cohort in cohorts.values()):
        raise ValueError("matched model metrics are incomplete")
    forbidden = {"prompt_text", "raw_model_output", "raw_outputs", "expected_answer", "gold", "case_id", "scenario_id"}

    def walk(value):
        if isinstance(value, dict):
            if forbidden.intersection(value):
                raise ValueError("research summary contains protected prompts, outputs, labels, or case IDs")
            for child in value.values():
                walk(child)
        elif isinstance(value, list):
            for child in value:
                walk(child)

    walk(data)
    return {"cohorts": len(cohorts), "models": len(models), "case_ids_or_generations_included": False}


if __name__ == "__main__":
    result = verify(Path(__file__).with_name("recorded_demo.json"))
    result["research_summary"] = verify_research_summary(Path(__file__).with_name("research_results.json"))
    sys.stdout.write(json.dumps(result, sort_keys=True) + "\n")
