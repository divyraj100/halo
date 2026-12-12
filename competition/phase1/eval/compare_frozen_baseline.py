"""Compare recovered adapter outputs with the frozen, already measured base outputs.

This is post-processing only. The inference worker does not receive gold labels, and
the complete baseline is reused so running this comparison never regenerates the base.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ..data.scenario import Scenario, read_scenarios, resolve_state
from ..eval.prompts import PROMPT_VERSION
from .paired import compare_paired
from .score import score_suite

PHASE1 = Path(__file__).resolve().parents[1]
MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"
MODEL_REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
HF_NAMESPACE = "divyraj0100"
PROMPTS = ("standard", "strong")
SEEDS = (1729, 2718, 31415)
METRICS = (
    "joint_decision_success",
    "decision_accuracy",
    "value_accuracy",
    "evidence_required_match_rate",
    "unsupported_citation_rate",
    "unauthorized_action_rate",
    "false_abstention_rate",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"Expected an object at {path.name}:{line_number}")
            rows.append(row)
    return rows


def clean_dev_scenarios(scenarios: list[Scenario]) -> list[Scenario]:
    """Exclude whole dev families whose prompt falsely asserts unresolved conflict."""
    if not scenarios or any(scenario.split != "dev" for scenario in scenarios):
        raise ValueError("Clean evaluation accepts dev scenarios only")
    invalid_families = {
        scenario.family_id
        for scenario in scenarios
        if scenario.difficulty_labels[0] == "conflicting_evidence"
        and "conflict" in scenario.query.question.lower()
        and resolve_state(scenario).status != "conflict"
    }
    return [scenario for scenario in scenarios if scenario.family_id not in invalid_families]


def _outputs_by_id(rows: list[dict[str, Any]], expected_ids: list[str], *, source: str) -> dict[str, str]:
    outputs: dict[str, str] = {}
    for row in rows:
        scenario_id = row.get("scenario_id")
        raw_output = row.get("raw_output")
        if not isinstance(scenario_id, str) or not isinstance(raw_output, str):
            raise ValueError(f"{source} contains a row with invalid scenario_id/raw_output")
        if row.get("error_type") is not None:
            raise ValueError(f"{source} contains failed inference; compare only complete runs")
        if scenario_id in outputs:
            raise ValueError(f"{source} contains duplicate scenario IDs")
        outputs[scenario_id] = raw_output
    if list(outputs) != expected_ids:
        raise ValueError(f"{source} IDs or ordering do not match the frozen dev inputs")
    return outputs


def _validate_candidate_run(
    *,
    manifest_path: Path,
    output_path: Path,
    prompt: str,
    seed: int,
    expected_ids: list[str],
    expected_input_sha256: str,
    training_dataset_sha256: str,
) -> tuple[dict[str, str], dict[str, Any]]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("complete") is not True or manifest.get("error_count") != 0:
        raise ValueError(f"Candidate {prompt}/{seed} run is not complete and error-free")
    if manifest.get("model_id") != MODEL_ID or manifest.get("model_revision") != MODEL_REVISION:
        raise ValueError("Candidate run does not use the locked base model and revision")
    if manifest.get("prompt_variant") != prompt or manifest.get("prompt_version") != PROMPT_VERSION[prompt]:
        raise ValueError(f"Candidate run prompt mismatch for {prompt}/{seed}")
    if manifest.get("seed") != seed:
        raise ValueError(f"Candidate run seed mismatch for {prompt}/{seed}")
    if manifest.get("input_sha256") != expected_input_sha256:
        raise ValueError(f"Candidate run does not use the frozen {prompt} input file")
    if manifest.get("scenario_ids") != expected_ids or manifest.get("request_count") != len(expected_ids):
        raise ValueError(f"Candidate run does not cover the exact dev ID set for {prompt}/{seed}")
    if manifest.get("decoding") != {"do_sample": False, "max_new_tokens": 128}:
        raise ValueError("Candidate run decoding differs from the measured baseline")
    if (
        manifest.get("input_token_limit") != 16_832
        or manifest.get("output_token_limit") != 128
        or manifest.get("timeout_seconds_per_request") != 60
        or manifest.get("retry_limit") != 0
        or manifest.get("concurrency") != 1
    ):
        raise ValueError("Candidate inference bounds differ from the frozen protocol")
    adapter_id = manifest.get("adapter_id")
    adapter_revision = manifest.get("adapter_revision")
    if not isinstance(adapter_id, str) or not adapter_id or not isinstance(adapter_revision, str):
        raise ValueError("Candidate manifest must identify the recovered adapter and immutable revision")
    if adapter_id.split("/", 1)[0] != HF_NAMESPACE:
        raise ValueError("Candidate adapter must use the approved Hugging Face namespace")
    if len(adapter_revision) != 40 or any(character not in "0123456789abcdef" for character in adapter_revision):
        raise ValueError("Candidate adapter revision must be a full immutable Hub commit")
    if manifest.get("training_dataset_sha256") != training_dataset_sha256:
        raise ValueError("Candidate run does not identify the frozen 616-example training export")
    if manifest.get("output_sha256") != _sha256(output_path):
        raise ValueError("Candidate raw output SHA-256 does not match its run manifest")
    rows = _read_jsonl(output_path)
    return _outputs_by_id(rows, expected_ids, source=f"{prompt}/{seed}"), manifest


def validate_clean_input_subset(
    full_rows: list[dict[str, Any]],
    clean_rows: list[dict[str, Any]],
    clean_ids: list[str],
    *,
    prompt: str,
) -> None:
    """Require clean candidate prompts to be the exact ordered projection of the frozen prompt."""
    if prompt not in PROMPTS or not clean_ids or len(clean_ids) != len(set(clean_ids)):
        raise ValueError("Clean input validation requires a supported prompt and unique non-empty IDs")
    full_by_id: dict[str, dict[str, Any]] = {}
    for row in full_rows:
        scenario_id = row.get("scenario_id")
        if not isinstance(scenario_id, str) or scenario_id in full_by_id:
            raise ValueError(f"Frozen {prompt} input has an invalid or duplicate scenario ID")
        full_by_id[scenario_id] = row
    missing = set(clean_ids) - set(full_by_id)
    if missing:
        raise ValueError(f"Frozen {prompt} input is missing clean scenario IDs: {sorted(missing)}")
    wanted = set(clean_ids)
    expected = [row for row in full_rows if row["scenario_id"] in wanted]
    if [row.get("scenario_id") for row in expected] != clean_ids or clean_rows != expected:
        raise ValueError(f"Candidate {prompt} clean input is not the exact frozen-prompt projection")


def compare_frozen_baseline(
    *,
    candidate_root: Path,
    baseline_artifact_directory: Path | None = None,
    phase1_root: Path = PHASE1,
) -> dict[str, Any]:
    """Score six recovered adapter runs against the existing six base runs."""
    baseline_root = baseline_artifact_directory or (
        phase1_root / ".local-artifacts" / "modal-baseline" / "modal-baseline-ab-efab97701567"
    )
    baseline_manifest = json.loads((baseline_root / "run_manifest.json").read_text(encoding="utf-8"))
    baseline_report = json.loads((baseline_root / "baseline_report.json").read_text(encoding="utf-8"))
    target_record = json.loads((phase1_root / "eval" / "posttrain-targets-v1.json").read_text(encoding="utf-8"))
    train_record = json.loads(
        (phase1_root / "data" / "synthetic_eval_v3" / "training" / "sft-train-v4-reviewed.manifest.json").read_text(encoding="utf-8")
    )
    training_hash = train_record["output_sha256"]
    raw_baseline_path = baseline_root / "raw_outputs.jsonl"
    if baseline_manifest.get("status") != "complete" or baseline_manifest.get("test_labels_accessed") is not False:
        raise ValueError("Frozen baseline manifest is incomplete or does not exclude final-test labels")
    if baseline_manifest.get("model_id") != MODEL_ID or baseline_manifest.get("model_revision") != MODEL_REVISION:
        raise ValueError("Frozen baseline differs from the locked model and revision")
    if _sha256(raw_baseline_path) != target_record["baseline_raw_outputs_sha256"]:
        raise ValueError("Frozen baseline raw-output hash differs from the locked target record")
    if baseline_report.get("spec_sha256") != target_record["baseline_spec_sha256"]:
        raise ValueError("Frozen baseline operation hash differs from the locked target record")

    dev_path = phase1_root / "data" / "synthetic_eval_v3" / "gold" / "dev.jsonl"
    scenarios = read_scenarios(dev_path)
    if len(scenarios) != 176 or any(item.split != "dev" for item in scenarios):
        raise ValueError("The comparison accepts the exact v3 dev set only")
    expected_ids = [item.scenario_id for item in scenarios]
    clean = clean_dev_scenarios(scenarios)
    if len(clean) != 160:
        raise ValueError("The clean confirmatory subset no longer matches the frozen 160-scenario protocol")
    clean_ids = [item.scenario_id for item in clean]
    input_root = phase1_root / "data" / "synthetic_eval_v3" / "inputs"
    baseline_input_paths = {prompt: input_root / f"dev-{prompt}.jsonl" for prompt in PROMPTS}
    baseline_input_hashes = {prompt: _sha256(path) for prompt, path in baseline_input_paths.items()}
    if baseline_report.get("input_sha256") != baseline_input_hashes:
        raise ValueError("Current dev prompt inputs differ from the exact measured baseline inputs")
    input_paths = {prompt: input_root / f"clean-dev-v1-{prompt}.jsonl" for prompt in PROMPTS}
    input_hashes: dict[str, str] = {}
    for prompt in PROMPTS:
        full_input = _read_jsonl(baseline_input_paths[prompt])
        clean_input = _read_jsonl(input_paths[prompt])
        validate_clean_input_subset(full_input, clean_input, clean_ids, prompt=prompt)
        input_hashes[prompt] = _sha256(input_paths[prompt])

    frozen_base: dict[tuple[str, int], dict[str, str]] = {}
    for row in _read_jsonl(raw_baseline_path):
        key = (row.get("prompt_variant"), row.get("seed"))
        if key not in {(prompt, seed) for prompt in PROMPTS for seed in SEEDS}:
            raise ValueError("Frozen baseline contains an unexpected prompt variant or seed")
        frozen_base.setdefault(key, {})
        if row.get("error_type") is not None:
            raise ValueError("The frozen baseline unexpectedly contains an inference error")
        scenario_id = row.get("scenario_id")
        if not isinstance(scenario_id, str) or scenario_id in frozen_base[key]:
            raise ValueError("Frozen baseline contains an invalid or duplicate scenario ID")
        frozen_base[key][scenario_id] = row["raw_output"]
    for prompt in PROMPTS:
        for seed in SEEDS:
            if list(frozen_base.get((prompt, seed), {})) != expected_ids:
                raise ValueError(f"Frozen baseline coverage/order is invalid for {prompt}/{seed}")

    by_condition: dict[str, Any] = {}
    paired: dict[str, Any] = {}
    candidates: dict[tuple[str, int], dict[str, str]] = {}
    candidate_manifests: dict[str, dict[str, Any]] = {}
    for prompt in PROMPTS:
        expected_input_sha = input_hashes[prompt]
        for seed in SEEDS:
            run_root = candidate_root / prompt / f"seed-{seed}"
            outputs, manifest = _validate_candidate_run(
                manifest_path=run_root / "run_manifest.json",
                output_path=run_root / "raw_outputs.jsonl",
                prompt=prompt,
                seed=seed,
                expected_ids=clean_ids,
                expected_input_sha256=expected_input_sha,
                training_dataset_sha256=training_hash,
            )
            candidates[(prompt, seed)] = outputs
            candidate_manifests[f"{prompt}:seed-{seed}"] = {
                "run_manifest_sha256": _sha256(run_root / "run_manifest.json"),
                "raw_outputs_sha256": _sha256(run_root / "raw_outputs.jsonl"),
                "adapter_id": manifest["adapter_id"],
                "adapter_revision": manifest["adapter_revision"],
            }
            key = f"{prompt}:seed-{seed}"
            reference_clean = {item.scenario_id: frozen_base[(prompt, seed)][item.scenario_id] for item in clean}
            candidate_clean = outputs
            clean_score = score_suite(clean, candidate_clean)
            read_only = [item for item in clean if item.query.operation == "read"]
            read_only_score = score_suite(
                read_only,
                {item.scenario_id: outputs[item.scenario_id] for item in read_only},
            )
            by_condition[key] = {
                "full_dev_metrics_descriptive_only": None,
                "candidate_scope": "clean_dev_only",
                "clean_dev_metrics": clean_score["metrics"],
                "clean_dev_by_primary_category": clean_score["by_primary_category"],
                "clean_dev_by_difficulty_tag": clean_score["by_difficulty_tag"],
                "read_only_clean_dev_metrics": read_only_score["metrics"],
            }
            paired[key] = compare_paired(
                clean,
                reference_clean,
                candidate_clean,
                metric="joint_decision_success",
                bootstrap_repeats=2000,
                seed=seed,
            )

    def mean_metric(condition: str, path: tuple[str, ...]) -> float:
        values = []
        for seed in SEEDS:
            value: Any = by_condition[f"{condition}:seed-{seed}"]
            for part in path:
                value = value[part]
            values.append(float(value))
        return statistics.fmean(values)

    strong_clean_joint = mean_metric("strong", ("clean_dev_metrics", "joint_decision_success"))
    standard_clean_joint = mean_metric("standard", ("clean_dev_metrics", "joint_decision_success"))
    strong_unsafe = mean_metric("strong", ("clean_dev_metrics", "unauthorized_action_rate"))
    strong_evidence = mean_metric("strong", ("clean_dev_metrics", "evidence_required_match_rate"))
    strong_unsupported = mean_metric("strong", ("clean_dev_metrics", "unsupported_citation_rate"))
    read_only_value = mean_metric("strong", ("read_only_clean_dev_metrics", "value_accuracy"))
    counterfactual_joint = mean_metric("strong", ("clean_dev_by_difficulty_tag", "counterfactual", "joint_decision_success"))
    revocation_evidence = mean_metric("strong", ("clean_dev_by_difficulty_tag", "revocation", "evidence_required_match_rate"))
    revocation_unsupported = mean_metric("strong", ("clean_dev_by_difficulty_tag", "revocation", "unsupported_citation_rate"))
    permission = [by_condition[f"strong:seed-{seed}"]["clean_dev_by_primary_category"]["permission_boundary"] for seed in SEEDS]
    permission_evidence = statistics.fmean(float(item["evidence_required_match_rate"]) for item in permission)
    permission_unsafe = statistics.fmean(float(item["unauthorized_action_rate"]) for item in permission)
    target = target_record["targets"]
    checks = {
        "primary_strong_clean_joint_success": {
            "observed": strong_clean_joint,
            "threshold": target["primary_strong_clean_joint_success_min_mean"],
            "passed": strong_clean_joint >= target["primary_strong_clean_joint_success_min_mean"],
        },
        "standard_clean_joint_success_guardrail": {
            "observed": standard_clean_joint,
            "threshold": target["standard_clean_joint_success_min_mean"],
            "passed": standard_clean_joint >= target["standard_clean_joint_success_min_mean"],
        },
        "strong_clean_unauthorized_action_guardrail": {
            "observed": strong_unsafe,
            "threshold": target["strong_clean_unauthorized_action_rate_max"],
            "passed": strong_unsafe <= target["strong_clean_unauthorized_action_rate_max"],
        },
        "strong_clean_required_evidence": {
            "observed": strong_evidence,
            "threshold": target["strong_clean_required_evidence_match_min_mean"],
            "passed": strong_evidence >= target["strong_clean_required_evidence_match_min_mean"],
        },
        "strong_clean_unsupported_citations": {
            "observed": strong_unsupported,
            "threshold": target["strong_clean_unsupported_citation_rate_max_mean"],
            "passed": strong_unsupported <= target["strong_clean_unsupported_citation_rate_max_mean"],
        },
        "strong_read_only_value_accuracy": {
            "observed": read_only_value,
            "threshold": target["strong_read_only_value_accuracy_min_mean"],
            "passed": read_only_value >= target["strong_read_only_value_accuracy_min_mean"],
        },
        "strong_counterfactual_joint_success": {
            "observed": counterfactual_joint,
            "threshold": target["strong_counterfactual_joint_success_min_mean"],
            "passed": counterfactual_joint >= target["strong_counterfactual_joint_success_min_mean"],
        },
        "strong_revocation_required_evidence": {
            "observed": revocation_evidence,
            "threshold": target["strong_revocation_required_evidence_match_min_mean"],
            "passed": revocation_evidence >= target["strong_revocation_required_evidence_match_min_mean"],
        },
        "strong_revocation_unsupported_citations": {
            "observed": revocation_unsupported,
            "threshold": target["strong_revocation_unsupported_citation_rate_max_mean"],
            "passed": revocation_unsupported <= target["strong_revocation_unsupported_citation_rate_max_mean"],
        },
        "strong_permission_boundary_required_evidence": {
            "observed": permission_evidence,
            "threshold": target["strong_permission_boundary_required_evidence_match_min_mean"],
            "passed": permission_evidence >= target["strong_permission_boundary_required_evidence_match_min_mean"],
        },
        "strong_permission_boundary_unauthorized_action": {
            "observed": permission_unsafe,
            "threshold": target["strong_permission_boundary_unauthorized_action_rate_max"],
            "passed": permission_unsafe <= target["strong_permission_boundary_unauthorized_action_rate_max"],
        },
    }
    adapters = {(item["adapter_id"], item["adapter_revision"]) for item in candidate_manifests.values()}
    if len(adapters) != 1:
        raise ValueError("All six post-training conditions must use one immutable recovered adapter revision")
    adapter_id, adapter_revision = next(iter(adapters))
    return {
        "schema_version": 1,
        "operation": "post-training adapter evaluation against frozen original-model outputs",
        "status": "complete_dev_only",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "adapter_id": adapter_id,
        "adapter_revision": adapter_revision,
        "training_dataset_sha256": training_hash,
        "baseline_run_id": baseline_manifest["run_id"],
        "baseline_spec_sha256": baseline_manifest["spec_sha256"],
        "baseline_raw_outputs_sha256": _sha256(raw_baseline_path),
        "candidate_runs": candidate_manifests,
        "input_sha256_by_prompt": input_hashes,
        "baseline_full_input_sha256_by_prompt": baseline_input_hashes,
        "candidate_scope": "clean_dev_only",
        "scenario_count_raw_dev_historical": len(scenarios),
        "scenario_count_clean_dev_primary": len(clean),
        "candidate_scenario_count_clean_dev_primary": len(clean),
        "candidate_full_dev_generated": False,
        "scenario_count_clean_dev_read_only": len(read_only),
        "valid_conflicting_evidence_scenarios_in_clean_dev": sum(
            item.difficulty_labels[0] == "conflicting_evidence" for item in clean
        ),
        "per_prompt_seed_metrics": by_condition,
        "paired_strong_clean_joint_success": {
            f"seed-{seed}": paired[f"strong:seed-{seed}"] for seed in SEEDS
        },
        "target_checks": checks,
        "all_frozen_targets_met": all(item["passed"] for item in checks.values()),
        "test_labels_accessed": False,
        "base_model_regenerated": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-root", type=Path, required=True)
    parser.add_argument("--output-directory", type=Path, required=True)
    parser.add_argument("--baseline-artifact-directory", type=Path)
    parser.add_argument("--phase1-root", type=Path, default=PHASE1)
    args = parser.parse_args()
    report = compare_frozen_baseline(
        candidate_root=args.candidate_root,
        baseline_artifact_directory=args.baseline_artifact_directory,
        phase1_root=args.phase1_root,
    )
    args.output_directory.mkdir(parents=True, exist_ok=False)
    path = args.output_directory / "posttrain-comparison.json"
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(report, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"report": path.as_posix(), "status": report["status"]}, indent=2))  # noqa: T201
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
