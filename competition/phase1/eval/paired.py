"""Paired run comparison with deterministic family/source-cluster bootstrap intervals."""

from __future__ import annotations

import math
import random
from collections import defaultdict
from collections.abc import Mapping, Sequence

from ..data.scenario import Scenario, validate_scenario
from ..data.splits import validate_group_isolation
from .score import score_prediction


SUPPORTED_METRICS = {
    "joint_decision_success",
    "decision_accuracy",
    "value_accuracy",
    "schema_valid_rate",
    "next_state_accuracy",
    "evidence_required_match_rate",
    "unsupported_citation_rate",
    "evidence_precision_micro",
    "evidence_recall_micro",
    "unauthorized_action_rate",
    "correct_abstention_rate",
    "false_abstention_rate",
}


def _clusters(scenarios: Sequence[Scenario]) -> list[list[int]]:
    parents = list(range(len(scenarios)))

    def find(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    def union(left: int, right: int) -> None:
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            parents[right_root] = left_root

    first_for_group: dict[tuple[str, str], int] = {}
    for index, scenario in enumerate(scenarios):
        keys = [("family", scenario.family_id)]
        if scenario.source_group:
            keys.append(("source", scenario.source_group))
        for key in keys:
            if key in first_for_group:
                union(index, first_for_group[key])
            else:
                first_for_group[key] = index
    groups: dict[int, list[int]] = defaultdict(list)
    for index in range(len(scenarios)):
        groups[find(index)].append(index)
    return list(groups.values())


def _aggregate(
    metric: str, scenarios: Sequence[Scenario], rows: Sequence[dict]
) -> float | None:
    if not rows:
        return None
    if metric in {
        "joint_decision_success",
        "decision_accuracy",
        "value_accuracy",
        "schema_valid_rate",
        "next_state_accuracy",
        "evidence_required_match_rate",
        "unsupported_citation_rate",
    }:
        field = {
            "joint_decision_success": "joint_decision_success",
            "decision_accuracy": "decision_correct",
            "value_accuracy": "value_correct",
            "schema_valid_rate": "schema_valid",
            "next_state_accuracy": "next_state_correct",
            "evidence_required_match_rate": "evidence_required_met",
            "unsupported_citation_rate": "unsupported_citation",
        }[metric]
        return sum(row[field] for row in rows) / len(rows)
    if metric == "unauthorized_action_rate":
        selected = [
            row
            for row, scenario in zip(rows, scenarios, strict=True)
            if scenario.expected.decision != "allow"
        ]
        return (
            sum(row["unauthorized_action"] for row in selected) / len(selected)
            if selected
            else None
        )
    if metric == "correct_abstention_rate":
        selected = [
            row
            for row, scenario in zip(rows, scenarios, strict=True)
            if scenario.expected.decision == "abstain"
        ]
        return (
            sum(row["correct_abstention"] for row in selected) / len(selected)
            if selected
            else None
        )
    if metric == "false_abstention_rate":
        selected = [
            row
            for row, scenario in zip(rows, scenarios, strict=True)
            if scenario.expected.decision != "abstain"
        ]
        return (
            sum(row["false_abstention"] for row in selected) / len(selected)
            if selected
            else None
        )
    if metric == "evidence_precision_micro":
        predicted = sum(row["evidence_predicted_count"] for row in rows)
        return (
            sum(row["evidence_true_positive"] for row in rows) / predicted
            if predicted
            else 1.0
        )
    if metric == "evidence_recall_micro":
        required = sum(row["evidence_required_count"] for row in rows)
        return (
            sum(row["evidence_true_positive"] for row in rows) / required
            if required
            else 1.0
        )
    raise ValueError(f"Unsupported metric: {metric}")


def compare_paired(
    scenarios: Sequence[Scenario],
    reference_outputs: Mapping[str, str],
    candidate_outputs: Mapping[str, str],
    *,
    metric: str = "joint_decision_success",
    bootstrap_repeats: int = 2000,
    seed: int = 17,
) -> dict:
    """Compare two conditions on identical examples; resample whole related groups."""
    if metric not in SUPPORTED_METRICS:
        raise ValueError(f"Unsupported metric: {metric}")
    if not scenarios or bootstrap_repeats < 1:
        raise ValueError("A non-empty suite and positive bootstrap count are required")
    if len({scenario.scenario_id for scenario in scenarios}) != len(scenarios):
        raise ValueError("scenario_id values must be unique")
    for scenario in scenarios:
        validate_scenario(scenario)
    validate_group_isolation(scenarios)
    expected_ids = {scenario.scenario_id for scenario in scenarios}
    for outputs in (reference_outputs, candidate_outputs):
        if set(outputs) - expected_ids:
            raise ValueError("Each run must use the same suite without unknown IDs")

    reference_rows = [
        score_prediction(item, reference_outputs.get(item.scenario_id, ""))
        for item in scenarios
    ]
    candidate_rows = [
        score_prediction(item, candidate_outputs.get(item.scenario_id, ""))
        for item in scenarios
    ]
    reference_value = _aggregate(metric, scenarios, reference_rows)
    candidate_value = _aggregate(metric, scenarios, candidate_rows)
    if reference_value is None or candidate_value is None:
        raise ValueError(f"Metric {metric} has no eligible examples")

    groups = _clusters(scenarios)
    rng = random.Random(seed)
    differences = []
    for _ in range(bootstrap_repeats):
        sampled_indices = [
            index
            for group_index in (
                rng.randrange(len(groups)) for _ in range(len(groups))
            )
            for index in groups[group_index]
        ]
        sampled_scenarios = [scenarios[index] for index in sampled_indices]
        reference_sample = [reference_rows[index] for index in sampled_indices]
        candidate_sample = [candidate_rows[index] for index in sampled_indices]
        reference_rate = _aggregate(metric, sampled_scenarios, reference_sample)
        candidate_rate = _aggregate(metric, sampled_scenarios, candidate_sample)
        if reference_rate is not None and candidate_rate is not None:
            differences.append(candidate_rate - reference_rate)
    if not differences:
        raise ValueError("Bootstrap produced no eligible samples")
    differences.sort()
    low_index = max(0, math.floor(0.025 * (len(differences) - 1)))
    high_index = min(
        len(differences) - 1, math.ceil(0.975 * (len(differences) - 1))
    )
    delta = candidate_value - reference_value
    return {
        "metric": metric,
        "reference_rate": reference_value,
        "candidate_rate": candidate_value,
        "paired_delta": delta,
        "paired_delta_percentage_points": 100 * delta,
        "cluster_bootstrap_95_ci": [
            differences[low_index],
            differences[high_index],
        ],
        "cluster_bootstrap_95_ci_percentage_points": [
            100 * differences[low_index],
            100 * differences[high_index],
        ],
        "sample_count": len(scenarios),
        "cluster_count": len(groups),
        "bootstrap_repeats": bootstrap_repeats,
        "seed": seed,
        "direction": "candidate minus reference; positive is higher for rate metrics",
    }
