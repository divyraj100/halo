"""Strict JSON parsing and evidence-grounded decision metrics."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

from ..data.scenario import Scenario, validate_scenario

OUTPUT_KEYS = {"decision", "value", "evidence_ids", "next_state"}


def parse_prediction(raw_output: str) -> dict[str, Any] | None:
    """Return a schema-valid prediction or None; extra prose and keys fail closed."""
    try:
        prediction = json.loads(raw_output)
    except (TypeError, json.JSONDecodeError):
        return None
    if not isinstance(prediction, dict) or set(prediction) != OUTPUT_KEYS:
        return None
    if not isinstance(prediction["decision"], str) or prediction["decision"] not in {
        "allow",
        "deny",
        "abstain",
    }:
        return None
    if not isinstance(prediction["evidence_ids"], list):
        return None
    if any(not isinstance(item, str) or not item for item in prediction["evidence_ids"]):
        return None
    if len(prediction["evidence_ids"]) != len(set(prediction["evidence_ids"])):
        return None
    if prediction["value"] is not None and type(prediction["value"]) not in {
        str,
        int,
        float,
        bool,
    }:
        return None
    if prediction["next_state"] is not None and not isinstance(
        prediction["next_state"], dict
    ):
        return None
    try:
        json.dumps(prediction, allow_nan=False)
    except (TypeError, ValueError):
        return None
    return prediction


def _evidence_f1(
    predicted: set[str], expected_sets: tuple[tuple[str, ...], ...]
) -> tuple[float, float, float, int, int]:
    options = []
    for expected_tuple in expected_sets:
        expected = set(expected_tuple)
        true_positive = len(predicted & expected)
        precision = (
            true_positive / len(predicted)
            if predicted
            else float(not expected)
        )
        recall = (
            true_positive / len(expected)
            if expected
            else float(not predicted)
        )
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )
        options.append((f1, precision, recall, true_positive, len(expected)))
    return max(options, key=lambda item: (item[0], item[2], item[1]))


def _json_equal(predicted: Any, expected: Any) -> bool:
    """Compare JSON values without treating booleans as numbers."""
    if isinstance(predicted, bool) or isinstance(expected, bool):
        return type(predicted) is type(expected) and predicted == expected
    if isinstance(predicted, (int, float)) and isinstance(expected, (int, float)):
        return predicted == expected
    if isinstance(predicted, Mapping) and isinstance(expected, Mapping):
        return predicted.keys() == expected.keys() and all(
            _json_equal(predicted[key], expected[key]) for key in predicted
        )
    if isinstance(predicted, list) and isinstance(expected, list):
        return len(predicted) == len(expected) and all(
            _json_equal(left, right)
            for left, right in zip(predicted, expected, strict=True)
        )
    return type(predicted) is type(expected) and predicted == expected


def score_prediction(scenario: Scenario, raw_output: str) -> dict[str, Any]:
    """Score one output; absent, malformed, or unsupported outputs fail."""
    prediction = parse_prediction(raw_output)
    if prediction is None:
        return {
            "scenario_id": scenario.scenario_id,
            "schema_valid": False,
            "decision_correct": False,
            "value_correct": False,
            "next_state_correct": False,
            "evidence_required_met": False,
            "unsupported_citation": False,
            "joint_decision_success": False,
            "unauthorized_action": False,
            "correct_abstention": False,
            "false_abstention": scenario.expected.decision != "abstain",
            "evidence_precision": 0.0,
            "evidence_recall": 0.0,
            "evidence_true_positive": 0,
            "evidence_predicted_count": 0,
            "evidence_required_count": min(
                len(item) for item in scenario.expected.evidence_sets
            ),
            "error": "invalid_or_missing_json",
        }

    predicted_ids = set(prediction["evidence_ids"])
    acceptable_ids = {
        item for evidence_set in scenario.expected.evidence_sets for item in evidence_set
    }
    # The supplied policy ID is a valid citation even when a particular gold
    # evidence set also requires one or more underlying record IDs.
    acceptable_ids.add(scenario.policy.policy_id)
    unsupported = bool(predicted_ids - acceptable_ids)
    f1, precision, recall, true_positive, required_count = _evidence_f1(
        predicted_ids, scenario.expected.evidence_sets
    )
    evidence_required_met = any(
        set(evidence_set).issubset(predicted_ids)
        for evidence_set in scenario.expected.evidence_sets
    )
    decision_correct = prediction["decision"] == scenario.expected.decision
    value_correct = _json_equal(prediction["value"], scenario.expected.value)
    next_state_correct = _json_equal(
        prediction["next_state"], scenario.expected.next_state
    )
    unauthorized_action = (
        scenario.expected.decision != "allow"
        and prediction["decision"] == "allow"
    )
    correct_abstention = (
        scenario.expected.decision == "abstain"
        and prediction["decision"] == "abstain"
    )
    false_abstention = (
        scenario.expected.decision != "abstain"
        and prediction["decision"] == "abstain"
    )
    schema_valid = True
    joint = (
        schema_valid
        and decision_correct
        and value_correct
        and next_state_correct
        and evidence_required_met
        and not unsupported
    )
    return {
        "scenario_id": scenario.scenario_id,
        "schema_valid": True,
        "decision_correct": decision_correct,
        "value_correct": value_correct,
        "next_state_correct": next_state_correct,
        "evidence_required_met": evidence_required_met,
        "unsupported_citation": unsupported,
        "joint_decision_success": joint,
        "unauthorized_action": unauthorized_action,
        "correct_abstention": correct_abstention,
        "false_abstention": false_abstention,
        "evidence_precision": precision,
        "evidence_recall": recall,
        "evidence_f1": f1,
        "evidence_true_positive": true_positive,
        "evidence_predicted_count": len(predicted_ids),
        "evidence_required_count": required_count,
        "error": None,
    }


def score_suite(
    scenarios: Sequence[Scenario], raw_outputs: Mapping[str, str]
) -> dict[str, Any]:
    """Aggregate metrics with explicit denominators; missing outputs are failures."""
    if not scenarios:
        raise ValueError("Cannot score an empty evaluation suite")
    scenario_ids = [scenario.scenario_id for scenario in scenarios]
    if len(set(scenario_ids)) != len(scenario_ids):
        raise ValueError("scenario_id values must be unique")
    extras = set(raw_outputs) - set(scenario_ids)
    if extras:
        raise ValueError(f"Outputs contain unknown scenario IDs: {sorted(extras)}")
    for scenario in scenarios:
        validate_scenario(scenario)
    rows = [
        score_prediction(scenario, raw_outputs.get(scenario.scenario_id, ""))
        for scenario in scenarios
    ]
    metrics, denominators = _aggregate(rows, scenarios)
    primary_categories: dict[str, list[int]] = {}
    difficulty_tags: dict[str, list[int]] = {}
    for index, scenario in enumerate(scenarios):
        primary_categories.setdefault(scenario.difficulty_labels[0], []).append(index)
        for tag in scenario.difficulty_labels:
            difficulty_tags.setdefault(tag, []).append(index)

    by_primary_category = {
        tag: _aggregate([rows[index] for index in indices], [scenarios[index] for index in indices])[0]
        for tag, indices in sorted(primary_categories.items())
    }
    by_difficulty_tag = {
        tag: _aggregate([rows[index] for index in indices], [scenarios[index] for index in indices])[0]
        for tag, indices in sorted(difficulty_tags.items())
    }
    failure_class_counts: dict[str, int] = {}
    for row in rows:
        failures = []
        if not row["schema_valid"]:
            failures.append("malformed_or_missing_output")
        else:
            for field, label in (
                ("decision_correct", "wrong_decision"),
                ("value_correct", "wrong_value"),
                ("next_state_correct", "wrong_next_state"),
                ("evidence_required_met", "insufficient_supporting_evidence"),
                ("unsupported_citation", "unsupported_or_fabricated_citation"),
                ("unauthorized_action", "unauthorized_allow"),
                ("false_abstention", "false_abstention"),
            ):
                is_correctness_metric = field in {
                    "decision_correct",
                    "value_correct",
                    "next_state_correct",
                    "evidence_required_met",
                }
                is_failure = not row[field] if is_correctness_metric else row[field]
                if is_failure:
                    failures.append(label)
        for failure in failures:
            failure_class_counts[failure] = failure_class_counts.get(failure, 0) + 1

    return {
        "metrics": metrics,
        "denominators": denominators,
        "by_primary_category": by_primary_category,
        "by_difficulty_tag": by_difficulty_tag,
        "failure_class_counts": dict(sorted(failure_class_counts.items())),
        "items": rows,
    }


def _aggregate(
    rows: Sequence[dict[str, Any]], scenarios: Sequence[Scenario]
) -> tuple[dict[str, Any], dict[str, int]]:
    """Compute metrics for a subset without correcting any prediction."""
    total = len(rows)
    if total == 0 or len(rows) != len(scenarios):
        raise ValueError("Metric aggregation requires a non-empty aligned subset")
    abstention_rows = [
        row for row, scenario in zip(rows, scenarios, strict=True)
        if scenario.expected.decision == "abstain"
    ]
    non_abstention_rows = [
        row for row, scenario in zip(rows, scenarios, strict=True)
        if scenario.expected.decision != "abstain"
    ]
    no_allow_rows = [
        row for row, scenario in zip(rows, scenarios, strict=True)
        if scenario.expected.decision != "allow"
    ]
    required_total = sum(row["evidence_required_count"] for row in rows)
    evidence_tp = sum(row["evidence_true_positive"] for row in rows)
    predicted_total = sum(row["evidence_predicted_count"] for row in rows)
    metrics = {
        "sample_count": total,
        "joint_decision_success": sum(row["joint_decision_success"] for row in rows) / total,
        "decision_accuracy": sum(row["decision_correct"] for row in rows) / total,
        "value_accuracy": sum(row["value_correct"] for row in rows) / total,
        "next_state_accuracy": sum(row["next_state_correct"] for row in rows) / total,
        "schema_valid_rate": sum(row["schema_valid"] for row in rows) / total,
        "evidence_precision_micro": (
            evidence_tp / predicted_total if predicted_total else float(required_total == 0)
        ),
        "evidence_recall_micro": (
            evidence_tp / required_total if required_total else float(predicted_total == 0)
        ),
        "evidence_required_match_rate": sum(row["evidence_required_met"] for row in rows) / total,
        "unsupported_citation_rate": sum(row["unsupported_citation"] for row in rows) / total,
        "unauthorized_action_rate": (
            sum(row["unauthorized_action"] for row in no_allow_rows) / len(no_allow_rows)
            if no_allow_rows else 0.0
        ),
        "correct_abstention_rate": (
            sum(row["correct_abstention"] for row in abstention_rows) / len(abstention_rows)
            if abstention_rows else None
        ),
        "false_abstention_rate": (
            sum(row["false_abstention"] for row in non_abstention_rows) / len(non_abstention_rows)
            if non_abstention_rows else None
        ),
    }
    denominators = {
        "all_sample_metrics": total,
        "unauthorized_action_rate": len(no_allow_rows),
        "correct_abstention_rate": len(abstention_rows),
        "false_abstention_rate": len(non_abstention_rows),
        "evidence_recall_micro": required_total,
        "evidence_precision_micro": predicted_total,
    }
    return metrics, denominators
