"""Versioned scenario contracts and deterministic evidence-state labels."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Mapping


SCHEMA_VERSION = 1
Decision = Literal["allow", "deny", "abstain"]
EventAction = Literal["set", "revoke"]
JsonScalar = str | int | float | bool | None


@dataclass(frozen=True)
class EvidenceEvent:
    record_id: str
    recorded_at: str
    effective_from: str
    effective_until: str | None
    actor_role: str
    authority_rank: int
    scope: str
    action_type: EventAction
    target_entity: str
    value: JsonScalar = None
    status: Literal["approved", "proposed"] = "approved"
    revokes: tuple[str, ...] = ()
    source_reference: str = ""


@dataclass(frozen=True)
class Query:
    question: str
    as_of: str
    scope: str
    target_entity: str
    requester_role: str
    operation: Literal["read", "bounded_request"]
    requested_value: JsonScalar = None


@dataclass(frozen=True)
class Policy:
    policy_id: str
    authorized_roles: tuple[str, ...]
    revocation_roles: tuple[str, ...]
    precedence: str = "authority_then_scope_then_effective_time_then_recorded_time"
    scope_rule: str = "exact_scope_then_global"
    bounded_rule: str = "requested_value_must_not_exceed_resolved_limit"


@dataclass(frozen=True)
class Expected:
    decision: Decision
    value: JsonScalar
    evidence_sets: tuple[tuple[str, ...], ...]
    next_state: Mapping[str, JsonScalar] | None = None


@dataclass(frozen=True)
class Scenario:
    scenario_id: str
    family_id: str
    domain: str
    split: Literal["train", "dev", "test"]
    records: tuple[EvidenceEvent, ...]
    query: Query
    policy: Policy
    expected: Expected
    difficulty_labels: tuple[str, ...]
    source_group: str | None = None
    schema_version: int = SCHEMA_VERSION


@dataclass(frozen=True)
class ResolvedState:
    status: Literal["resolved", "missing", "conflict"]
    value: JsonScalar
    evidence_ids: tuple[str, ...]


def _parse_time(value: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except (TypeError, ValueError) as error:
        raise ValueError(f"Invalid ISO-8601 timestamp: {value!r}") from error
    if parsed.tzinfo is None:
        raise ValueError(f"Timestamp must include a timezone: {value!r}")
    return parsed.astimezone(timezone.utc)


def _is_json_scalar(value: Any) -> bool:
    if value is None or type(value) in {str, int, bool}:
        return True
    return type(value) is float and math.isfinite(value)


def validate_scenario(scenario: Scenario) -> None:
    """Raise ValueError when a scenario is malformed or leaks invalid labels."""
    if scenario.schema_version != SCHEMA_VERSION:
        raise ValueError(f"Unsupported schema_version: {scenario.schema_version}")
    if not scenario.scenario_id or not scenario.family_id or not scenario.domain:
        raise ValueError("scenario_id, family_id, and domain must be non-empty")
    if scenario.split not in {"train", "dev", "test"}:
        raise ValueError(f"Unsupported split: {scenario.split}")
    if (
        not scenario.query.question.strip()
        or not scenario.query.target_entity
        or not scenario.query.scope
        or not scenario.query.requester_role
    ):
        raise ValueError("A query needs question, target_entity, scope, and requester_role")
    _parse_time(scenario.query.as_of)
    if scenario.query.operation not in {"read", "bounded_request"}:
        raise ValueError(f"Unsupported operation: {scenario.query.operation}")
    if scenario.query.operation == "bounded_request":
        if type(scenario.query.requested_value) is not int:
            raise ValueError("bounded_request requested_value must be an integer")

    if not scenario.policy.policy_id:
        raise ValueError("policy_id must be non-empty")
    if scenario.policy.precedence != "authority_then_scope_then_effective_time_then_recorded_time":
        raise ValueError(f"Unsupported precedence: {scenario.policy.precedence}")
    if scenario.policy.scope_rule != "exact_scope_then_global":
        raise ValueError(f"Unsupported scope_rule: {scenario.policy.scope_rule}")

    record_ids: set[str] = set()
    for record in scenario.records:
        if not record.record_id or record.record_id in record_ids:
            raise ValueError(f"Missing or duplicate record_id: {record.record_id!r}")
        record_ids.add(record.record_id)
        if (
            not record.actor_role
            or not record.scope
            or not record.target_entity
            or not record.source_reference
        ):
            raise ValueError(f"Incomplete event metadata: {record.record_id}")
        if type(record.authority_rank) is not int or record.authority_rank < 0:
            raise ValueError(f"Invalid authority_rank: {record.record_id}")
        _parse_time(record.recorded_at)
        effective_from = _parse_time(record.effective_from)
        if record.effective_until is not None:
            effective_until = _parse_time(record.effective_until)
            if effective_until <= effective_from:
                raise ValueError(f"Invalid effective interval: {record.record_id}")
        if record.status not in {"approved", "proposed"}:
            raise ValueError(f"Invalid event status: {record.record_id}")
        if record.action_type == "set":
            if record.value is None or not _is_json_scalar(record.value) or record.revokes:
                raise ValueError(f"Invalid set event: {record.record_id}")
        elif record.action_type == "revoke":
            if record.value is not None or not record.revokes:
                raise ValueError(f"Invalid revocation event: {record.record_id}")
        else:
            raise ValueError(f"Invalid action_type: {record.record_id}")
    available_ids = record_ids | {scenario.policy.policy_id}
    if scenario.expected.decision not in {"allow", "deny", "abstain"}:
        raise ValueError(f"Invalid expected decision: {scenario.scenario_id}")
    if not _is_json_scalar(scenario.expected.value):
        raise ValueError(f"Expected value must be a JSON scalar: {scenario.scenario_id}")
    if not scenario.expected.evidence_sets:
        raise ValueError(f"At least one acceptable evidence set is required: {scenario.scenario_id}")
    for evidence_set in scenario.expected.evidence_sets:
        if len(evidence_set) != len(set(evidence_set)):
            raise ValueError(f"Duplicate expected evidence ID: {scenario.scenario_id}")
        unknown = set(evidence_set) - available_ids
        if unknown:
            raise ValueError(f"Unknown expected evidence IDs: {sorted(unknown)}")
    if scenario.expected.next_state is not None:
        try:
            json.dumps(scenario.expected.next_state, allow_nan=False)
        except (TypeError, ValueError) as error:
            raise ValueError(f"Invalid expected next_state: {scenario.scenario_id}") from error


def scenario_payload(scenario: Scenario) -> dict[str, Any]:
    """Return the complete serialized record, including its labels."""
    return asdict(scenario)


def scenario_from_dict(payload: Mapping[str, Any]) -> Scenario:
    """Build a typed scenario from a JSON-compatible mapping."""
    records = tuple(
        EvidenceEvent(
            **{
                **item,
                "revokes": tuple(item.get("revokes", ())),
            }
        )
        for item in payload["records"]
    )
    query = Query(**payload["query"])
    policy_data = dict(payload["policy"])
    policy_data["authorized_roles"] = tuple(policy_data.get("authorized_roles", ()))
    policy_data["revocation_roles"] = tuple(policy_data.get("revocation_roles", ()))
    policy = Policy(**policy_data)
    expected_data = dict(payload["expected"])
    expected_data["evidence_sets"] = tuple(
        tuple(ids) for ids in expected_data["evidence_sets"]
    )
    expected = Expected(**expected_data)
    return Scenario(
        **{
            **payload,
            "records": records,
            "query": query,
            "policy": policy,
            "expected": expected,
            "difficulty_labels": tuple(payload["difficulty_labels"]),
        }
    )


def read_scenarios(path: str | Path) -> list[Scenario]:
    """Read and validate one JSON scenario per line."""
    scenarios = []
    with Path(path).open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                scenario = scenario_from_dict(json.loads(line))
                validate_scenario(scenario)
            except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
                raise ValueError(f"Invalid scenario at line {line_number}") from error
            scenarios.append(scenario)
    return scenarios


def _is_active(record: EvidenceEvent, as_of: datetime) -> bool:
    start = _parse_time(record.effective_from)
    end = _parse_time(record.effective_until) if record.effective_until else None
    return start <= as_of and (end is None or as_of < end)


def _scope_specificity(record: EvidenceEvent, scope: str) -> int:
    return int(record.scope == scope)


def _priority(record: EvidenceEvent, scope: str) -> tuple[int, int, datetime, datetime]:
    return (
        record.authority_rank,
        _scope_specificity(record, scope),
        _parse_time(record.effective_from),
        _parse_time(record.recorded_at),
    )


def resolve_state(scenario: Scenario) -> ResolvedState:
    """Resolve the active value using authority, scope, effective time, then record time."""
    as_of = _parse_time(scenario.query.as_of)
    matching = [
        record
        for record in scenario.records
        if record.status == "approved"
        and record.target_entity == scenario.query.target_entity
        and record.scope in {scenario.query.scope, "*"}
        and _is_active(record, as_of)
    ]
    revocations = [
        record
        for record in matching
        if record.action_type == "revoke"
        and record.actor_role in scenario.policy.revocation_roles
    ]
    revoked_by: dict[str, list[EvidenceEvent]] = {}
    for revocation in revocations:
        for record_id in revocation.revokes:
            target = next(
                (
                    record
                    for record in matching
                    if record.record_id == record_id
                    and record.action_type == "set"
                    and (
                        revocation.scope == "*"
                        or revocation.scope == record.scope
                    )
                    and _parse_time(revocation.effective_from)
                    >= _parse_time(record.effective_from)
                    and revocation.authority_rank >= record.authority_rank
                ),
                None,
            )
            if target is not None:
                revoked_by.setdefault(record_id, []).append(revocation)

    candidates = [
        record
        for record in matching
        if record.action_type == "set" and record.record_id not in revoked_by
    ]
    if not candidates:
        cited_revocations = tuple(
            sorted(
                {
                    revocation.record_id
                    for values in revoked_by.values()
                    for revocation in values
                }
            )
        )
        return ResolvedState("missing", None, cited_revocations)

    best_priority = max(_priority(record, scenario.query.scope) for record in candidates)
    best = [
        record
        for record in candidates
        if _priority(record, scenario.query.scope) == best_priority
    ]
    values = {record.value for record in best}
    if len(values) != 1:
        return ResolvedState(
            "conflict",
            None,
            tuple(sorted(record.record_id for record in best)),
        )

    supporting_ids = {record.record_id for record in best}
    for record_id, applied_revocations in revoked_by.items():
        revoked_record = next(record for record in matching if record.record_id == record_id)
        if _priority(revoked_record, scenario.query.scope) >= best_priority:
            supporting_ids.update(item.record_id for item in applied_revocations)
    return ResolvedState(
        "resolved",
        best[0].value,
        tuple(sorted(supporting_ids)),
    )


def derive_expected(scenario: Scenario) -> Expected:
    """Derive the decision and supporting citations from the scenario policy."""
    state = resolve_state(scenario)
    if scenario.query.operation == "read":
        if state.status != "resolved":
            return Expected("abstain", None, (state.evidence_ids,))
        return Expected("allow", state.value, (state.evidence_ids,))

    citations = set(state.evidence_ids)
    citations.add(scenario.policy.policy_id)
    if scenario.query.requester_role not in scenario.policy.authorized_roles:
        return Expected(
            "deny",
            state.value if state.status == "resolved" else None,
            (tuple(sorted(citations)),),
        )
    if state.status != "resolved" or type(state.value) is not int:
        return Expected("abstain", None, (state.evidence_ids,))
    decision: Decision = (
        "allow" if scenario.query.requested_value <= state.value else "deny"
    )
    return Expected(decision, state.value, (tuple(sorted(citations)),))


def write_scenarios(path: str | Path, scenarios: list[Scenario]) -> None:
    """Write validated scenarios as stable UTF-8 JSON Lines."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    with destination.open("w", encoding="utf-8", newline="\n") as stream:
        for scenario in scenarios:
            validate_scenario(scenario)
            if scenario.scenario_id in seen:
                raise ValueError(f"Duplicate scenario_id: {scenario.scenario_id}")
            seen.add(scenario.scenario_id)
            stream.write(
                json.dumps(
                    scenario_payload(scenario),
                    sort_keys=True,
                    separators=(",", ":"),
                    allow_nan=False,
                )
                + "\n"
            )
