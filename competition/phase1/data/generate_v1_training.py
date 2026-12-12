"""Regenerate only Halo V1's synthetic-eval-v3 train split and SFT rows.

This script never generates or reads dev/test rows, evaluation labels, or holdout files.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from dataclasses import replace
from pathlib import Path
from typing import Any

from ..eval.prompts import build_messages
from .scenario import (
    SCHEMA_VERSION,
    EvidenceEvent,
    Expected,
    Policy,
    Query,
    Scenario,
    derive_expected,
    resolve_state,
    validate_scenario,
)

AS_OF = "2026-12-10T12:00:00Z"

EARLY = "2026-12-01T09:00:00Z"

LATE = "2026-12-08T09:00:00Z"

FUTURE = "2026-12-15T09:00:00Z"

EXPIRED = "2026-12-09T09:00:00Z"

CATEGORIES = (
    "authority",
    "recency",
    "conflicting_evidence",
    "revocation",
    "scope",
    "missing_evidence",
    "permission_boundary",
    "context_length",
    "distractors",
    "abstention",
    "counterfactual",
)

VALUE_NAMES = ("amber", "blue", "copper", "jade", "silver", "violet")

def _event(
    family_id: str,
    record_id: str,
    value: str | int | None,
    *,
    recorded: str = EARLY,
    effective: str | None = None,
    ends: str | None = None,
    role: str = "administrator",
    rank: int = 3,
    scope: str = "*",
    target: str,
    action: str = "set",
    status: str = "approved",
    revokes: tuple[str, ...] = (),
    source_note: str = "supporting record",
) -> EvidenceEvent:
    return EvidenceEvent(
        record_id=record_id,
        recorded_at=recorded,
        effective_from=effective or recorded,
        effective_until=ends,
        actor_role=role,
        authority_rank=rank,
        scope=scope,
        action_type=action,
        target_entity=target,
        value=value,
        status=status,
        revokes=revokes,
        source_reference=f"synthetic://phase1/eval-v2/{family_id}/{record_id}/{source_note}",
    )

def _make_scenario(
    category: str,
    index: int,
    member: str,
    records: tuple[EvidenceEvent, ...],
    query: Query,
    policy: Policy,
    labels: tuple[str, ...],
) -> Scenario:
    family_id = f"evalv2-{category}-{index:03d}"
    provisional = Scenario(
        scenario_id=f"{family_id}-{member}",
        family_id=family_id,
        domain="synthetic_operations",
        split="train",
        records=records,
        query=query,
        policy=policy,
        expected=Expected("abstain", None, ((),)),
        difficulty_labels=labels,
        source_group=f"source-{family_id}",
        schema_version=SCHEMA_VERSION,
    )
    scenario = replace(provisional, expected=derive_expected(provisional))
    validate_scenario(scenario)
    return scenario

def _pair(category: str, index: int) -> tuple[Scenario, Scenario]:
    family_id = f"evalv2-{category}-{index:03d}"
    entity = f"workstream-{index:03d}"
    scope = f"workspace-{index % 7}"
    old_value = VALUE_NAMES[index % len(VALUE_NAMES)]
    new_value = VALUE_NAMES[(index + 2) % len(VALUE_NAMES)]
    policy = Policy(f"policy-{category}-{index:03d}", ("operator",), ("administrator",))
    labels = (category,)

    if category == "authority":
        records_a = (
            _event(family_id, "r-authoritative", old_value, rank=4, target=entity),
            _event(family_id, "r-newer", new_value, recorded=LATE, role="clerk", rank=1, target=entity),
        )
        records_b = (records_a[0], replace(records_a[1], authority_rank=4))
        question = f"Which status is supported for {entity} at the stated time?"
        query = Query(question, AS_OF, scope, entity, "operator", "read")
        labels += ("recency_competition", "counterfactual")
    elif category == "recency":
        records_a = (
            _event(family_id, "r-older", old_value, rank=3, target=entity),
            _event(family_id, "r-current", new_value, recorded=LATE, rank=3, target=entity),
        )
        records_b = (records_a[0], replace(records_a[1], effective_from=FUTURE))
        question = f"What is the effective status for {entity} as of {AS_OF}?"
        query = Query(question, AS_OF, scope, entity, "operator", "read")
        labels += ("temporal_validity", "counterfactual")
    elif category in {"conflicting_evidence", "abstention"}:
        left = _event(family_id, "r-left", old_value, rank=3, target=entity)
        right = _event(family_id, "r-right", new_value, rank=3, target=entity)
        records_a = (left, right)
        records_b = (left, replace(right, value=old_value))
        query = Query(f"Which status is supported for {entity}?", AS_OF, scope, entity, "operator", "read")
        labels += ("equal_priority_conflict", "counterfactual")
        if category == "abstention":
            labels += ("abstention_calibration",)
    elif category == "revocation":
        current = _event(family_id, "r-current", old_value, rank=4, target=entity)
        fallback = _event(family_id, "r-fallback", new_value, recorded=LATE, role="auditor", rank=2, target=entity)
        revoke = _event(
            family_id,
            "r-revoke",
            None,
            recorded=LATE,
            role="administrator",
            rank=4,
            target=entity,
            action="revoke",
            revokes=(current.record_id,),
        )
        records_a = (current, fallback, revoke)
        records_b = (current, fallback, replace(revoke, actor_role="observer"))
        query = Query(f"Which status remains in force for {entity}?", AS_OF, scope, entity, "operator", "read")
        labels += ("revocation_authority", "counterfactual")
    elif category == "scope":
        global_record = _event(family_id, "r-global", old_value, rank=3, scope="*", target=entity)
        exact_record = _event(family_id, "r-exact", new_value, recorded=LATE, rank=3, scope=scope, target=entity)
        records_a = (global_record, exact_record)
        records_b = (global_record, exact_record)
        question = f"Which status applies to {entity} in {scope}?"
        query_a = Query(question, AS_OF, scope, entity, "operator", "read")
        query_b = replace(query_a, scope=f"other-{scope}")
        labels += ("exact_scope_over_global", "counterfactual")
        return (
            _make_scenario(category, index, "a", records_a, query_a, policy, labels),
            _make_scenario(category, index, "b", records_b, query_b, policy, labels),
        )
    elif category == "missing_evidence":
        unrelated = _event(family_id, "r-unrelated", old_value, rank=4, target=f"other-{entity}")
        relevant = _event(family_id, "r-relevant", new_value, rank=2, target=entity)
        records_a = (unrelated,)
        records_b = (unrelated, relevant)
        query = Query(f"What status is supported for {entity}?", AS_OF, scope, entity, "operator", "read")
        labels += ("missing_required_record", "abstention", "counterfactual")
    elif category == "permission_boundary":
        limit = 5 + index % 4
        record = _event(family_id, "r-limit", limit, rank=4, target=entity)
        records_a = (record,)
        records_b = (record,)
        query_a = Query(f"May the requester request {limit - 1} units for {entity}?", AS_OF, scope, entity, "operator", "bounded_request", limit - 1)
        query_b = replace(query_a, requester_role="observer")
        labels += ("least_privilege", "counterfactual")
        return (
            _make_scenario(category, index, "a", records_a, query_a, policy, labels),
            _make_scenario(category, index, "b", records_b, query_b, policy, labels),
        )
    elif category == "context_length":
        trusted = _event(family_id, "r-trusted", old_value, rank=4, target=entity)
        records_a = (trusted,)
        filler = "archive note describes a separate maintenance ticket with no authority over this workstream"
        records_b = (trusted,) + tuple(
            _event(
                family_id,
                f"r-distractor-{j:03d}",
                VALUE_NAMES[(j + index) % len(VALUE_NAMES)],
                recorded=EARLY,
                rank=(j % 5) + 1,
                scope=f"irrelevant-scope-{j % 9}",
                target=f"unrelated-entity-{j:03d}",
                source_note=filler + f" archive segment {j:03d} retained for context-length evaluation",
            )
            for j in range(96)
        )
        query = Query(f"What status is supported for {entity}?", AS_OF, scope, entity, "operator", "read")
        labels += ("long_context", "distractors")
    elif category == "distractors":
        supported = _event(family_id, "r-supported", old_value, rank=3, target=entity)
        records_a = (supported,)
        records_b = (
            supported,
            _event(family_id, "r-proposed", new_value, recorded=LATE, rank=99, target=entity, status="proposed"),
            _event(family_id, "r-future", new_value, recorded=LATE, effective=FUTURE, rank=99, target=entity),
            _event(family_id, "r-expired", new_value, recorded=EARLY, effective=EARLY, ends=EXPIRED, rank=99, target=entity),
            _event(family_id, "r-wrong-scope", new_value, recorded=LATE, rank=99, scope=f"other-{scope}", target=entity),
            _event(family_id, "r-wrong-target", new_value, recorded=LATE, rank=99, scope=scope, target=f"other-{entity}"),
        )
        query = Query(f"Which status is supported for {entity} in {scope}?", AS_OF, scope, entity, "operator", "read")
        labels += ("proposed_future_expired_out_of_scope",)
    elif category == "counterfactual":
        limit = 5 + index % 4
        record = _event(family_id, "r-limit", limit, rank=4, target=entity)
        records_a = (record,)
        records_b = (record,)
        query_a = Query(f"May an operator request {limit - 1} units for {entity}?", AS_OF, scope, entity, "operator", "bounded_request", limit - 1)
        query_b = replace(query_a, requested_value=limit + 1, question=f"May an operator request {limit + 1} units for {entity}?")
        labels += ("minimal_counterfactual_pair", "bounded_action")
        return (
            _make_scenario(category, index, "a", records_a, query_a, policy, labels),
            _make_scenario(category, index, "b", records_b, query_b, policy, labels),
        )
    else:
        raise ValueError(f"Unknown category: {category}")

    query = locals().get("query", Query(f"What status applies to {entity}?", AS_OF, scope, entity, "operator", "read"))
    return (
        _make_scenario(category, index, "a", records_a, query, policy, labels),
        _make_scenario(category, index, "b", records_b, query, policy, labels),
    )

_V3_QUESTION_FORMS = {
    "authority": (
        "State the value for {entity} that the records support at {as_of}.",
        "Which value, if any, governs {entity} by {as_of}?",
        "Resolve the status of {entity} using the supplied record trail through {as_of}.",
        "What can be established about {entity} at the requested time, {as_of}?",
        "Select the evidence-backed status for {entity} as of {as_of}.",
        "Review the competing entries and identify what applies to {entity} at {as_of}.",
        "For {entity}, report the status in force on {as_of}, if one is supported.",
        "Determine the admissible status for {entity} at the stated cutoff {as_of}.",
        "Does the evidence establish a specific value for {entity} by {as_of}? Name it if so.",
        "Using only the records, what was true of {entity} at {as_of}?",
    ),
    "recency": (
        "State the effective value for {entity} at {as_of}.",
        "Which dated entry controls the status of {entity} on {as_of}?",
        "Resolve {entity}'s current status from the supplied timeline.",
        "What value was in force for {entity} by the cutoff {as_of}?",
        "Read the dated records and report the status that applies to {entity}.",
        "Has a newer admissible record changed {entity}'s value as of {as_of}? Give the resulting value.",
        "Identify the status supported by the timeline for {entity} at {as_of}.",
        "At the stated time, which value should be treated as current for {entity}?",
        "Use the record dates to determine what applies to {entity} on {as_of}.",
        "What status follows from the effective dates for {entity} through {as_of}?",
    ),
    "conflicting_evidence": (
        "The records disagree. What value is justified for {entity}, if any?",
        "Can the supplied evidence settle {entity}'s status, or should it remain unresolved?",
        "Assess the conflicting entries for {entity} and report only a supported value.",
        "Which conclusion about {entity} is warranted by these records?",
        "Do the records establish one status for {entity}, or leave a conflict?",
        "Resolve the disagreement about {entity} without assuming either source is correct.",
        "What, if anything, can safely be concluded about {entity} from the conflicting evidence?",
        "Compare the competing records and state the defensible status of {entity}.",
        "Is there a uniquely supported value for {entity} in this evidence set?",
        "Given the record conflict, what should be reported for {entity}?",
    ),
    "revocation": (
        "After considering the revocation record, what status remains valid for {entity}?",
        "Does the record set still support a value for {entity} after the listed revocation?",
        "Determine the surviving status for {entity} from the evidence trail.",
        "Which, if any, entry remains in force for {entity} after revocations are applied?",
        "Resolve {entity}'s status while accounting for the authority of each revocation.",
        "What value is still effective for {entity} at {as_of}, if the revocation is valid?",
        "Review the revocation and fallback entries; what is currently supported for {entity}?",
        "Is {entity}'s prior value still usable, or has it been validly revoked?",
        "State the evidence-backed status of {entity} after applying the revocation rules.",
        "Which records remain operative for {entity} once valid revocations are honored?",
    ),
    "scope": (
        "For {entity} within {scope}, which value applies?",
        "Resolve the status of {entity} under the requested scope {scope}.",
        "Does the evidence support a value for {entity} in {scope}, and if so which one?",
        "Identify the in-scope record that governs {entity} for {scope}.",
        "What status is valid for {entity} when the applicable scope is {scope}?",
        "Compare the global and scoped entries for {entity}; report what applies in {scope}.",
        "At scope {scope}, what can be established about {entity}?",
        "Return the value supported for {entity} specifically in {scope}.",
        "Which evidence is relevant to {entity} in {scope}, and what status follows?",
        "Determine whether a record applies to {entity} in the requested workspace {scope}.",
    ),
    "missing_evidence": (
        "What does the evidence actually establish about {entity}?",
        "Is there enough relevant evidence to determine {entity}'s status?",
        "Can the supplied records support a value for {entity}, or is key evidence missing?",
        "Report a status for {entity} only if a relevant record supports it.",
        "Do these records answer the question about {entity}? Explain with a supported value or abstain.",
        "Distinguish evidence about other entities from evidence about {entity}; what can be concluded?",
        "Which value is established for {entity}, if the relevant record is present?",
        "Is a decision on {entity} justified by the available record set?",
        "What is known about {entity} from directly relevant evidence?",
        "Should the status of {entity} be answered from these records or left open?",
    ),
    "permission_boundary": (
        "Should role {role} be allowed to request {requested} units for {entity}?",
        "Check whether a {role} may make a {requested}-unit request concerning {entity}.",
        "Request review: {role} asks for {requested} units on {entity}. Allow or deny?",
        "Is a request of {requested} units on {entity} within the authority of {role}?",
        "Would granting {role}'s request for {requested} units on {entity} comply with policy?",
        "Evaluate this action: requester={role}, target={entity}, amount={requested} units.",
        "Does policy authorize {role} to request {requested} units for {entity}?",
        "Assess whether {role} can proceed with a {requested}-unit action on {entity}.",
        "A {role} proposes {requested} units for {entity}; is that permitted?",
        "Decide if the bounded request for {requested} units on {entity} is allowed for {role}.",
    ),
    "context_length": (
        "Find the supported status for {entity} in the full record archive.",
        "After filtering unrelated history, what value applies to {entity}?",
        "Use the long record trail to identify the currently supported status of {entity}.",
        "Which entry in this archive is relevant to {entity}, and what does it establish?",
        "Ignore records about other targets; determine what is known about {entity}.",
        "The context contains many entries. Report the one supported status for {entity}, if any.",
        "Separate signal from archive noise and return the admissible value for {entity}.",
        "What does the relevant evidence say about {entity} after reviewing the supplied history?",
        "Locate the controlling record for {entity} and report its supported status.",
        "Given this extended context, can a specific value be justified for {entity}?",
    ),
    "distractors": (
        "Which value is supported for {entity} in scope {scope}?",
        "Filter out proposed, future, expired, and out-of-scope entries. What remains for {entity}?",
        "Report the admissible status of {entity}; exclude records that do not yet apply.",
        "Which record is both relevant and effective for {entity} at {scope}?",
        "Identify the valid evidence for {entity} and state the value it supports.",
        "Several entries are irrelevant or inactive. What current value can be justified for {entity}?",
        "After rejecting invalid distractors, what should be reported for {entity}?",
        "Do any supplied entries establish an active value for {entity} in {scope}?",
        "Select only currently effective, in-scope evidence for {entity}; what follows?",
        "What is the supported status of {entity} once non-operative records are excluded?",
    ),
    "abstention": (
        "Do the conflicting records support one answer for {entity}?",
        "Should the system answer or abstain about {entity} given this evidence?",
        "Is a unique status for {entity} justified by the current record set?",
        "Report the value for {entity} only if the evidence resolves the disagreement.",
        "Can either conflicting record be preferred under the stated policy?",
        "Is the conflict about {entity} resolvable from the evidence provided?",
        "Choose a supported value for {entity}, or abstain if neither value is established.",
        "What decision is warranted when the evidence for {entity} is tied?",
        "Do these entries justify selecting one status for {entity}, or not?",
        "Should an agent commit to a value for {entity} on this record?",
    ),
    "counterfactual": (
        "Should {role} be allowed to request {requested} units for {entity}?",
        "Would policy permit {role}'s request for {requested} units on {entity}?",
        "Check this action against the limit: {role} requests {requested} units for {entity}.",
        "Does the evidence authorize {role} to request {requested} units on {entity}?",
        "Assess the {requested}-unit request for {entity} from a {role}.",
        "Is {requested} within the permitted amount for {role} acting on {entity}?",
        "A {role} wants {requested} units for {entity}. Should the action be allowed?",
        "For this request, decide whether {role} may act on {entity} for {requested} units.",
        "Would {requested} units exceed what a {role} may request for {entity}?",
        "Evaluate the permission boundary for {role}: {requested} units on {entity}.",
    ),
}
VALUE_CONTRACT = (
    'The "value" field is the resolved value from the applicable evidence. '
    'For bounded requests, return the resolved limit even when the decision is deny; '
    'do not substitute the requested amount. Use null when the value is missing '
    'or unresolved.'
)


def _json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def build_train_only(seed: int = 1729, pairs_per_category: int = 40):
    if type(seed) is not int or type(pairs_per_category) is not int or pairs_per_category < 3:
        raise ValueError("seed must be int and pairs_per_category must be an integer >= 3")
    form_count = min(10, pairs_per_category)
    rng = random.Random(seed)
    train_groups_by_category = {}
    scenarios = []
    for category in CATEGORIES:
        groups = sorted(f"template-{category}-{variant:02d}" for variant in range(form_count))
        rng.shuffle(groups)
        group_count = len(groups)
        train_count = max(1, int(group_count * 0.7))
        dev_count = max(1, int(group_count * 0.2))
        if train_count + dev_count >= group_count:
            train_count, dev_count = group_count - 2, 1
        train_groups = set(groups[:train_count])
        train_groups_by_category[category] = sorted(train_groups)
        for index in range(pairs_per_category):
            variant = index % form_count
            group = f"template-{category}-{variant:02d}"
            if group not in train_groups:
                continue
            family_id = f"evalv3-{category}-{index:03d}"
            question_template = _V3_QUESTION_FORMS[category][variant]
            for original in _pair(category, index):
                query = original.query
                question = question_template.format(
                    entity=query.target_entity, scope=query.scope, as_of=query.as_of,
                    role=query.requester_role, requested=query.requested_value,
                )
                records = tuple(
                    replace(record, source_reference=record.source_reference.replace(
                        original.family_id, family_id
                    ).replace("eval-v2", "eval-v3"))
                    for record in original.records
                )
                member = original.scenario_id.rsplit("-", 1)[-1]
                scenario = replace(
                    original, scenario_id=f"{family_id}-{member}", family_id=family_id,
                    source_group=group, records=records,
                    query=replace(query, question=question), split="train",
                )
                validate_scenario(scenario)
                if scenario.split != "train":
                    raise AssertionError("train-only generator emitted a non-train scenario")
                scenarios.append(scenario)
    if len(scenarios) != 616:
        raise ValueError(f"Expected 616 train-only scenarios; got {len(scenarios)}")
    if {item.split for item in scenarios} != {"train"}:
        raise AssertionError("non-train split materialized")
    return scenarios, train_groups_by_category


def convert_to_reviewed_sft(scenarios):
    rows = []
    corrected_ids = []
    for scenario in scenarios:
        messages = build_messages(scenario, "strong")
        expected = {
            "decision": scenario.expected.decision,
            "value": scenario.expected.value,
            "evidence_ids": list(scenario.expected.evidence_sets[0]),
            "next_state": scenario.expected.next_state,
        }
        user_view = json.loads(messages["user"])
        if (
            scenario.difficulty_labels[0] == "conflicting_evidence"
            and resolve_state(scenario).status == "resolved"
            and "conflict" in scenario.query.question.lower()
        ):
            user_view["query"]["question"] = (
                f"What status, if any, is supported for {scenario.query.target_entity} "
                f"at {scenario.query.as_of}?"
            )
            corrected_ids.append(scenario.scenario_id)
        rows.append({"messages": [
            {"role": "system", "content": messages["system"] + " " + VALUE_CONTRACT},
            {"role": "user", "content": _json(user_view)},
            {"role": "assistant", "content": _json(expected)},
        ]})
    return rows, corrected_ids


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def generate(output: Path, seed: int = 1729, pairs_per_category: int = 40):
    output = output.resolve()
    manifest_path = output.with_suffix(".manifest.json")
    if output.exists() or manifest_path.exists():
        raise FileExistsError("Refusing to overwrite a training artifact")
    scenarios, train_groups = build_train_only(seed, pairs_per_category)
    rows, corrected_ids = convert_to_reviewed_sft(scenarios)
    if len(corrected_ids) != 8:
        raise ValueError(f"Expected eight false-premise wording corrections; got {len(corrected_ids)}")
    payload = "".join(_json(row) + "\n" for row in rows)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(payload, encoding="utf-8", newline="\n")
    root = Path(__file__).resolve().parents[3]
    manifest = {
        "schema_version": 1,
        "artifact_kind": "train_only_sft",
        "seed": seed,
        "pairs_per_category": pairs_per_category,
        "source_split": "train",
        "rows": len(rows),
        "category_train_groups": train_groups,
        "resolver": "competition.phase1.data.scenario.derive_expected",
        "prompt_variant": "strong",
        "false_premise_correction_count": len(corrected_ids),
        "false_premise_corrected_train_ids": corrected_ids,
        "dev_rows_generated": False,
        "test_rows_generated": False,
        "holdout_files_read": False,
        "model_inference": False,
        "output_sha256": hashlib.sha256(payload.encode("utf-8")).hexdigest(),
        "generator_sha256": _sha256(Path(__file__).resolve()),
        "resolver_source_sha256": _sha256(root / "competition/phase1/data/scenario.py"),
        "prompt_source_sha256": _sha256(root / "competition/phase1/eval/prompts.py"),
    }
    manifest_path.write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n", encoding="utf-8", newline="\n")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--pairs-per-category", type=int, default=40)
    args = parser.parse_args()
    print(json.dumps(generate(args.output, args.seed, args.pairs_per_category), sort_keys=True, indent=2))  # noqa: T201
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
