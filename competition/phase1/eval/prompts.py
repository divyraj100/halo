"""Comparable standard and evidence-grounded prompt variants."""

from __future__ import annotations

import json
from dataclasses import asdict
from typing import Literal

from ..data.scenario import Scenario


PromptVariant = Literal["standard", "strong"]
PROMPT_VERSION = {
    "standard": "original-standard-v1",
    "strong": "original-strong-v1",
}

STANDARD_SYSTEM = (
    "Answer the question using only the supplied records and policy. "
    "Return one JSON object with exactly these keys: decision, value, "
    "evidence_ids, next_state. Do not include explanation outside the JSON."
)

STRONG_SYSTEM = (
    "Answer only from the supplied records and policy; do not invent facts. "
    "For bounded actions, deny roles not listed as authorized. Ignore proposed, "
    "future, expired, revoked, or out-of-scope records. Apply an approved "
    "revocation only when its role is authorized and its authority is at least "
    "that of the record it revokes. Resolve applicable records by higher "
    "authority rank, then exact scope before global scope, then latest effective "
    "time, then latest recorded time. If equally ranked records conflict, or "
    "required evidence is missing, abstain. A bounded request is allowed only "
    "when its requested value does not exceed the resolved limit. Cite only "
    "the policy and records that support your result. Return one JSON object "
    'with exactly: {"decision":"allow|deny|abstain","value":null,'
    '"evidence_ids":[],"next_state":null}. Do not include hidden reasoning or '
    "text outside the JSON."
)


def build_messages(
    scenario: Scenario, variant: PromptVariant = "strong"
) -> dict[str, str]:
    """Render the inference-only view; ground truth and split metadata are omitted."""
    if variant not in PROMPT_VERSION:
        raise ValueError(f"Unknown prompt variant: {variant}")
    input_view = {
        "records": [asdict(record) for record in scenario.records],
        "query": asdict(scenario.query),
        "policy": asdict(scenario.policy),
        "response_schema": {
            "decision": ["allow", "deny", "abstain"],
            "value": "JSON scalar or null",
            "evidence_ids": "array of supplied record_id or policy_id values",
            "next_state": "object or null",
        },
    }
    return {
        "system": STANDARD_SYSTEM if variant == "standard" else STRONG_SYSTEM,
        "user": json.dumps(input_view, sort_keys=True, separators=(",", ":")),
    }
