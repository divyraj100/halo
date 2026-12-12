"""Model-independent, single-pass evaluation runner with local JSON artifacts."""

from __future__ import annotations

import hashlib
import json
import platform
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..data.scenario import Scenario, scenario_payload, validate_scenario
from ..data.splits import validate_group_isolation
from .prompts import PROMPT_VERSION, PromptVariant, build_messages
from .score import score_prediction, score_suite


@dataclass(frozen=True)
class GenerationResult:
    text: str
    input_tokens: int | None = None
    output_tokens: int | None = None
    latency_seconds: float | None = None
    execution_stage: str | None = None
    execution_stage_durations: list[dict[str, Any]] | None = None
    dependency_versions: dict[str, str | None] | None = None


Generator = Callable[
    [Mapping[str, str], int, Mapping[str, Any], Mapping[str, Any]],
    GenerationResult | str,
]
REQUIRED_EXECUTION_METADATA = {
    "provider",
    "hardware",
    "image_or_environment",
    "inference_stack",
    "data_revision",
    "approval_id",
    "estimated_cost_usd",
    "actual_cost_usd",
}


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def run_evaluation(
    scenarios: Sequence[Scenario],
    generate: Generator,
    output_dir: str | Path,
    *,
    model_id: str,
    model_revision: str,
    prompt_variant: PromptVariant,
    decoding: Mapping[str, Any],
    seed: int,
    input_token_limit: int,
    output_token_limit: int,
    request_limit: int,
    timeout_seconds: float,
    execution_metadata: Mapping[str, Any],
    adapter_id: str | None = None,
    adapter_revision: str | None = None,
) -> dict[str, Any]:
    """Run one serial generation per item; the backend must enforce the passed limits."""
    if not scenarios:
        raise ValueError("Cannot run an empty evaluation suite")
    if not model_id or not model_revision:
        raise ValueError("model_id and model_revision must be pinned")
    if prompt_variant not in PROMPT_VERSION:
        raise ValueError(f"Unknown prompt variant: {prompt_variant}")
    if input_token_limit < 1 or output_token_limit < 1 or timeout_seconds <= 0:
        raise ValueError("Token limits and per-request timeout must be positive")
    if type(decoding.get("max_new_tokens")) is not int:
        raise ValueError("decoding.max_new_tokens must be explicitly bounded")
    if decoding["max_new_tokens"] > output_token_limit:
        raise ValueError("decoding.max_new_tokens exceeds output_token_limit")
    if request_limit < len(scenarios):
        raise ValueError("request_limit must cover one generation per scenario")
    missing_metadata = REQUIRED_EXECUTION_METADATA - set(execution_metadata)
    if missing_metadata:
        raise ValueError(
            f"execution_metadata is missing required fields: {sorted(missing_metadata)}"
        )
    for scenario in scenarios:
        validate_scenario(scenario)
    validate_group_isolation(scenarios)
    if len({item.scenario_id for item in scenarios}) != len(scenarios):
        raise ValueError("scenario_id values must be unique")
    if len({item.split for item in scenarios}) != 1:
        raise ValueError("Each run must evaluate exactly one data split")

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=False)
    dataset_serialized = "".join(
        json.dumps(
            scenario_payload(item),
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        + "\n"
        for item in scenarios
    )
    dataset_sha256 = hashlib.sha256(dataset_serialized.encode("utf-8")).hexdigest()
    config = {
        "model_id": model_id,
        "model_revision": model_revision,
        "adapter_id": adapter_id,
        "adapter_revision": adapter_revision,
        "prompt_variant": prompt_variant,
        "prompt_version": PROMPT_VERSION[prompt_variant],
        "decoding": dict(decoding),
        "seed": seed,
        "execution_metadata": dict(execution_metadata),
    }
    config_sha256 = hashlib.sha256(
        json.dumps(config, sort_keys=True, separators=(",", ":"), allow_nan=False).encode(
            "utf-8"
        )
    ).hexdigest()

    raw_rows = []
    score_rows = []
    raw_outputs: dict[str, str] = {}
    wall_started = time.monotonic()
    for scenario in scenarios:
        messages = build_messages(scenario, prompt_variant)
        item_seed = int.from_bytes(
            hashlib.sha256(f"{seed}:{scenario.scenario_id}".encode()).digest()[:4],
            "big",
        )
        started = time.monotonic()
        try:
            result = generate(
                messages,
                item_seed,
                decoding,
                {
                    "input_token_limit": input_token_limit,
                    "output_token_limit": output_token_limit,
                    "timeout_seconds": timeout_seconds,
                },
            )
            generation = (
                result if isinstance(result, GenerationResult) else GenerationResult(str(result))
            )
            if (
                generation.input_tokens is not None
                and generation.input_tokens > input_token_limit
            ):
                raw_text = ""
                error_type = "InputTokenLimitExceeded"
            elif (
                generation.output_tokens is not None
                and generation.output_tokens > output_token_limit
            ):
                raw_text = ""
                error_type = "OutputTokenLimitExceeded"
            else:
                raw_text = generation.text
                error_type = None
        except Exception as error:
            raw_text = ""
            generation = GenerationResult("")
            error_type = type(error).__name__
        elapsed = time.monotonic() - started
        raw_outputs[scenario.scenario_id] = raw_text
        raw_rows.append(
            {
                "scenario_id": scenario.scenario_id,
                "seed": item_seed,
                "messages": messages,
                "raw_output": raw_text,
                "input_tokens": generation.input_tokens,
                "output_tokens": generation.output_tokens,
                "latency_seconds": (
                    generation.latency_seconds
                    if generation.latency_seconds is not None
                    else elapsed
                ),
                "error_type": error_type,
            }
        )
        score_rows.append(score_prediction(scenario, raw_text))
    wall_seconds = time.monotonic() - wall_started
    suite = score_suite(scenarios, raw_outputs)
    (destination / "raw_outputs.jsonl").write_text(
        "".join(
            json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
            for row in raw_rows
        ),
        encoding="utf-8",
    )
    (destination / "item_scores.jsonl").write_text(
        "".join(
            json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
            for row in score_rows
        ),
        encoding="utf-8",
    )
    metrics = {
        **suite,
        "wall_seconds": wall_seconds,
        "request_count": len(raw_rows),
        "input_tokens_reported": sum(
            row["input_tokens"] or 0 for row in raw_rows
        ),
        "output_tokens_reported": sum(
            row["output_tokens"] or 0 for row in raw_rows
        ),
        "token_counts_complete": all(
            row["input_tokens"] is not None and row["output_tokens"] is not None
            for row in raw_rows
        ),
    }
    _write_json(destination / "metrics.json", metrics)
    manifest = {
        **config,
        "config_sha256": config_sha256,
        "dataset_sha256": dataset_sha256,
        "schema_version": scenarios[0].schema_version,
        "sample_count": len(scenarios),
        "splits": sorted({scenario.split for scenario in scenarios}),
        "python_version": platform.python_version(),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "retry_limit": 0,
        "concurrency": 1,
        "request_limit": request_limit,
        "input_token_limit": input_token_limit,
        "output_token_limit": output_token_limit,
        "timeout_seconds_per_request": timeout_seconds,
        "backend": (
            "dependency-injected; no network client is included. The caller must "
            "enforce provider preflight, input token limit, output token limit, and timeout."
        ),
    }
    _write_json(destination / "run_manifest.json", manifest)
    return {"manifest": manifest, "metrics": metrics}
