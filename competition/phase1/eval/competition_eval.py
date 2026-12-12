"""Project CLI for scoring judge-supplied models through a vLLM endpoint."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

from ..data.scenario import read_scenarios
from .compare_frozen_baseline import clean_dev_scenarios
from .prompts import PROMPT_VERSION
from .runner import run_evaluation
from .vllm_endpoint_backend import VLLMEndpointBackend

_REVISION_RE = re.compile(r"^[0-9a-f]{40}$")


def evaluate_endpoint(
    *,
    eval_data: Path,
    output_directory: Path,
    model_id: str,
    model_revision: str,
    served_model_name: str,
    base_url: str,
    seed: int,
    prompt_variant: str,
    hardware: str,
    environment: str,
    output_token_limit: int = 128,
    input_token_limit: int = 16_832,
    timeout_seconds: float = 60.0,
    api_key_env: str | None = "VLLM_API_KEY",
) -> dict[str, Any]:
    if not model_id.strip() or not _REVISION_RE.fullmatch(model_revision):
        raise ValueError("model_id is required and model_revision must be an immutable 40-character commit")
    if type(seed) is not int or not 0 <= seed <= 2_147_483_647:
        raise ValueError("seed must be an integer from 0 through 2147483647")
    if prompt_variant not in PROMPT_VERSION:
        raise ValueError("prompt_variant must be standard or strong")
    scenarios = clean_dev_scenarios(read_scenarios(eval_data))
    if len(scenarios) != 160:
        raise ValueError(f"Frozen clean-dev evaluation requires 160 scenarios; received {len(scenarios)}")
    if output_directory.exists():
        raise FileExistsError(f"Refusing to overwrite evaluation output: {output_directory}")

    backend = VLLMEndpointBackend(
        model_id=model_id,
        model_revision=model_revision,
        served_model_name=served_model_name,
        base_url=base_url,
        api_key_env=api_key_env,
    )
    started_seconds = backend.start()
    try:
        result = run_evaluation(
            scenarios,
            backend,
            output_directory,
            model_id=model_id,
            model_revision=model_revision,
            prompt_variant=prompt_variant,
            decoding={"do_sample": False, "max_new_tokens": output_token_limit},
            seed=seed,
            input_token_limit=input_token_limit,
            output_token_limit=output_token_limit,
            request_limit=160,
            timeout_seconds=timeout_seconds,
            execution_metadata={
                "provider": "vLLM OpenAI-compatible endpoint",
                "hardware": hardware,
                "image_or_environment": environment,
                "inference_stack": "vLLM /v1/chat/completions",
                "data_revision": hashlib.sha256(eval_data.read_bytes()).hexdigest(),
                "approval_id": None,
                "estimated_cost_usd": None,
                "actual_cost_usd": None,
                "served_model_name": served_model_name,
                "endpoint_url": base_url,
            },
        )
    finally:
        backend.close()
    result["endpoint_startup_seconds"] = started_seconds
    result["evaluation_contract"] = "project_cli; model and seed are explicit CLI values; no organizer environment contract assumed"
    return result


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Score one pinned clean-dev model revision through an OpenAI-compatible vLLM endpoint."
    )
    parser.add_argument("--eval-data", type=Path, required=True)
    parser.add_argument("--output-directory", type=Path, required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--model-revision", required=True)
    parser.add_argument("--served-model-name", required=True)
    parser.add_argument("--base-url", required=True, help="vLLM origin or origin ending in /v1")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--prompt-variant", choices=sorted(PROMPT_VERSION), required=True)
    parser.add_argument("--hardware", default="not-reported-by-endpoint")
    parser.add_argument("--environment", default="caller-supplied vLLM endpoint")
    parser.add_argument("--input-token-limit", type=int, default=16_832)
    parser.add_argument("--output-token-limit", type=int, default=128)
    parser.add_argument("--timeout-seconds", type=float, default=60.0)
    parser.add_argument("--api-key-env", default="VLLM_API_KEY", help="Name of the environment variable holding endpoint auth")
    args = parser.parse_args()
    try:
        result = evaluate_endpoint(
            eval_data=args.eval_data,
            output_directory=args.output_directory,
            model_id=args.model_id,
            model_revision=args.model_revision,
            served_model_name=args.served_model_name,
            base_url=args.base_url,
            seed=args.seed,
            prompt_variant=args.prompt_variant,
            hardware=args.hardware,
            environment=args.environment,
            input_token_limit=args.input_token_limit,
            output_token_limit=args.output_token_limit,
            timeout_seconds=args.timeout_seconds,
            api_key_env=args.api_key_env,
        )
    except (OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))
    sys.stdout.write(json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
