"""Generate raw model outputs from inference-only JSONL; never reads labels."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from collections.abc import Callable
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Any

from .model_registry import V1, verify_adapter_files
from .prompts import PROMPT_VERSION
from .transformers_backend import MODEL_ID, MODEL_REVISION, TransformersSubprocessBackend
from .transformers_worker import dependency_versions as _dependency_versions
from .transformers_worker import exception_diagnostics as _exception_diagnostics
from .vllm_backend import VLLMLoopbackBackend

_REVISION_RE = re.compile(r"^[0-9a-f]{40}$")


def _error_diagnostics(error: Exception) -> dict[str, Any]:
    remote = getattr(error, "diagnostics", None)
    if isinstance(remote, dict):
        return remote
    return {
        **_exception_diagnostics(error),
        "execution_stage": "local_inference_backend",
        "dependency_versions": _dependency_versions(),
        "execution_stage_durations": [],
    }


def _read_inputs(path: Path, request_limit: int) -> list[dict[str, Any]]:
    rows = []
    seen: set[str] = set()
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid inference JSON at line {line_number}") from error
            if not isinstance(row, dict) or set(row) != {"scenario_id", "messages"}:
                raise ValueError("Inference rows must contain only scenario_id and messages")
            if not isinstance(row["scenario_id"], str) or not row["scenario_id"]:
                raise ValueError("scenario_id must be non-empty text")
            if row["scenario_id"] in seen:
                raise ValueError("Inference input contains a duplicate scenario_id")
            if not isinstance(row["messages"], dict) or set(row["messages"]) != {"system", "user"}:
                raise ValueError("messages must contain only system and user prompts")
            if not all(isinstance(value, str) for value in row["messages"].values()):
                raise ValueError("system and user prompts must be strings")
            seen.add(row["scenario_id"])
            rows.append(row)
            if len(rows) > request_limit:
                raise ValueError("Inference input exceeds request_limit")
    if not rows:
        raise ValueError("Inference input must contain at least one request")
    return rows


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _prompt_config_sha256(prompt_variant: str) -> str:
    prompt_source = Path(__file__).with_name("prompts.py")
    payload = {
        "prompt_source_sha256": _sha256(prompt_source),
        "prompt_variant": prompt_variant,
        "prompt_version": PROMPT_VERSION[prompt_variant],
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def run_inference(
    input_path: Path,
    output_path: Path,
    *,
    prompt_variant: str,
    seed: int,
    request_limit: int,
    input_token_limit: int,
    output_token_limit: int,
    timeout_seconds: float,
    close_backend: bool = True,
    device: str = "cuda:0",
    startup_timeout_seconds: float = 900.0,
    execution_metadata: dict[str, str] | None = None,
    model_id: str = MODEL_ID,
    model_revision: str = MODEL_REVISION,
    adapter_path: str | None = None,
    adapter_id: str | None = None,
    adapter_revision: str | None = None,
    training_dataset_sha256: str | None = None,
    local_files_only: bool = True,
    backend_factory: Callable[..., Any] = TransformersSubprocessBackend,
) -> dict[str, Any]:
    """Write raw outputs using an injected backend; scoring reads gold in a separate process."""
    if prompt_variant not in PROMPT_VERSION:
        raise ValueError(f"Unknown prompt variant: {prompt_variant}")
    if model_id != MODEL_ID or model_revision != MODEL_REVISION or not _REVISION_RE.fullmatch(model_revision):
        raise ValueError("Pinned model revision must be a full immutable commit")
    if (adapter_id is None) != (adapter_revision is None):
        raise ValueError("adapter_id and adapter_revision must be supplied together")
    if adapter_revision is not None and not _REVISION_RE.fullmatch(adapter_revision):
        raise ValueError("adapter_revision must be a full immutable commit")
    adapter_identity = None
    if adapter_id is not None:
        adapter_identity = next(
            (
                identity for identity in (V1,)
                if (adapter_id, adapter_revision) == (identity.adapter_repo_id, identity.adapter_revision)
            ),
            None,
        )
        if adapter_identity is None:
            raise ValueError("adapter identity must match the approved immutable V1 revision")
    if (adapter_id is None) != (adapter_path is None):
        raise ValueError("Pinned adapter identity and recovered adapter_path must be supplied together")
    if adapter_path is not None:
        verify_adapter_files(adapter_identity, Path(adapter_path))
    if training_dataset_sha256 is not None and not re.fullmatch(r"[0-9a-f]{64}", training_dataset_sha256):
        raise ValueError("training_dataset_sha256 must be a lowercase SHA-256")
    if min(request_limit, input_token_limit, output_token_limit) < 1 or timeout_seconds <= 0:
        raise ValueError("Request and token bounds must be positive")
    if output_token_limit > 256 or timeout_seconds > 120:
        raise ValueError("Phase 1 baseline limits are capped at 256 output tokens and 120 seconds")
    rows = _read_inputs(input_path, request_limit)
    if execution_metadata is None or not {
        "provider", "hardware", "image_or_environment", "inference_stack"
    }.issubset(execution_metadata):
        raise ValueError("execution_metadata must record provider, hardware, environment, and inference stack")
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite inference output: {output_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    outputs = []
    backend = backend_factory(
        model_id=model_id,
        model_revision=model_revision,
        adapter_path=adapter_path,
        device=device,
        local_files_only=local_files_only,
        startup_timeout_seconds=startup_timeout_seconds,
    )
    startup_error = None
    startup_diagnostics = None
    try:
        try:
            startup_seconds = backend.start()
        except Exception as error:
            startup_seconds = None
            startup_diagnostics = _error_diagnostics(error)
            startup_error = startup_diagnostics.get("exception_type") or type(error).__name__
        for row in rows:
            item_seed = int.from_bytes(
                hashlib.sha256(f"{seed}:{row['scenario_id']}".encode()).digest()[:4],
                "big",
            )
            error_type = startup_error
            error_details = startup_diagnostics
            generation = None
            if startup_error is None:
                try:
                    generation = backend(
                        row["messages"],
                        item_seed,
                        {"do_sample": False, "max_new_tokens": output_token_limit},
                        {
                            "input_token_limit": input_token_limit,
                            "output_token_limit": output_token_limit,
                            "timeout_seconds": timeout_seconds,
                        },
                    )
                    if generation.input_tokens > input_token_limit:
                        raise ValueError("backend_input_token_count_exceeds_configured_limit")
                    if generation.output_tokens > output_token_limit:
                        raise ValueError("backend_output_token_count_exceeds_configured_limit")
                except Exception as error:
                    error_details = _error_diagnostics(error)
                    error_type = error_details.get("exception_type") or type(error).__name__
            outputs.append({
                "scenario_id": row["scenario_id"],
                "raw_output": generation.text if generation is not None and error_type is None else "",
                "input_tokens": generation.input_tokens if generation is not None else None,
                "output_tokens": generation.output_tokens if generation is not None else None,
                "latency_seconds": generation.latency_seconds if generation is not None else None,
                "error_type": error_type,
                "error_message": error_details.get("exception_message") if error_details else None,
                "error_traceback": error_details.get("traceback") if error_details else None,
                "execution_stage": (
                    error_details.get("execution_stage") if error_details else generation.execution_stage
                ) if error_details or generation is not None else "backend_startup",
                "execution_stage_durations": (
                    error_details.get("execution_stage_durations") if error_details else generation.execution_stage_durations
                ) if error_details or generation is not None else None,
                "dependency_versions": (
                    error_details.get("dependency_versions") if error_details else generation.dependency_versions
                ) if error_details or generation is not None else None,
            })
    finally:
        if close_backend:
            backend.close()

    with output_path.open("x", encoding="utf-8", newline="\n") as stream:
        for row in outputs:
            stream.write(json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n")
    error_count = sum(row["error_type"] is not None for row in outputs)
    manifest = {
        "status": "complete" if error_count == 0 and len(outputs) == len(rows) else "incomplete",
        "complete": error_count == 0 and len(outputs) == len(rows),
        "model_id": model_id,
        "model_revision": model_revision,
        "adapter_id": adapter_id,
        "adapter_revision": adapter_revision,
        "training_dataset_sha256": training_dataset_sha256,
        "prompt_variant": prompt_variant,
        "prompt_version": PROMPT_VERSION[prompt_variant],
        "prompt_config_sha256": _prompt_config_sha256(prompt_variant),
        "seed": seed,
        "decoding": {"do_sample": False, "max_new_tokens": output_token_limit},
        "execution_metadata": execution_metadata,
        "input_path": input_path.as_posix(),
        "input_sha256": _sha256(input_path),
        "scenario_ids": [row["scenario_id"] for row in rows],
        "output_path": output_path.as_posix(),
        "output_sha256": _sha256(output_path),
        "request_count": len(rows),
        "input_token_limit": input_token_limit,
        "output_token_limit": output_token_limit,
        "timeout_seconds_per_request": timeout_seconds,
        "retry_limit": 0,
        "concurrency": 1,
        "request_limit": request_limit,
        "local_files_only": local_files_only,
        "backend_startup_seconds": startup_seconds,
        "dependency_versions": (
            getattr(backend, "dependency_versions", None)
            or (startup_diagnostics or {}).get("dependency_versions")
            or _dependency_versions()
        ),
        "backend_startup_stage_durations": getattr(backend, "startup_stage_durations", None),
        "startup_error_diagnostics": startup_diagnostics,
        "wall_seconds": time.monotonic() - started,
        "error_count": error_count,
        "successful_request_count": len(outputs) - error_count,
        "failed_request_count": error_count,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "label_access": "inference process receives only scenario_id and system/user messages; no expected answer, split, family, source group, or difficulty labels are loaded",
    }
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Run bounded label-free inference through the pinned Qwen model or a loopback vLLM server.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--prompt-variant", choices=sorted(PROMPT_VERSION), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--request-limit", type=int, required=True)
    parser.add_argument("--input-token-limit", type=int, default=8192)
    parser.add_argument("--output-token-limit", type=int, default=128)
    parser.add_argument("--timeout-seconds", type=float, default=60.0)
    parser.add_argument("--startup-timeout-seconds", type=float, default=900.0)
    parser.add_argument("--model-id", default=MODEL_ID)
    parser.add_argument("--model-revision", default=MODEL_REVISION)
    parser.add_argument("--backend", choices=("transformers", "vllm"), default="transformers")
    parser.add_argument("--vllm-server-url", default="http://127.0.0.1:8000")
    parser.add_argument("--vllm-model-name")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--adapter-path", type=Path)
    parser.add_argument("--adapter-id")
    parser.add_argument("--adapter-revision")
    parser.add_argument("--training-dataset-sha256")
    parser.add_argument("--provider", default="local")
    parser.add_argument("--hardware", default="local")
    parser.add_argument("--image-or-environment", default="local Python with cached Transformers stack")
    parser.add_argument("--inference-stack", default="TransformersSubprocessBackend")
    args = parser.parse_args()
    if args.model_id != MODEL_ID or args.model_revision != MODEL_REVISION:
        raise ValueError("Evaluation is restricted to the pinned Qwen3-4B base model revision")
    if args.adapter_id is not None:
        approved_adapters = {
            (V1.adapter_repo_id, V1.adapter_revision),
        }
        if (args.adapter_id, args.adapter_revision) not in approved_adapters:
            raise ValueError("Adapter evaluation must use the immutable approved V1 revision")
    elif args.adapter_revision is not None:
        raise ValueError("adapter_revision requires the approved adapter repository ID")
    if args.backend == "vllm":
        if not args.vllm_model_name:
            raise ValueError("--vllm-model-name is required for a local vLLM server")
        backend_factory = partial(
            VLLMLoopbackBackend,
            server_url=args.vllm_server_url,
            served_model_name=args.vllm_model_name,
        )
    else:
        if args.vllm_model_name is not None or args.vllm_server_url != "http://127.0.0.1:8000":
            raise ValueError("vLLM options require --backend vllm")
        backend_factory = TransformersSubprocessBackend
    if args.manifest.exists():
        raise FileExistsError(f"Refusing to overwrite run manifest: {args.manifest}")
    manifest = run_inference(
        args.input,
        args.output,
        prompt_variant=args.prompt_variant,
        seed=args.seed,
        request_limit=args.request_limit,
        input_token_limit=args.input_token_limit,
        output_token_limit=args.output_token_limit,
        timeout_seconds=args.timeout_seconds,
        model_id=args.model_id,
        model_revision=args.model_revision,
        device=args.device,
        adapter_path=str(args.adapter_path) if args.adapter_path else None,
        adapter_id=args.adapter_id,
        adapter_revision=args.adapter_revision,
        training_dataset_sha256=args.training_dataset_sha256,
        startup_timeout_seconds=args.startup_timeout_seconds,
        execution_metadata={
            "provider": args.provider,
            "hardware": args.hardware,
            "image_or_environment": args.image_or_environment,
            "inference_stack": (
                "loopback vLLM OpenAI-compatible Chat Completions API"
                if args.backend == "vllm"
                else args.inference_stack
            ),
        },
        backend_factory=backend_factory,
    )
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(manifest, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    sys.stdout.write(json.dumps(manifest, sort_keys=True, indent=2) + "\n")
    return 0 if manifest["failed_request_count"] == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
