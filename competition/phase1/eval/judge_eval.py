"""Clean-checkout, one-model Halo evaluation command for the ft-hf manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ..data.scenario import Scenario, read_scenarios
from .compare_frozen_baseline import clean_dev_scenarios
from .infer_jsonl import run_inference
from .model_registry import BASE, MODEL_IDENTITIES, ModelIdentity, verify_adapter_files
from .prompts import PROMPT_VERSION, build_messages
from .score import score_suite
from .transformers_backend import TransformersSubprocessBackend


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json_new(path: Path, value: Any) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")


def _read_output(path: Path, expected_ids: list[str]) -> dict[str, str]:
    """Read the strict inference-output contract without importing paired test tooling."""
    outputs: dict[str, str] = {}
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid inference output JSON at line {line_number}") from error
            legacy_fields = {
                "scenario_id", "raw_output", "input_tokens", "output_tokens",
                "latency_seconds", "error_type",
            }
            diagnostic_fields = {
                "error_message", "error_traceback", "execution_stage",
                "execution_stage_durations", "dependency_versions",
            }
            if not isinstance(item, dict) or frozenset(item) not in {
                frozenset(legacy_fields), frozenset(legacy_fields | diagnostic_fields),
            }:
                raise ValueError(f"Inference output line {line_number} has an unexpected schema")
            if not isinstance(item["scenario_id"], str) or not isinstance(item["raw_output"], str):
                raise ValueError(f"Inference output line {line_number} has invalid values")
            if item["scenario_id"] in outputs:
                raise ValueError("Inference outputs contain duplicate scenario IDs")
            outputs[item["scenario_id"]] = item["raw_output"]
    if list(outputs) != expected_ids:
        raise ValueError("Inference outputs do not contain every input scenario in the original order")
    return outputs


def _write_inputs(path: Path, scenarios: list[Scenario], prompt_variant: str) -> list[str]:
    ids: list[str] = []
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        for scenario in scenarios:
            messages = build_messages(scenario, prompt_variant)
            row = {"scenario_id": scenario.scenario_id, "messages": messages}
            serialized = json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False)
            if "expected" in serialized or "family_id" in serialized or "split" in serialized:
                raise ValueError("Inference input unexpectedly contains labels or split metadata")
            stream.write(serialized + "\n")
            ids.append(scenario.scenario_id)
    return ids


def _download_public_adapter(identity: ModelIdentity) -> Path:
    """Download only the pinned public adapter files, without using a stored token."""
    try:
        from huggingface_hub import (  # noqa: PLC0415 - optional dependency for explicit public-adapter download
            snapshot_download,  # noqa: PLC0415 - optional dependency for explicit public-adapter download
        )
    except ImportError as error:
        raise RuntimeError("huggingface_hub is required for --download-public-adapter") from error
    if not identity.adapter_repo_id or not identity.adapter_files:
        raise ValueError("Pinned adapter identity is missing its public Hub repository or file manifest")
    subfolder = identity.adapter_hub_subfolder
    adapter_names = [name for name, _ in identity.adapter_files]
    patterns = adapter_names if subfolder is None else [
        *(f"{subfolder}/{name}" for name in adapter_names),
        *(f"{subfolder}/exports/{name}" for name in adapter_names),
    ]
    snapshot = Path(snapshot_download(
        repo_id=identity.adapter_repo_id,
        revision=identity.adapter_revision,
        token=False,
        allow_patterns=patterns,
    ))
    candidate_directories = (snapshot,) if subfolder is None else (
        snapshot / subfolder,
        snapshot / subfolder / "exports",
    )
    candidates = [
        directory for directory in candidate_directories
        if all((directory / name).is_file() for name in adapter_names)
    ]
    if len(candidates) != 1:
        raise RuntimeError("Pinned adapter files must resolve from exactly one supported Hub export directory")
    adapter_directory = candidates[0]
    verify_adapter_files(identity, adapter_directory)
    return adapter_directory


def evaluate_model(
    *,
    eval_data: Path,
    output_directory: Path,
    model_id: str = BASE.model_id,
    model_revision: str = BASE.model_revision,
    model_key: str = "base",
    adapter_directory: Path | None = None,
    seeds: tuple[int, ...] = (1729, 2718, 31415),
    prompt_variants: tuple[str, ...] = ("standard", "strong"),
    clean_dev_only: bool = True,
    allow_model_download: bool = False,
    device: str = "cuda:0",
    input_token_limit: int = 16_832,
    output_token_limit: int = 128,
    timeout_seconds: float = 60.0,
    backend_factory: Callable[..., Any] = TransformersSubprocessBackend,
) -> dict[str, Any]:
    """Score one pinned base/adapter identity; inference receives label-free prompts only."""
    identity = MODEL_IDENTITIES.get(model_key)
    if identity is None:
        raise ValueError("model_key must be base or v1")
    if (model_id, model_revision) != (identity.model_id, identity.model_revision):
        raise ValueError("model_id and model_revision must match the selected pinned model identity")
    if len(seeds) < 3 or len(set(seeds)) != len(seeds) or any(type(seed) is not int or seed < 0 for seed in seeds):
        raise ValueError("At least three distinct nonnegative integer seeds are required")
    if not prompt_variants or len(set(prompt_variants)) != len(prompt_variants) or set(prompt_variants) - set(PROMPT_VERSION):
        raise ValueError("prompt_variants must contain standard and/or strong")
    if model_key == BASE.key:
        if adapter_directory is not None:
            raise ValueError("The base identity cannot be given an adapter directory")
        adapter_id = adapter_revision = training_dataset_sha256 = None
    else:
        if adapter_directory is None:
            raise ValueError("A recovered, checksum-verified adapter directory is required")
        verify_adapter_files(identity, adapter_directory)
        adapter_id = identity.adapter_repo_id
        adapter_revision = identity.adapter_revision
        training_dataset_sha256 = identity.training_dataset_sha256
    if input_token_limit < 1 or output_token_limit < 1 or output_token_limit > 256 or timeout_seconds <= 0 or timeout_seconds > 120:
        raise ValueError("Inference limits are outside the bounded Phase 1 contract")
    if output_directory.exists() and any(output_directory.iterdir()):
        raise FileExistsError(f"Refusing to overwrite evaluation artifacts: {output_directory}")
    output_directory.mkdir(parents=True, exist_ok=True)

    scenarios = read_scenarios(eval_data)
    if clean_dev_only:
        scenarios = clean_dev_scenarios(scenarios)
    if not scenarios:
        raise ValueError("Evaluation dataset is empty after applying the selected filter")
    if len({scenario.split for scenario in scenarios}) != 1:
        raise ValueError("Evaluation command must use a single isolated split")
    dataset_split = scenarios[0].split
    scenario_ids = [scenario.scenario_id for scenario in scenarios]
    if len(set(scenario_ids)) != len(scenario_ids):
        raise ValueError("Evaluation dataset contains duplicate scenario IDs")

    results: list[dict[str, Any]] = []
    run_manifests: list[dict[str, Any]] = []
    incomplete = False
    for prompt_variant in prompt_variants:
        input_path = output_directory / f"inputs-{prompt_variant}.jsonl"
        expected_ids = _write_inputs(input_path, scenarios, prompt_variant)
        for seed in seeds:
            run_dir = output_directory / prompt_variant / f"seed-{seed}"
            run_dir.mkdir(parents=True, exist_ok=False)
            output_path = run_dir / "raw_outputs.jsonl"
            manifest = run_inference(
                input_path,
                output_path,
                prompt_variant=prompt_variant,
                seed=seed,
                request_limit=len(scenarios),
                input_token_limit=input_token_limit,
                output_token_limit=output_token_limit,
                timeout_seconds=timeout_seconds,
                model_id=model_id,
                model_revision=model_revision,
                device=device,
                adapter_path=str(adapter_directory) if adapter_directory is not None else None,
                adapter_id=adapter_id,
                adapter_revision=adapter_revision,
                training_dataset_sha256=training_dataset_sha256,
                local_files_only=not allow_model_download,
                execution_metadata={
                    "provider": "local",
                    "hardware": device,
                    "image_or_environment": "caller-provided clean-checkout inference environment",
                    "inference_stack": "TransformersSubprocessBackend",
                },
                backend_factory=backend_factory,
            )
            _write_json_new(run_dir / "manifest.json", manifest)
            run_manifests.append(manifest)
            if not manifest["complete"]:
                incomplete = True
                results.append({
                    "model_key": model_key,
                    "prompt_variant": prompt_variant,
                    "seed": seed,
                    "status": "incomplete",
                    "error_count": manifest["error_count"],
                    "startup_error_diagnostics": manifest.get("startup_error_diagnostics"),
                    "manifest": (run_dir / "manifest.json").as_posix(),
                })
                break
            outputs = _read_output(output_path, expected_ids)
            scored = score_suite(scenarios, outputs)
            results.append({
                "model_key": model_key,
                "prompt_variant": prompt_variant,
                "seed": seed,
                "status": "complete",
                "metrics": scored["metrics"],
                "manifest": (run_dir / "manifest.json").as_posix(),
            })
        if incomplete:
            break

    numeric_metrics: dict[str, dict[str, float]] = {}
    for prompt_variant in prompt_variants:
        seed_results = [row for row in results if row.get("prompt_variant") == prompt_variant and row.get("status") == "complete"]
        if seed_results:
            metric_keys = set(seed_results[0]["metrics"])
            numeric_metrics[prompt_variant] = {
                key: statistics.fmean(float(row["metrics"][key]) for row in seed_results)
                for key in metric_keys
                if all(isinstance(row["metrics"].get(key), (int, float)) for row in seed_results)
            }
    summary = {
        "schema_version": 1,
        "status": "incomplete" if incomplete else "complete",
        "contract": "one pinned model identity scored on a frozen dataset for each requested seed and prompt; output is raw model response scored without repair",
        "model": identity.manifest(),
        "dataset": {
            "path": eval_data.as_posix(),
            "sha256": _sha256(eval_data),
            "split": dataset_split,
            "scenario_count": len(scenarios),
            "scenario_ids_sha256": hashlib.sha256("\n".join(scenario_ids).encode()).hexdigest(),
            "clean_dev_family_filter": clean_dev_only,
        },
        "seeds": list(seeds),
        "prompt_variants": list(prompt_variants),
        "inference_label_boundary": "The inference inputs contain only scenario_id and system/user messages; expected labels remain in the scoring process.",
        "provenance": "live_inference" if backend_factory is TransformersSubprocessBackend else "test_stub",
        "mean_metrics_across_seeds": numeric_metrics,
        "runs": results,
        "run_manifest_count": len(run_manifests),
    }
    _write_json_new(output_directory / "summary.json", summary)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="One-model, three-seed Halo post-training evaluation command.")
    parser.add_argument("--eval-data", type=Path, required=True, help="JSONL scenarios and labels; scoring stays local")
    parser.add_argument("--output-directory", type=Path, required=True, help="New, write-once artifact directory")
    parser.add_argument("--model-key", choices=sorted(MODEL_IDENTITIES), default="base")
    parser.add_argument("--model-id", default=BASE.model_id)
    parser.add_argument("--model-revision", default=BASE.model_revision)
    parser.add_argument("--adapter-directory", type=Path, help="Locally recovered adapter; checksum verified")
    parser.add_argument("--download-public-adapter", action="store_true", help="Download only the pinned public adapter with token=False")
    parser.add_argument("--seeds", type=int, nargs="+", default=(1729, 2718, 31415))
    parser.add_argument("--prompt-variants", choices=sorted(PROMPT_VERSION), nargs="+", default=("standard", "strong"))
    parser.add_argument("--all-dev", action="store_true", help="Do not apply the frozen clean-dev family filter")
    parser.add_argument("--allow-model-download", action="store_true", help="Allow the public pinned base model to be fetched by Transformers")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--input-token-limit", type=int, default=16_832)
    parser.add_argument("--output-token-limit", type=int, default=128)
    parser.add_argument("--timeout-seconds", type=float, default=60.0)
    args = parser.parse_args()
    adapter_directory = args.adapter_directory
    if args.model_key == BASE.key and (adapter_directory is not None or args.download_public_adapter):
        parser.error("base identity cannot use adapter options")
    if args.model_key != BASE.key and adapter_directory is not None and args.download_public_adapter:
        parser.error("choose either --adapter-directory or --download-public-adapter")
    if args.model_key != BASE.key and args.download_public_adapter:
        adapter_directory = _download_public_adapter(MODEL_IDENTITIES[args.model_key])
    try:
        summary = evaluate_model(
            eval_data=args.eval_data,
            output_directory=args.output_directory,
            model_id=args.model_id,
            model_revision=args.model_revision,
            model_key=args.model_key,
            adapter_directory=adapter_directory,
            seeds=tuple(args.seeds),
            prompt_variants=tuple(args.prompt_variants),
            clean_dev_only=not args.all_dev,
            allow_model_download=args.allow_model_download,
            device=args.device,
            input_token_limit=args.input_token_limit,
            output_token_limit=args.output_token_limit,
            timeout_seconds=args.timeout_seconds,
        )
    except (OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))
    sys.stdout.write(json.dumps(summary, sort_keys=True, indent=2, allow_nan=False) + "\n")
    return 0 if summary["status"] == "complete" else 2


if __name__ == "__main__":
    raise SystemExit(main())
