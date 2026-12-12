"""Run a matched, project-owned Base/V1 clean-dev comparison."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

from .judge_eval import _download_public_adapter, evaluate_model
from .model_registry import BASE, MODEL_IDENTITIES, V1
from .prompts import PROMPT_VERSION


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_progress(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".partial")
    with temporary.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _validate_side(summary: dict[str, Any], *, model_key: str, dataset_sha256: str,
                   seeds: tuple[int, ...], prompt_variants: tuple[str, ...]) -> None:
    expected = MODEL_IDENTITIES[model_key]
    if summary.get("status") != "complete":
        raise RuntimeError(f"{model_key} evaluation is incomplete")
    if summary.get("model") != expected.manifest():
        raise ValueError(f"{model_key} evaluation model identity differs from its pinned registry entry")
    dataset = summary.get("dataset")
    if not isinstance(dataset, dict) or dataset.get("sha256") != dataset_sha256:
        raise ValueError(f"{model_key} evaluation did not use the same exact dataset bytes")
    if summary.get("seeds") != list(seeds) or summary.get("prompt_variants") != list(prompt_variants):
        raise ValueError(f"{model_key} evaluation seeds or prompt variants differ from the comparison")
    runs = summary.get("runs")
    expected_pairs = {(prompt, seed) for prompt in prompt_variants for seed in seeds}
    complete_runs = [
        row for row in runs
        if isinstance(row, dict) and row.get("status") == "complete"
    ] if isinstance(runs, list) else []
    actual_pairs = {
        (row.get("prompt_variant"), row.get("seed"))
        for row in complete_runs
    }
    if actual_pairs != expected_pairs or len(complete_runs) != len(expected_pairs):
        raise ValueError(f"{model_key} evaluation is missing or duplicates a requested prompt/seed run")


def _paired_metric_summary(base: dict[str, Any], candidate: dict[str, Any],
                           prompts: tuple[str, ...]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    base_means = base["mean_metrics_across_seeds"]
    candidate_means = candidate["mean_metrics_across_seeds"]
    for prompt in prompts:
        base_metrics = base_means.get(prompt, {})
        candidate_metrics = candidate_means.get(prompt, {})
        common = sorted(set(base_metrics) & set(candidate_metrics))
        result[prompt] = {
            metric: {
                "base": base_metrics[metric],
                "v1": candidate_metrics[metric],
                "absolute_delta": candidate_metrics[metric] - base_metrics[metric],
                "percentage_point_delta": 100 * (candidate_metrics[metric] - base_metrics[metric]),
            }
            for metric in common
            if isinstance(base_metrics[metric], (int, float))
            and isinstance(candidate_metrics[metric], (int, float))
        }
    return result


def run_comparison(
    *, eval_data: Path, output_directory: Path, adapter_directory: Path | None = None,
    download_public_adapter: bool = False, seeds: tuple[int, ...] = (1729, 2718, 31415),
    prompt_variants: tuple[str, ...] = ("standard", "strong"),
    allow_model_download: bool = False, device: str = "cuda:0",
    input_token_limit: int = 16_832, output_token_limit: int = 128,
    timeout_seconds: float = 60.0,
) -> dict[str, Any]:
    """Score Base then V1 with identical input, seeds, prompts, decoding, and bounds.

    A partial run is retained with a terminal status. The output directory is write-once,
    so rerunning cannot silently duplicate completed inference.
    """
    if adapter_directory is not None and download_public_adapter:
        raise ValueError("choose a recovered adapter directory or anonymous public download, not both")
    if not adapter_directory and not download_public_adapter:
        raise ValueError("V1 requires a recovered adapter directory or --download-public-adapter")
    if len(seeds) < 3 or len(set(seeds)) != len(seeds) or any(type(seed) is not int or seed < 0 for seed in seeds):
        raise ValueError("at least three distinct nonnegative integer seeds are required")
    if not prompt_variants or len(set(prompt_variants)) != len(prompt_variants) or set(prompt_variants) - set(PROMPT_VERSION):
        raise ValueError("prompt variants must be standard and/or strong")
    if not eval_data.is_file():
        raise FileNotFoundError("evaluation data file does not exist")
    if output_directory.exists() and (not output_directory.is_dir() or any(output_directory.iterdir())):
        raise FileExistsError("refusing to overwrite comparison artifacts")
    output_directory.mkdir(parents=True, exist_ok=True)
    dataset_sha = _sha256(eval_data)
    report_path = output_directory / "comparison.json"
    report: dict[str, Any] = {
        "schema_version": 1,
        "status": "running",
        "provenance": "project_owned_explicit_base_v1_comparison",
        "dataset": {"path": eval_data.as_posix(), "sha256": dataset_sha},
        "seeds": list(seeds),
        "prompt_variants": list(prompt_variants),
        "models": {
            "base": {"identity": BASE.manifest(), "status": "pending"},
            "v1": {"identity": V1.manifest(), "status": "pending"},
        },
        "conditions": {
            "clean_dev_only": True,
            "input_token_limit": input_token_limit,
            "output_token_limit": output_token_limit,
            "timeout_seconds_per_request": timeout_seconds,
            "device": device,
            "zero_automatic_retries": True,
        },
        "metrics": None,
    }
    _write_progress(report_path, report)
    try:
        base_summary = evaluate_model(
            eval_data=eval_data, output_directory=output_directory / "base",
            model_id=BASE.model_id, model_revision=BASE.model_revision, model_key=BASE.key,
            adapter_directory=None,
            seeds=seeds, prompt_variants=prompt_variants, clean_dev_only=True,
            allow_model_download=allow_model_download, device=device,
            input_token_limit=input_token_limit, output_token_limit=output_token_limit,
            timeout_seconds=timeout_seconds,
        )
        _validate_side(base_summary, model_key=BASE.key, dataset_sha256=dataset_sha,
                       seeds=seeds, prompt_variants=prompt_variants)
        report["models"]["base"].update(status="complete", summary_path="base/summary.json")
        _write_progress(report_path, report)

        resolved_adapter = adapter_directory
        if download_public_adapter:
            resolved_adapter = _download_public_adapter(V1)
        assert resolved_adapter is not None
        candidate_summary = evaluate_model(
            eval_data=eval_data, output_directory=output_directory / "v1",
            model_id=V1.model_id, model_revision=V1.model_revision, model_key=V1.key,
            adapter_directory=resolved_adapter, seeds=seeds, prompt_variants=prompt_variants,
            clean_dev_only=True, allow_model_download=allow_model_download, device=device,
            input_token_limit=input_token_limit, output_token_limit=output_token_limit,
            timeout_seconds=timeout_seconds,
        )
        _validate_side(candidate_summary, model_key=V1.key, dataset_sha256=dataset_sha,
                       seeds=seeds, prompt_variants=prompt_variants)
        report["models"]["v1"].update(status="complete", summary_path="v1/summary.json")
        report["metrics"] = _paired_metric_summary(base_summary, candidate_summary, prompt_variants)
        report["status"] = "complete"
    except Exception as error:
        report["status"] = "incomplete"
        report["failure"] = {"type": type(error).__name__, "message": str(error)}
        _write_progress(report_path, report)
        raise
    _write_progress(report_path, report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Matched pinned Base/V1 Halo clean-dev evaluation.")
    parser.add_argument("--eval-data", type=Path, required=True)
    parser.add_argument("--output-directory", type=Path, required=True, help="new write-once comparison directory")
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--adapter-directory", type=Path, help="independently recovered V1 adapter; checksummed")
    choice.add_argument("--download-public-adapter", action="store_true", help="anonymous pinned Hub download (token=False)")
    parser.add_argument("--seeds", type=int, nargs="+", default=(1729, 2718, 31415))
    parser.add_argument("--prompt-variants", choices=sorted(PROMPT_VERSION), nargs="+", default=("standard", "strong"))
    parser.add_argument("--allow-model-download", action="store_true")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--input-token-limit", type=int, default=16_832)
    parser.add_argument("--output-token-limit", type=int, default=128)
    parser.add_argument("--timeout-seconds", type=float, default=60.0)
    args = parser.parse_args()
    try:
        summary = run_comparison(
            eval_data=args.eval_data, output_directory=args.output_directory,
            adapter_directory=args.adapter_directory,
            download_public_adapter=args.download_public_adapter,
            seeds=tuple(args.seeds), prompt_variants=tuple(args.prompt_variants),
            allow_model_download=args.allow_model_download, device=args.device,
            input_token_limit=args.input_token_limit, output_token_limit=args.output_token_limit,
            timeout_seconds=args.timeout_seconds,
        )
    except (OSError, ValueError, RuntimeError) as error:
        sys.stderr.write(f"evaluation failed: {type(error).__name__}: {error}\n")
        return 2
    sys.stdout.write(json.dumps(summary, sort_keys=True, indent=2, allow_nan=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
