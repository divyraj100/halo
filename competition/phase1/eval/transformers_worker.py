"""Private JSONL worker used only by TransformersSubprocessBackend."""

from __future__ import annotations

import argparse
import contextlib
import importlib.metadata
import json
import platform
import re
import sys
import time
import traceback
from collections.abc import Mapping


def _emit(value: dict) -> None:
    sys.__stdout__.write(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n")
    sys.__stdout__.flush()


_SECRET_PATTERNS = (
    (re.compile(r"(?i)(authorization\s*:\s*bearer\s+)[^\s,;]+"), r"\1[REDACTED]"),
    (re.compile(r"(?i)(\b(?:TOKEN|ACCESS_TOKEN|REFRESH_TOKEN|HF_TOKEN|HUGGINGFACE_HUB_TOKEN|HUGGING_FACE_HUB_TOKEN|HF_API_TOKEN|GITHUB_TOKEN|MODAL_TOKEN_ID|MODAL_TOKEN_SECRET|API_KEY|X_API_KEY|PASSWORD|SECRET)\s*[:=]\s*)[^\s,;]+"), r"\1[REDACTED]"),
    (re.compile(r"\b(?:hf_[A-Za-z0-9]{8,}|ghp_[A-Za-z0-9]{8,}|github_pat_[A-Za-z0-9_]{8,}|glpat-[A-Za-z0-9_-]{8,}|sk-[A-Za-z0-9_-]{8,})\b"), "[REDACTED_TOKEN]"),
    (re.compile(r"(?i)(https?://)[^/@\s:]+:[^/@\s]+@"), r"\1[REDACTED]@"),
)


def sanitize_diagnostic(value: str) -> str:
    for pattern, replacement in _SECRET_PATTERNS:
        value = pattern.sub(replacement, value)
    return value


def exception_diagnostics(error: BaseException) -> dict[str, str]:
    return {
        "exception_type": type(error).__name__,
        "exception_message": sanitize_diagnostic(str(error)),
        "traceback": sanitize_diagnostic("".join(traceback.format_exception(type(error), error, error.__traceback__))),
    }


def dependency_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {"python": platform.python_version()}
    for name, distribution in (
        ("torch", "torch"),
        ("transformers", "transformers"),
        ("tokenizers", "tokenizers"),
        ("accelerate", "accelerate"),
        ("peft", "peft"),
        ("huggingface_hub", "huggingface-hub"),
        ("whitehalo", "whitehalo"),
        ("modal", "modal"),
    ):
        try:
            versions[name] = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def extract_input_ids(encoded):
    """Normalize tensors, mappings, and Transformers BatchEncoding results."""
    input_ids = getattr(encoded, "input_ids", None)
    if input_ids is None and isinstance(encoded, Mapping):
        input_ids = encoded.get("input_ids")
    if input_ids is None:
        input_ids = encoded
    if not hasattr(input_ids, "shape") or len(input_ids.shape) < 2:
        raise TypeError("chat_template_input_ids_must_be_a_batched_tensor")
    return input_ids


def generate_one(
    tokenizer,
    model,
    chat,
    torch_module,
    seed: int,
    *,
    input_token_limit: int,
    output_token_limit: int,
    timeout_seconds: float,
    do_sample: bool = False,
    mark_stage=None,
) -> dict:
    """Shared bounded generation path for the Modal baseline and local evaluator."""
    if mark_stage:
        mark_stage("chat_template")
    encoded = tokenizer.apply_chat_template(
        chat,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
    )
    if mark_stage:
        mark_stage("normalize_input_ids")
    input_ids = extract_input_ids(encoded)
    input_tokens = int(input_ids.shape[-1])
    if input_tokens > input_token_limit:
        raise ValueError("input_token_limit_exceeded")
    input_ids = input_ids.to(model.device)
    torch_module.manual_seed(seed)
    if mark_stage:
        mark_stage("model_generate")
    generated = model.generate(
        input_ids=input_ids,
        max_new_tokens=output_token_limit,
        do_sample=do_sample,
        num_beams=1,
        use_cache=True,
        max_time=timeout_seconds,
        pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
    )
    new_ids = generated[0, input_tokens:]
    output_tokens = int(new_ids.numel())
    if output_tokens > output_token_limit:
        raise ValueError("output_token_limit_exceeded")
    if output_tokens == 0:
        raise RuntimeError("empty_generation_output")
    if mark_stage:
        mark_stage("decode_output")
    return {
        "raw_output": tokenizer.decode(new_ids, skip_special_tokens=True),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
    }


def _load_model(args: argparse.Namespace, mark_stage=None):
    if mark_stage:
        mark_stage("import_model_dependencies")
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("Requested CUDA device is unavailable")
    if not args.device.startswith(("cuda", "cpu")):
        raise RuntimeError("Only explicit local CPU or CUDA devices are supported")
    dtype = torch.bfloat16 if args.device.startswith("cuda") else torch.float32
    options = {
        "revision": args.model_revision,
        "local_files_only": args.local_files_only,
        "trust_remote_code": False,
    }
    with contextlib.redirect_stdout(sys.stderr):
        if mark_stage:
            mark_stage("load_tokenizer")
        tokenizer = AutoTokenizer.from_pretrained(args.model_id, **options)
        if mark_stage:
            mark_stage("load_model")
        model = AutoModelForCausalLM.from_pretrained(
            args.model_id,
            torch_dtype=dtype,
            device_map=args.device,
            **options,
        )
        if args.adapter_path:
            if mark_stage:
                mark_stage("load_adapter")
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, args.adapter_path, is_trainable=False)
    if mark_stage:
        mark_stage("initialize_model")
    model.eval()
    return torch, tokenizer, model


def _serve(args: argparse.Namespace) -> int:
    started = time.monotonic()
    dependency_info = dependency_versions()
    startup_stage_durations = []
    startup_stage = "load_model"
    startup_stage_started = time.monotonic()

    def mark_startup_stage(name: str) -> None:
        nonlocal startup_stage, startup_stage_started
        now = time.monotonic()
        startup_stage_durations.append({"stage": startup_stage, "duration_seconds": round(now - startup_stage_started, 6)})
        startup_stage = name
        startup_stage_started = now

    try:
        torch, tokenizer, model = _load_model(args, mark_startup_stage)
        dependency_info = dependency_versions()
    except Exception as error:
        diagnostics = exception_diagnostics(error)
        _emit({
            "event": "error",
            "execution_stage": startup_stage,
            "execution_stage_durations": startup_stage_durations + [{
                "stage": startup_stage,
                "duration_seconds": round(time.monotonic() - startup_stage_started, 6),
            }],
            "dependency_versions": dependency_info,
            "error_type": diagnostics["exception_type"],
            "error_message": diagnostics["exception_message"],
            "error_traceback": diagnostics["traceback"],
        })
        return 2
    _emit({
        "event": "ready",
        "startup_seconds": time.monotonic() - started,
        "dependency_versions": dependency_info,
        "execution_stage_durations": startup_stage_durations + [{
            "stage": startup_stage,
            "duration_seconds": round(time.monotonic() - startup_stage_started, 6),
        }],
    })
    for line in sys.stdin:
        request = {}
        request_started = time.monotonic()
        request_stage = "parse_request"
        request_stage_started = request_started
        request_stage_durations = []

        def mark_request_stage(name: str) -> None:
            nonlocal request_stage, request_stage_started
            now = time.monotonic()
            request_stage_durations.append({
                "stage": request_stage,
                "duration_seconds": round(now - request_stage_started, 6),
            })
            request_stage = name
            request_stage_started = now

        try:
            request = json.loads(line)
            request_id = request["request_id"]
            messages = request["messages"]
            limits = request["limits"]
            decoding = request["decoding"]
            if set(messages) != {"system", "user"}:
                raise ValueError("invalid messages schema")
            if type(decoding.get("max_new_tokens")) is not int or decoding["max_new_tokens"] < 1:
                raise ValueError("invalid output token limit")
            if decoding["max_new_tokens"] > limits["output_token_limit"]:
                raise ValueError("output token limit exceeded")
            mark_request_stage("build_chat")
            chat = [
                {"role": "system", "content": messages["system"]},
                {"role": "user", "content": messages["user"]},
            ]
            with contextlib.redirect_stdout(sys.stderr):
                generated = generate_one(
                    tokenizer,
                    model,
                    chat,
                    torch,
                    int(request["seed"]),
                    input_token_limit=int(limits["input_token_limit"]),
                    output_token_limit=decoding["max_new_tokens"],
                    timeout_seconds=float(limits["timeout_seconds"]),
                    do_sample=bool(decoding.get("do_sample", False)),
                    mark_stage=mark_request_stage,
                )
            mark_request_stage("request_complete")
            request_stage_durations.append({
                "stage": request_stage,
                "duration_seconds": round(time.monotonic() - request_stage_started, 6),
            })
            _emit({
                "event": "result",
                "request_id": request_id,
                "text": generated["raw_output"],
                "input_tokens": generated["input_tokens"],
                "output_tokens": generated["output_tokens"],
                "latency_seconds": time.monotonic() - request_started,
                "execution_stage": request_stage,
                "execution_stage_durations": request_stage_durations,
                "dependency_versions": dependency_info,
            })
        except Exception as error:
            diagnostics = exception_diagnostics(error)
            request_stage_durations.append({
                "stage": request_stage,
                "duration_seconds": round(time.monotonic() - request_stage_started, 6),
            })
            _emit({
                "event": "error",
                "request_id": request.get("request_id") if isinstance(request, dict) else None,
                "error_type": diagnostics["exception_type"],
                "error_message": diagnostics["exception_message"],
                "error_traceback": diagnostics["traceback"],
                "execution_stage": request_stage,
                "execution_stage_durations": request_stage_durations,
                "dependency_versions": dependency_info,
            })
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--model-revision", required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("--adapter-path")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--local-files-only", action="store_true")
    mode.add_argument("--allow-hub-download", action="store_true")
    args = parser.parse_args()
    args.local_files_only = not args.allow_hub_download
    return _serve(args)


if __name__ == "__main__":
    raise SystemExit(main())
