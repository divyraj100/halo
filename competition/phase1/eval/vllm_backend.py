"""No-retry client for an explicitly local vLLM OpenAI-compatible server."""

from __future__ import annotations

import ipaddress
import json
import time
from collections.abc import Mapping
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from .runner import GenerationResult


def _local_base_url(value: str) -> str:
    parsed = urlsplit(value)
    if parsed.scheme != "http" or not parsed.hostname or parsed.username or parsed.password:
        raise ValueError("vLLM endpoint must be an unauthenticated loopback HTTP URL")
    if parsed.path not in ("", "/") or parsed.query or parsed.fragment:
        raise ValueError("vLLM endpoint must be a server origin without path, query, or fragment")
    host = parsed.hostname.casefold()
    try:
        loopback = ipaddress.ip_address(host).is_loopback
    except ValueError:
        loopback = host == "localhost"
    if not loopback:
        raise ValueError("vLLM endpoint must use localhost or a loopback IP")
    return f"http://{parsed.netloc}"


class VLLMLoopbackBackend:
    """Connect to one loopback vLLM Chat Completions server, with no retries."""

    def __init__(
        self,
        *,
        model_id: str,
        model_revision: str,
        adapter_path: str | None = None,
        device: str = "cuda:0",
        local_files_only: bool = True,
        startup_timeout_seconds: float = 900.0,
        server_url: str = "http://127.0.0.1:8000",
        served_model_name: str,
    ) -> None:
        del device, local_files_only
        if not model_id or not model_revision:
            raise ValueError("Pinned base model identity is required for vLLM evaluation")
        if adapter_path is not None and not Path(adapter_path).is_dir():
            raise ValueError("Adapter path must be a recovered local directory")
        if not served_model_name or len(served_model_name) > 256:
            raise ValueError("A bounded vLLM served-model name is required")
        if startup_timeout_seconds <= 0:
            raise ValueError("startup_timeout_seconds must be positive")
        self.model_id = model_id
        self.model_revision = model_revision
        self.adapter_path = adapter_path
        self.server_url = _local_base_url(server_url)
        self.served_model_name = served_model_name
        self.startup_timeout_seconds = startup_timeout_seconds
        self.startup_seconds: float | None = None
        self.startup_stage_durations: list[dict[str, object]] = []
        self.dependency_versions: dict[str, str | None] | None = None
        self._opener = build_opener(_RejectRedirects())

    def start(self) -> float:
        started = time.monotonic()
        request = Request(f"{self.server_url}/v1/models", method="GET")
        try:
            with self._opener.open(request, timeout=self.startup_timeout_seconds) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except (HTTPError, URLError, TimeoutError, OSError, json.JSONDecodeError) as error:
            raise RuntimeError(f"Local vLLM readiness check failed: {type(error).__name__}") from error
        entries = payload.get("data") if isinstance(payload, dict) else None
        model_names = {
            item.get("id") for item in entries
            if isinstance(item, dict) and isinstance(item.get("id"), str)
        } if isinstance(entries, list) else set()
        if self.served_model_name not in model_names:
            raise RuntimeError("Requested vLLM model name is not listed by the local server")
        self.startup_seconds = time.monotonic() - started
        self.startup_stage_durations = [{
            "stage": "vllm_loopback_model_readiness",
            "duration_seconds": self.startup_seconds,
        }]
        return self.startup_seconds

    def __call__(
        self,
        messages: Mapping[str, str],
        seed: int,
        decoding: Mapping[str, object],
        bounds: Mapping[str, object],
    ) -> GenerationResult:
        if set(messages) != {"system", "user"} or not all(isinstance(value, str) for value in messages.values()):
            raise ValueError("vLLM request must contain exactly the frozen system and user messages")
        if decoding.get("do_sample") is not False:
            raise ValueError("This frozen evaluation requires deterministic non-sampling decoding")
        output_limit = bounds.get("output_token_limit")
        timeout = bounds.get("timeout_seconds")
        input_limit = bounds.get("input_token_limit")
        if type(output_limit) is not int or not 1 <= output_limit <= 256:
            raise ValueError("Output token limit is invalid")
        if type(input_limit) is not int or input_limit < 1:
            raise ValueError("Input token limit is invalid")
        if type(timeout) not in (int, float) or timeout <= 0:
            raise ValueError("Per-request timeout is invalid")
        payload = {
            "model": self.served_model_name,
            "messages": [
                {"role": "system", "content": messages["system"]},
                {"role": "user", "content": messages["user"]},
            ],
            "temperature": 0.0,
            "top_p": 1.0,
            "seed": seed,
            "n": 1,
            "max_tokens": output_limit,
            "stream": False,
        }
        request = Request(
            f"{self.server_url}/v1/chat/completions",
            data=json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        started = time.monotonic()
        try:
            with self._opener.open(request, timeout=float(timeout)) as response:
                result = json.loads(response.read().decode("utf-8"))
        except (HTTPError, URLError, TimeoutError, OSError, json.JSONDecodeError) as error:
            raise RuntimeError(f"Local vLLM generation failed: {type(error).__name__}") from error
        elapsed = time.monotonic() - started
        choices = result.get("choices") if isinstance(result, dict) else None
        if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
            raise ValueError("vLLM response must contain exactly one choice")
        message = choices[0].get("message")
        text = message.get("content") if isinstance(message, dict) else None
        usage = result.get("usage")
        prompt_tokens = usage.get("prompt_tokens") if isinstance(usage, dict) else None
        completion_tokens = usage.get("completion_tokens") if isinstance(usage, dict) else None
        if not isinstance(text, str):
            raise ValueError("vLLM response content must be text")
        if type(prompt_tokens) is not int or type(completion_tokens) is not int:
            raise ValueError("vLLM response is missing exact prompt/completion token usage")
        if prompt_tokens > input_limit or completion_tokens > output_limit:
            raise ValueError("vLLM response exceeded the approved token bounds")
        return GenerationResult(
            text=text,
            input_tokens=prompt_tokens,
            output_tokens=completion_tokens,
            latency_seconds=elapsed,
            execution_stage="vllm_chat_completion",
            execution_stage_durations=[{"stage": "vllm_chat_completion", "duration_seconds": elapsed}],
        )

    def close(self) -> None:
        """The caller owns the local server process; the backend does not stop it."""


class _RejectRedirects(HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, message, headers, newurl):
        del request, fp, code, message, headers, newurl
        return None
