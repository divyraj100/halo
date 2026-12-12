"""No-retry client for an authenticated OpenAI-compatible vLLM endpoint."""

from __future__ import annotations

import ipaddress
import json
import os
import time
from collections.abc import Mapping
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit, urlunsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from .runner import GenerationResult


def _validated_base_url(value: str) -> tuple[str, bool]:
    parsed = urlsplit(value)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError("vLLM base URL must be an HTTP(S) origin, optionally ending in /v1")
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError("vLLM base URL must not contain credentials, query, or fragment")
    if parsed.path not in {"", "/", "/v1"}:
        raise ValueError("vLLM base URL path must be empty or /v1")
    host = parsed.hostname.casefold()
    try:
        loopback = ipaddress.ip_address(host).is_loopback
    except ValueError:
        loopback = host == "localhost"
    if parsed.scheme == "http" and not loopback:
        raise ValueError("Non-loopback vLLM endpoints must use HTTPS")
    origin = urlunsplit((parsed.scheme, parsed.netloc, "", "", ""))
    return f"{origin}/v1", loopback


class VLLMEndpointBackend:
    """Call one vLLM-compatible endpoint; transport errors stop later requests."""

    def __init__(
        self,
        *,
        model_id: str,
        model_revision: str,
        served_model_name: str,
        base_url: str,
        api_key_env: str | None = "VLLM_API_KEY",
        startup_timeout_seconds: float = 60.0,
        **_unused: object,
    ) -> None:
        if not model_id or not model_revision:
            raise ValueError("The requested model ID and immutable revision metadata are required")
        if not served_model_name or len(served_model_name) > 256:
            raise ValueError("A bounded vLLM served-model name is required")
        if startup_timeout_seconds <= 0:
            raise ValueError("startup_timeout_seconds must be positive")
        self.base_url, loopback = _validated_base_url(base_url)
        api_key = os.environ.get(api_key_env, "") if api_key_env else ""
        if not loopback and not api_key:
            raise ValueError("Remote vLLM endpoint requires a key in the configured environment variable")
        self._headers = {"Accept": "application/json"}
        if api_key:
            self._headers["Authorization"] = f"Bearer {api_key}"
        self.model_id = model_id
        self.model_revision = model_revision
        self.served_model_name = served_model_name
        self.startup_timeout_seconds = startup_timeout_seconds
        self.startup_seconds: float | None = None
        self.startup_stage_durations: list[dict[str, object]] = []
        self.dependency_versions: dict[str, str | None] = {"http_client": "python-urllib"}
        self._opener = build_opener(_RejectRedirects())
        self._stopped = False

    def _request(self, request: Request, timeout: float) -> dict[str, object]:
        if self._stopped:
            raise RuntimeError("vLLM backend stopped after an earlier request failure; no retry was attempted")
        request.add_header("Accept", "application/json")
        for key, value in self._headers.items():
            request.add_header(key, value)
        try:
            with self._opener.open(request, timeout=timeout) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except HTTPError as error:
            self._stopped = True
            raise RuntimeError(f"vLLM endpoint returned HTTP {error.code}; no retry was attempted") from error
        except (URLError, TimeoutError, OSError, json.JSONDecodeError) as error:
            self._stopped = True
            raise RuntimeError(f"vLLM endpoint request failed: {type(error).__name__}; no retry was attempted") from error
        if not isinstance(payload, dict):
            self._stopped = True
            raise ValueError("vLLM endpoint response must be a JSON object")
        return payload

    def start(self) -> float:
        started = time.monotonic()
        payload = self._request(Request(f"{self.base_url}/models", method="GET"), self.startup_timeout_seconds)
        entries = payload.get("data")
        model_names = {
            item.get("id") for item in entries
            if isinstance(item, dict) and isinstance(item.get("id"), str)
        } if isinstance(entries, list) else set()
        if self.served_model_name not in model_names:
            self._stopped = True
            raise RuntimeError("Requested vLLM model name is not listed by the endpoint")
        elapsed = time.monotonic() - started
        self.startup_seconds = elapsed
        self.startup_stage_durations = [{"stage": "vllm_endpoint_readiness", "duration_seconds": elapsed}]
        return elapsed

    def __call__(
        self,
        messages: Mapping[str, str],
        seed: int,
        decoding: Mapping[str, object],
        bounds: Mapping[str, object],
    ) -> GenerationResult:
        if self._stopped:
            raise RuntimeError("vLLM backend is stopped; no request was sent")
        if set(messages) != {"system", "user"} or not all(isinstance(v, str) for v in messages.values()):
            raise ValueError("Evaluation requests must contain exactly the frozen system and user messages")
        output_limit = bounds.get("output_token_limit")
        input_limit = bounds.get("input_token_limit")
        timeout = bounds.get("timeout_seconds")
        if type(output_limit) is not int or not 1 <= output_limit <= 256:
            raise ValueError("Output token limit must be an integer from 1 through 256")
        if type(input_limit) is not int or input_limit < 1:
            raise ValueError("Input token limit must be positive")
        if type(timeout) not in (int, float) or timeout <= 0:
            raise ValueError("Request timeout must be positive")
        if decoding.get("do_sample") is not False:
            raise ValueError("This evaluation client requires deterministic non-sampling decoding")
        if decoding.get("max_new_tokens", output_limit) > output_limit:
            raise ValueError("decoding.max_new_tokens exceeds output_token_limit")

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
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        started = time.monotonic()
        result = self._request(request, float(timeout))
        elapsed = time.monotonic() - started
        choices = result.get("choices")
        if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
            self._stopped = True
            raise ValueError("vLLM response must contain exactly one choice")
        message = choices[0].get("message")
        text = message.get("content") if isinstance(message, dict) else None
        usage = result.get("usage")
        input_tokens = usage.get("prompt_tokens") if isinstance(usage, dict) else None
        output_tokens = usage.get("completion_tokens") if isinstance(usage, dict) else None
        if not isinstance(text, str) or type(input_tokens) is not int or type(output_tokens) is not int:
            self._stopped = True
            raise ValueError("vLLM response must include text and exact prompt/completion token usage")
        if input_tokens > input_limit or output_tokens > output_limit:
            self._stopped = True
            raise ValueError("vLLM response exceeded the configured token bounds")
        return GenerationResult(
            text=text,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_seconds=elapsed,
            execution_stage="vllm_chat_completions",
            execution_stage_durations=[{"stage": "vllm_chat_completions", "duration_seconds": elapsed}],
            dependency_versions=self.dependency_versions,
        )

    def close(self) -> None:
        """The caller owns the vLLM server process and its lifecycle."""


class _RejectRedirects(HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, message, headers, newurl):
        del request, fp, code, message, headers, newurl
        return None
