"""A process-isolated Transformers chat backend with hard per-request termination."""

from __future__ import annotations

import json
import os
import queue
import re
import subprocess
import sys
import threading
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .runner import GenerationResult
from .transformers_worker import sanitize_diagnostic


MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"
MODEL_REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
_REVISION_RE = re.compile(r"^[0-9a-f]{40}$")
_STOP = object()
_MAX_WORKER_STDERR_BYTES = 65536


def _worker_project_root() -> Path:
    """Resolve the package root explicitly for the isolated child interpreter."""
    root = Path(__file__).resolve().parents[3]
    worker_module = root / "competition" / "phase1" / "eval" / "transformers_worker.py"
    if not worker_module.is_file():
        raise RuntimeError("Could not resolve the source root for the local inference worker")
    return root


class InferenceWorkerError(RuntimeError):
    """A sanitized remote inference exception plus its execution diagnostics."""

    def __init__(self, response: Mapping[str, Any]) -> None:
        self.diagnostics = {
            "exception_type": response.get("error_type", "InferenceWorkerError"),
            "exception_message": response.get("error_message", "Inference worker returned an error event"),
            "traceback": response.get("error_traceback"),
            "execution_stage": response.get("execution_stage"),
            "execution_stage_durations": response.get("execution_stage_durations"),
            "dependency_versions": response.get("dependency_versions"),
        }
        super().__init__(
            f"{self.diagnostics['exception_type']}: {self.diagnostics['exception_message']}"
        )


def _worker_environment() -> dict[str, str]:
    """Pass only model-cache/runtime variables; never inherit access tokens."""
    allowed = (
        "PATH",
        "SYSTEMROOT",
        "WINDIR",
        "TEMP",
        "TMP",
        "HOME",
        "HF_HOME",
        "HF_HUB_CACHE",
        "TRANSFORMERS_CACHE",
        "CUDA_VISIBLE_DEVICES",
    )
    environment = {key: os.environ[key] for key in allowed if key in os.environ}
    environment.update({"HF_HUB_DISABLE_TELEMETRY": "1", "TOKENIZERS_PARALLELISM": "false"})
    return environment


class TransformersSubprocessBackend:
    """Run a local Transformers model behind a JSONL subprocess protocol.

    The default model and revision are locked to the approved project choice. Model
    files are local-only unless ``allow_hub_download`` is explicitly enabled.
    Killing the child process enforces a hard request wall-time limit; timed-out
    requests are not retried and permanently stop this backend instance.
    """

    def __init__(
        self,
        *,
        model_id: str = MODEL_ID,
        model_revision: str = MODEL_REVISION,
        adapter_path: str | None = None,
        device: str = "cuda:0",
        local_files_only: bool = True,
        startup_timeout_seconds: float = 900.0,
    ) -> None:
        if model_id != MODEL_ID or model_revision != MODEL_REVISION:
            raise ValueError("Model changes require an approved project decision and pinned revision")
        if not _REVISION_RE.fullmatch(model_revision):
            raise ValueError("model_revision must be a full immutable 40-character Hub commit")
        if startup_timeout_seconds <= 0:
            raise ValueError("startup_timeout_seconds must be positive")
        self.model_id = model_id
        self.model_revision = model_revision
        self.adapter_path = adapter_path
        self.device = device
        self.local_files_only = local_files_only
        self.startup_timeout_seconds = startup_timeout_seconds
        self._process: subprocess.Popen[str] | None = None
        self._responses: queue.Queue[dict[str, Any] | object] = queue.Queue()
        self._reader: threading.Thread | None = None
        self._stderr_reader: threading.Thread | None = None
        self._stderr_lock = threading.Lock()
        self._stderr_tail = bytearray()
        self._worker_cwd = _worker_project_root()
        self._lock = threading.Lock()
        self._request_id = 0
        self._stopped = False
        self.startup_seconds: float | None = None
        self.dependency_versions: dict[str, str | None] | None = None
        self.startup_stage_durations: list[dict[str, Any]] | None = None

    def start(self) -> float:
        """Start once and wait for the model-loaded handshake."""
        with self._lock:
            if self._stopped:
                raise RuntimeError("Backend is stopped; create a new instance after diagnosing the failure")
            if self._process is not None:
                return self.startup_seconds or 0.0
            command = [
                sys.executable,
                "-m",
                "competition.phase1.eval.transformers_worker",
                "--model-id",
                self.model_id,
                "--model-revision",
                self.model_revision,
                "--device",
                self.device,
                "--local-files-only" if self.local_files_only else "--allow-hub-download",
            ]
            if self.adapter_path is not None:
                command.extend(("--adapter-path", self.adapter_path))
            started = time.monotonic()
            try:
                self._process = subprocess.Popen(
                    command,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    bufsize=1,
                    env=_worker_environment(),
                    cwd=str(self._worker_cwd),
                )
            except OSError as error:
                self._stopped = True
                raise RuntimeError("Could not start the local inference worker") from error
            self._stderr_reader = threading.Thread(target=self._read_stderr, daemon=True)
            self._stderr_reader.start()
            self._reader = threading.Thread(target=self._read_responses, daemon=True)
            self._reader.start()
        try:
            response = self._responses.get(timeout=self.startup_timeout_seconds)
        except queue.Empty as error:
            self._terminate()
            details = self._process_exit_details()
            raise TimeoutError(
                "Local model load exceeded startup timeout; no retry was attempted; "
                + json.dumps(details, sort_keys=True)
            ) from error
        elapsed = time.monotonic() - started
        if response is _STOP:
            details = self._process_exit_details()
            self._terminate()
            raise RuntimeError(
                "Local inference worker exited before reporting readiness; "
                + json.dumps(details, sort_keys=True)
            )
        if response.get("event") != "ready":
            self._terminate()
            raise InferenceWorkerError(response)
        self.startup_seconds = elapsed
        self.dependency_versions = response.get("dependency_versions")
        self.startup_stage_durations = response.get("execution_stage_durations")
        return elapsed

    def _read_responses(self) -> None:
        process = self._process
        if process is None or process.stdout is None:
            self._responses.put(_STOP)
            return
        try:
            for line in process.stdout:
                try:
                    value = json.loads(line)
                except json.JSONDecodeError:
                    self._responses.put({"event": "error", "error_type": "InvalidWorkerProtocol"})
                    continue
                if isinstance(value, dict):
                    self._responses.put(value)
        finally:
            self._responses.put(_STOP)

    def _read_stderr(self) -> None:
        process = self._process
        if process is None or process.stderr is None:
            return
        try:
            for line in process.stderr:
                encoded = sanitize_diagnostic(line).encode("utf-8", errors="replace")
                with self._stderr_lock:
                    self._stderr_tail.extend(encoded)
                    if len(self._stderr_tail) > _MAX_WORKER_STDERR_BYTES:
                        del self._stderr_tail[:-_MAX_WORKER_STDERR_BYTES]
        except (OSError, ValueError):
            return

    def _process_exit_details(self) -> dict[str, Any]:
        process = self._process
        exit_code = process.poll() if process is not None else None
        if process is not None and exit_code is None:
            try:
                exit_code = process.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                self._terminate()
                exit_code = process.poll()
        if self._stderr_reader is not None:
            self._stderr_reader.join(timeout=1.0)
        with self._stderr_lock:
            stderr_tail = bytes(self._stderr_tail).decode("utf-8", errors="replace")
        return {
            "exit_code": exit_code,
            "worker_cwd": str(self._worker_cwd),
            "stderr_tail": sanitize_diagnostic(stderr_tail[-_MAX_WORKER_STDERR_BYTES:]) or "<empty>",
        }

    def __call__(
        self,
        messages: Mapping[str, str],
        seed: int,
        decoding: Mapping[str, Any],
        limits: Mapping[str, Any],
    ) -> GenerationResult:
        with self._lock:
            if self._stopped:
                raise RuntimeError("Backend has stopped; no automatic worker restart is allowed")
            if self._process is None:
                self.start()
            process = self._process
            if process is None or process.poll() is not None or process.stdin is None:
                self._stopped = True
                raise RuntimeError("Local inference worker is not running")
            self._request_id += 1
            request_id = self._request_id
            request = {
                "request_id": request_id,
                "messages": dict(messages),
                "seed": seed,
                "decoding": dict(decoding),
                "limits": dict(limits),
            }
            try:
                process.stdin.write(json.dumps(request, separators=(",", ":"), allow_nan=False) + "\n")
                process.stdin.flush()
            except (OSError, BrokenPipeError) as error:
                self._terminate()
                raise RuntimeError("Local inference worker input failed") from error
        timeout = float(limits["timeout_seconds"])
        try:
            response = self._responses.get(timeout=timeout)
        except queue.Empty as error:
            self._terminate()
            raise TimeoutError("Inference request exceeded hard timeout; no retry was attempted") from error
        if response is _STOP:
            self._stopped = True
            raise RuntimeError("Local inference worker stopped during a request")
        if response.get("request_id") != request_id:
            self._terminate()
            raise RuntimeError("Local inference worker returned an out-of-order response")
        if response.get("event") != "result":
            raise InferenceWorkerError(response)
        return GenerationResult(
            text=response["text"],
            input_tokens=response["input_tokens"],
            output_tokens=response["output_tokens"],
            latency_seconds=response["latency_seconds"],
            execution_stage=response.get("execution_stage"),
            execution_stage_durations=response.get("execution_stage_durations"),
            dependency_versions=response.get("dependency_versions"),
        )

    def close(self) -> None:
        """Stop the worker; a failed or timed-out worker is not automatically restarted."""
        with self._lock:
            if self._process is None:
                self._stopped = True
                return
            if self._process.stdin is not None and self._process.poll() is None:
                try:
                    self._process.stdin.close()
                except OSError:
                    pass
        try:
            self._process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self._terminate()
        self._stopped = True

    def _terminate(self) -> None:
        process = self._process
        if process is not None and process.poll() is None:
            process.kill()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass
        self._stopped = True

    def __enter__(self) -> "TransformersSubprocessBackend":
        self.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
