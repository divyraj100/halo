"""Materialize pinned public V1 dataset artifacts for training and evaluation."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

PHASE1_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class DatasetArtifact:
    repo_id: str
    revision: str
    filename: str
    rows: int
    sha256: str


DATASETS = {
    "training": DatasetArtifact(
        repo_id="divyraj0100/halo-theagents-v1-dataset",
        revision="21fe3e0258abdc2075bd69f3d04c92cee26cd4c0",
        filename="train.jsonl",
        rows=616,
        sha256="5d75beb64cf739d7ea91ad72b0baa36706d827c00ef50dc3a1c8c0460efe4e47",
    ),
    "clean-dev": DatasetArtifact(
        repo_id="divyraj0100/halo-theagents-clean-dev-v1",
        revision="4832e4734edb6401d9dc86a8e748c3ea28fa84e7",
        filename="clean-dev.jsonl",
        rows=160,
        sha256="23085a638c707d9ccfc75281d5bd3fee36b93afa296dc87f8f961972fb802a71",
    ),
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_dataset(path: Path, kind: str, artifact: DatasetArtifact | None = None) -> None:
    artifact = artifact or DATASETS[kind]
    if path.is_symlink() or not path.is_file():
        raise ValueError("Dataset artifact must be a regular local file")
    if sha256_file(path) != artifact.sha256:
        raise ValueError(f"{kind} dataset SHA-256 does not match its pinned public revision")
    rows = 0
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSONL row at line {line_number}") from error
            if not isinstance(row, dict):
                raise ValueError(f"Dataset row {line_number} must be a JSON object")
            if kind == "training":
                messages = row.get("messages")
                if not isinstance(messages, list) or not any(
                    isinstance(message, dict)
                    and message.get("role") == "assistant"
                    and isinstance(message.get("content"), str)
                    and message["content"].strip()
                    for message in messages
                ):
                    raise ValueError(f"Training row {line_number} has no assistant supervision")
            rows += 1
    if rows != artifact.rows:
        raise ValueError(f"{kind} dataset has {rows} rows; expected {artifact.rows}")


def download_public_file(artifact: DatasetArtifact) -> Path:
    """Fetch one file from its immutable public Hub revision without stored credentials."""
    try:
        from huggingface_hub import hf_hub_download  # noqa: PLC0415 - Hub is an image dependency
    except ImportError as error:
        raise RuntimeError("huggingface_hub is required to fetch the published dataset") from error
    downloaded = hf_hub_download(
        repo_id=artifact.repo_id,
        repo_type="dataset",
        filename=artifact.filename,
        revision=artifact.revision,
        token=False,
    )
    return Path(downloaded)


def _materialize_dataset(
    kind: str,
    artifact: DatasetArtifact,
    output_root: Path,
    downloader: Callable[[DatasetArtifact], Path],
) -> Path:
    target = output_root / kind / artifact.filename
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        verify_dataset(target, kind, artifact)
        return target

    source = downloader(artifact)
    if not source.is_file():
        raise ValueError("Hub downloader did not return a regular file")
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=target.parent, prefix=f".{target.name}.", suffix=".tmp", delete=False
        ) as destination:
            temporary_path = Path(destination.name)
            with source.open("rb") as downloaded:
                shutil.copyfileobj(downloaded, destination)
            destination.flush()
            os.fsync(destination.fileno())
        verify_dataset(temporary_path, kind, artifact)
        if target.exists():
            verify_dataset(target, kind, artifact)
            return target
        os.replace(temporary_path, target)
        temporary_path = None
        verify_dataset(target, kind, artifact)
        return target
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def fetch_dataset(kind: str, output_root: Path | None = None) -> Path:
    """Fetch and verify a released dataset; this does not regenerate its examples."""
    try:
        artifact = DATASETS[kind]
    except KeyError as error:
        raise ValueError(f"Unsupported public dataset: {kind!r}") from error
    root = output_root or PHASE1_ROOT / ".local-artifacts" / "public-data"
    return _materialize_dataset(kind, artifact, root, download_public_file)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Fetch a pinned public V1 dataset artifact without Hub authentication."
    )
    parser.add_argument("--kind", choices=sorted(DATASETS), required=True)
    parser.add_argument("--output-root", type=Path)
    args = parser.parse_args()
    try:
        path = fetch_dataset(args.kind, args.output_root)
    except (OSError, RuntimeError, ValueError) as error:
        parser.error(str(error))
    artifact = DATASETS[args.kind]
    sys.stdout.write(json.dumps({
        "kind": args.kind,
        "path": path.resolve().as_posix(),
        "repo_id": artifact.repo_id,
        "revision": artifact.revision,
        "rows": artifact.rows,
        "sha256": artifact.sha256,
        "regenerated": False,
    }, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
