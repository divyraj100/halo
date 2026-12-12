"""Immutable identities allowed in Phase 1 matched evaluation runs."""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

BASE_MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"
BASE_MODEL_REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
ADAPTER_REPO_ID = "divyraj0100/theagents-qwen3-4b-v1"
PUBLIC_V1_ADAPTER_REVISION = "a0668f39b1b5a4579a4aea36a4d048cb9d9aef56"
EVALUATED_V1_SOURCE_REVISION = "81ca1389f9c51c271e4b8e3d3185cd22e13f1a8a"


@dataclass(frozen=True)
class AdapterFile:
    size_bytes: int
    sha256: str


@dataclass(frozen=True)
class ModelIdentity:
    key: str
    model_id: str
    model_revision: str
    adapter_repo_id: str | None = None
    adapter_revision: str | None = None
    adapter_source_revision: str | None = None
    adapter_hub_subfolder: str | None = None
    adapter_files: tuple[tuple[str, AdapterFile], ...] = ()
    training_dataset_sha256: str | None = None
    recovery_status: str = "base_model_revision_pinned"

    def manifest(self) -> dict[str, Any]:
        value = asdict(self)
        value["adapter_files"] = {
            name: asdict(file_info) for name, file_info in self.adapter_files
        }
        return value


BASE = ModelIdentity(
    key="base",
    model_id=BASE_MODEL_ID,
    model_revision=BASE_MODEL_REVISION,
)
V1 = ModelIdentity(
    key="v1",
    model_id=BASE_MODEL_ID,
    model_revision=BASE_MODEL_REVISION,
    adapter_repo_id=ADAPTER_REPO_ID,
    adapter_revision=PUBLIC_V1_ADAPTER_REVISION,
    adapter_source_revision=EVALUATED_V1_SOURCE_REVISION,
    adapter_hub_subfolder=None,
    adapter_files=(
        (
            "adapter_config.json",
            AdapterFile(
                1246,
                "80b1a65b08fd621a208d1cea5dfbeec4f4859b6f1a11949029fb9a1b0eedff10",
            ),
        ),
        (
            "adapter_model.safetensors",
            AdapterFile(
                264309400,
                "dc3d3f2d34c45fb1eb678d24958c0644c92e17147979fe3980a5c05ab31a3186",
            ),
        ),
    ),
    training_dataset_sha256="5d75beb64cf739d7ea91ad72b0baa36706d827c00ef50dc3a1c8c0460efe4e47",
    recovery_status="public adapter revision anonymously verified; bytes match the evaluated source revision",
)
MODEL_IDENTITIES = {item.key: item for item in (BASE, V1)}


def get_model_identity(key: str) -> ModelIdentity:
    """Return one pinned project model; arbitrary model changes fail closed."""
    try:
        return MODEL_IDENTITIES[key]
    except KeyError as error:
        raise ValueError(f"Unsupported Phase 1 model identity: {key!r}") from error


def validate_model_identity(value: dict[str, Any]) -> ModelIdentity:
    """Require an exact manifest match instead of trusting a mutable model alias."""
    if not isinstance(value, dict) or value.get("key") not in MODEL_IDENTITIES:
        raise ValueError("Model identity must name the approved base or V1 revision")
    expected = get_model_identity(value["key"]).manifest()
    if value != expected:
        raise ValueError("Model identity does not match the immutable approved manifest")
    return get_model_identity(value["key"])


def verify_adapter_files(identity: ModelIdentity, adapter_directory: Path) -> None:
    """Require a locally recovered adapter to match its pinned file sizes and SHA-256 values."""
    if not identity.adapter_files:
        raise ValueError("A base-only model identity has no adapter files to verify")
    if adapter_directory.is_symlink() or not adapter_directory.is_dir():
        raise ValueError("Adapter path must be a real recovered directory")
    for name, expected in identity.adapter_files:
        path = adapter_directory / name
        if path.is_symlink() or not path.is_file() or path.stat().st_size != expected.size_bytes:
            raise ValueError(f"Recovered adapter file size or path is invalid: {name}")
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != expected.sha256:
            raise ValueError(f"Recovered adapter SHA-256 does not match the immutable revision: {name}")
