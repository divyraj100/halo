from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from competition.phase1.data import public_datasets
from competition.phase1.data.public_datasets import DatasetArtifact


class PublicDatasetTests(unittest.TestCase):
    def test_public_artifact_revisions_and_counts_are_pinned(self) -> None:
        self.assertEqual(dataset_fields(), {
            "training": (
                "divyraj0100/halo-theagents-v1-dataset",
                "21fe3e0258abdc2075bd69f3d04c92cee26cd4c0",
                "train.jsonl",
                616,
                "5d75beb64cf739d7ea91ad72b0baa36706d827c00ef50dc3a1c8c0460efe4e47",
            ),
            "clean-dev": (
                "divyraj0100/halo-theagents-clean-dev-v1",
                "4832e4734edb6401d9dc86a8e748c3ea28fa84e7",
                "clean-dev.jsonl",
                160,
                "23085a638c707d9ccfc75281d5bd3fee36b93afa296dc87f8f961972fb802a71",
            ),
        })

    def test_materialization_copies_verifies_and_reuses_real_files(self) -> None:
        data = (json.dumps({"messages": [
            {"role": "user", "content": "Question"},
            {"role": "assistant", "content": "Answer"},
        ]}, separators=(",", ":")) + "\n").encode()
        artifact = DatasetArtifact("owner/data", "1" * 40, "train.jsonl", 1, hashlib.sha256(data).hexdigest())
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source.jsonl"
            source.write_bytes(data)
            calls = []

            def downloader(received):
                calls.append(received)
                return source

            first = public_datasets._materialize_dataset("training", artifact, root / "output", downloader)
            second = public_datasets._materialize_dataset("training", artifact, root / "output", downloader)

            self.assertEqual(first, second)
            self.assertEqual(first.read_bytes(), data)
            self.assertEqual(calls, [artifact])
            self.assertEqual(list(first.parent.glob("*.tmp")), [])

    def test_bad_download_is_not_materialized(self) -> None:
        artifact = DatasetArtifact("owner/data", "1" * 40, "train.jsonl", 1, "0" * 64)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source.jsonl"
            source.write_text('{"messages":[]}\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                public_datasets._materialize_dataset(
                    "training", artifact, root / "output", lambda _: source
                )
            self.assertFalse((root / "output" / "training" / "train.jsonl").exists())
            self.assertEqual(list((root / "output" / "training").iterdir()), [])

    def test_existing_wrong_artifact_fails_without_downloading(self) -> None:
        data = b'{"messages":[]}\n'
        artifact = DatasetArtifact("owner/data", "1" * 40, "train.jsonl", 1, "0" * 64)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            target = root / "training" / "train.jsonl"
            target.parent.mkdir()
            target.write_bytes(data)
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                public_datasets._materialize_dataset(
                    "training", artifact, root, lambda _: self.fail("must not download")
                )

    def test_hub_download_is_anonymous_and_revision_pinned(self) -> None:
        calls = []
        module = types.ModuleType("huggingface_hub")
        module.hf_hub_download = lambda **kwargs: calls.append(kwargs) or "cache-file.jsonl"
        with patch.dict(sys.modules, {"huggingface_hub": module}):
            result = public_datasets.download_public_file(public_datasets.DATASETS["training"])
        self.assertEqual(result, Path("cache-file.jsonl"))
        self.assertEqual(calls[0]["revision"], public_datasets.DATASETS["training"].revision)
        self.assertIs(calls[0]["token"], False)
        self.assertEqual(calls[0]["repo_type"], "dataset")


def dataset_fields() -> dict[str, tuple]:
    return {
        kind: (
            artifact.repo_id,
            artifact.revision,
            artifact.filename,
            artifact.rows,
            artifact.sha256,
        )
        for kind, artifact in public_datasets.DATASETS.items()
    }


if __name__ == "__main__":
    unittest.main()
