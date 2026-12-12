from __future__ import annotations

import hashlib

from competition.phase1.data.generate_v1_training import generate

V1_TRAIN_SHA256 = "5d75beb64cf739d7ea91ad72b0baa36706d827c00ef50dc3a1c8c0460efe4e47"


def test_regenerates_exact_v1_training_artifact_train_only(tmp_path):
    output = tmp_path / "train.jsonl"
    manifest = generate(output, seed=1729, pairs_per_category=40)

    assert manifest["rows"] == 616
    assert hashlib.sha256(output.read_bytes()).hexdigest() == V1_TRAIN_SHA256
    assert manifest["output_sha256"] == V1_TRAIN_SHA256
    assert manifest["false_premise_correction_count"] == 8
    assert len(manifest["false_premise_corrected_train_ids"]) == 8
    assert sum(map(len, manifest["category_train_groups"].values())) == 77
    assert manifest["source_split"] == "train"
    assert manifest["dev_rows_generated"] is False
    assert manifest["test_rows_generated"] is False
    assert manifest["holdout_files_read"] is False


def test_train_generator_refuses_to_overwrite_existing_artifacts(tmp_path):
    output = tmp_path / "train.jsonl"
    output.write_text("existing\n", encoding="utf-8")

    try:
        generate(output, seed=1729, pairs_per_category=40)
    except FileExistsError as error:
        assert "Refusing to overwrite" in str(error)
    else:
        raise AssertionError("existing training artifacts must not be overwritten")
