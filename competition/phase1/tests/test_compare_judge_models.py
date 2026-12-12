from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from competition.phase1.eval import compare_judge_models
from competition.phase1.eval.model_registry import MODEL_IDENTITIES


def summary(model_key: str, dataset_sha: str, metric: float) -> dict:
    seeds = [1729, 2718, 31415]
    prompts = ["standard", "strong"]
    return {
        "status": "complete",
        "model": MODEL_IDENTITIES[model_key].manifest(),
        "dataset": {"sha256": dataset_sha},
        "seeds": seeds,
        "prompt_variants": prompts,
        "runs": [
            {"status": "complete", "prompt_variant": prompt, "seed": seed}
            for prompt in prompts for seed in seeds
        ],
        "mean_metrics_across_seeds": {
            prompt: {"joint_decision_success": metric} for prompt in prompts
        },
    }


class MatchedComparisonTests(unittest.TestCase):
    def test_calls_base_and_v1_with_identical_frozen_conditions_and_reports_delta(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            eval_data = root / "dev.jsonl"
            eval_data.write_text("fixture-only; no model inference\n", encoding="utf-8")
            adapter = root / "recovered-v1"
            adapter.mkdir()
            calls: list[dict] = []
            digest = compare_judge_models._sha256(eval_data)

            def fake_evaluate_model(**kwargs):
                calls.append(kwargs)
                key = kwargs["model_key"]
                value = 0.5 if key == "base" else 0.75
                return summary(key, digest, value)

            with patch.object(compare_judge_models, "evaluate_model", side_effect=fake_evaluate_model):
                result = compare_judge_models.run_comparison(
                    eval_data=eval_data,
                    output_directory=root / "comparison",
                    adapter_directory=adapter,
                    allow_model_download=False,
                )

            self.assertEqual(result["status"], "complete")
            self.assertEqual(len(calls), 2)
            self.assertEqual([call["model_key"] for call in calls], ["base", "v1"])
            for key in ("eval_data", "seeds", "prompt_variants", "clean_dev_only", "device",
                        "input_token_limit", "output_token_limit", "timeout_seconds", "allow_model_download"):
                self.assertEqual(calls[0][key], calls[1][key], key)
            self.assertIsNone(calls[0]["adapter_directory"])
            self.assertEqual(calls[1]["adapter_directory"], adapter)
            for prompt in ("standard", "strong"):
                self.assertAlmostEqual(result["metrics"][prompt]["joint_decision_success"]["percentage_point_delta"], 25.0)
            self.assertTrue((root / "comparison" / "comparison.json").is_file())
            with self.assertRaises(FileExistsError):
                compare_judge_models.run_comparison(
                    eval_data=eval_data,
                    output_directory=root / "comparison",
                    adapter_directory=adapter,
                )

    def test_preserves_base_artifacts_and_records_v1_failure_without_retry(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            eval_data = root / "dev.jsonl"
            eval_data.write_text("fixture\n", encoding="utf-8")
            adapter = root / "adapter"
            adapter.mkdir()
            digest = compare_judge_models._sha256(eval_data)
            calls = []

            def fail_v1(**kwargs):
                calls.append(kwargs["model_key"])
                if kwargs["model_key"] == "v1":
                    raise RuntimeError("fixture failure")
                return summary("base", digest, 0.5)

            with (
                patch.object(compare_judge_models, "evaluate_model", side_effect=fail_v1),
                self.assertRaisesRegex(RuntimeError, "fixture failure"),
            ):
                compare_judge_models.run_comparison(
                    eval_data=eval_data,
                    output_directory=root / "comparison",
                    adapter_directory=adapter,
                )
            self.assertEqual(calls, ["base", "v1"])
            self.assertEqual(
                json.loads((root / "comparison" / "comparison.json").read_text())["status"],
                "incomplete",
            )
            with (
                self.assertRaises(FileExistsError),
                patch.object(compare_judge_models, "evaluate_model") as rerun,
            ):
                compare_judge_models.run_comparison(
                    eval_data=eval_data,
                    output_directory=root / "comparison",
                    adapter_directory=adapter,
                )
            rerun.assert_not_called()


if __name__ == "__main__":
    unittest.main()
