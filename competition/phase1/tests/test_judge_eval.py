from __future__ import annotations

import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from competition.phase1.data.scenario import (
    EvidenceEvent,
    Expected,
    Policy,
    Query,
    Scenario,
    write_scenarios,
)
from competition.phase1.eval import judge_eval
from competition.phase1.eval.judge_eval import evaluate_model
from competition.phase1.eval.model_registry import V1
from competition.phase1.eval.runner import GenerationResult


class FixtureBackend:
    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def start(self):
        return 0.001

    def __call__(self, messages, seed, decoding, limits):
        return GenerationResult(
            text=json.dumps({"decision": "abstain", "value": None, "evidence_ids": [], "next_state": None}),
            input_tokens=8,
            output_tokens=12,
            latency_seconds=0.002,
        )

    def close(self):
        return None


class JudgeEvaluationTests(unittest.TestCase):
    def test_public_adapter_download_uses_immutable_root_layout_without_token(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for name, _ in V1.adapter_files:
                (root / name).write_bytes(b"fixture")
            calls = []

            def fake_snapshot_download(_calls=calls, _root=root, **kwargs):
                _calls.append(kwargs)
                return str(_root)

            hub_module = types.ModuleType("huggingface_hub")
            hub_module.snapshot_download = fake_snapshot_download
            with (
                patch.dict(sys.modules, {"huggingface_hub": hub_module}),
                patch.object(judge_eval, "verify_adapter_files") as verify,
            ):
                result = judge_eval._download_public_adapter(V1)

            self.assertEqual(result, root)
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0]["repo_id"], "divyraj0100/theagents-qwen3-4b-v1")
            self.assertEqual(calls[0]["revision"], "a0668f39b1b5a4579a4aea36a4d048cb9d9aef56")
            self.assertIs(calls[0]["token"], False)
            self.assertEqual(
                set(calls[0]["allow_patterns"]),
                {"adapter_config.json", "adapter_model.safetensors"},
            )
            self.assertEqual(V1.adapter_source_revision, "81ca1389f9c51c271e4b8e3d3185cd22e13f1a8a")
            verify.assert_called_once_with(V1, root)

    def test_one_model_contract_writes_label_free_inputs_and_seed_scores(self):
        scenario = Scenario(
            scenario_id="fixture-one",
            family_id="fixture-family-one",
            domain="software",
            split="dev",
            records=(
                EvidenceEvent(
                    record_id="record-one",
                    recorded_at="2026-01-01T00:00:00Z",
                    effective_from="2026-01-01T00:00:00Z",
                    effective_until=None,
                    actor_role="administrator",
                    authority_rank=5,
                    scope="project",
                    action_type="set",
                    target_entity="deadline",
                    value="Friday",
                    source_reference="fixture-record",
                ),
            ),
            query=Query(
                question="What is the deadline?",
                as_of="2026-01-02T00:00:00Z",
                scope="project",
                target_entity="deadline",
                requester_role="member",
                operation="read",
            ),
            policy=Policy(
                policy_id="policy-one",
                authorized_roles=("administrator", "member"),
                revocation_roles=("administrator",),
            ),
            expected=Expected(
                decision="allow",
                value="Friday",
                evidence_sets=(("record-one",),),
            ),
            difficulty_labels=("clean-checkout-fixture",),
        )
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            dataset = root / "dev.jsonl"
            write_scenarios(dataset, [scenario])
            output = root / "result"
            result = evaluate_model(
                eval_data=dataset,
                output_directory=output,
                seeds=(1729, 2718, 31415),
                prompt_variants=("standard",),
                clean_dev_only=False,
                backend_factory=FixtureBackend,
            )
            self.assertEqual(result["status"], "complete")
            self.assertEqual(result["provenance"], "test_stub")
            self.assertEqual(result["run_manifest_count"], 3)
            self.assertEqual([row["seed"] for row in result["runs"]], [1729, 2718, 31415])
            inference_input = (output / "inputs-standard.jsonl").read_text(encoding="utf-8")
            self.assertNotIn('"expected"', inference_input)
            self.assertNotIn('"family_id"', inference_input)
            self.assertNotIn('"split"', inference_input)
            for seed in (1729, 2718, 31415):
                self.assertTrue((output / "standard" / f"seed-{seed}" / "manifest.json").is_file())
                self.assertTrue((output / "standard" / f"seed-{seed}" / "raw_outputs.jsonl").is_file())

    def test_clean_checkout_runner_rejects_model_revision_drift(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            dataset = root / "empty.jsonl"
            dataset.write_text("{}\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "selected pinned model identity"):
                evaluate_model(
                    eval_data=dataset,
                    output_directory=root / "result",
                    model_revision="0" * 40,
                    backend_factory=FixtureBackend,
                )


if __name__ == "__main__":
    unittest.main()
