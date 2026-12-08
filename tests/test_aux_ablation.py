import copy
import json
import tempfile
import unittest
from pathlib import Path

import torch

from src.model import JournalPAC, joint_loss
from tests.test_pilot import TinyEncoder
from tools.audit_common import ROOT, read_json, sha256
from tools.build_dev_error_review import select_cases
from tools.run_aux_ablation import check_run, effective_config, summary, training_config


class AuxiliaryAblationTests(unittest.TestCase):
    def test_only_reporting_fields_are_ignored_for_reuse(self):
        original = read_json(ROOT / "configs/full_dev_v1.json")
        resolved = dict(original, output_dir="new", smoke_output_dir="new_smoke", experiment_id="new",
                        variants=["multitask"])
        self.assertEqual(training_config(original), training_config(resolved))
        for key, value in {"dropout": 0.1, "target_loss_weight": 0.0, "epochs": 8,
                           "model_revision": "different", "selection_metric": "accuracy"}.items():
            changed = dict(resolved, **{key: value})
            self.assertNotEqual(training_config(original), training_config(changed))

    def test_same_forward_rng_and_graph_with_expected_auxiliary_gradients(self):
        master = read_json(ROOT / "configs/aux_ablation_v1.json")
        base = read_json(ROOT / master["base_config"])
        base.update(cnn_filters=4, gradient_checkpointing=False)
        ids = torch.arange(16).reshape(2, 8)
        mask = torch.ones_like(ids)
        batch = {"main_labels": torch.tensor([0, 2]),
                 "target_labels": torch.tensor([[0, 1, 2, 3, 0], [1, 2, 3, 0, 1]]),
                 "span_labels": torch.tensor([[-100, 0, 1, 0, 1, 0, 1, -100]] * 2)}
        signatures, initial, first_outputs, rng_states = [], [], [], []
        for arm, weights in master["arms"].items():
            torch.manual_seed(42)
            config = dict(base, **weights)
            model = JournalPAC(config, "multitask", TinyEncoder())
            signatures.append([(name, tuple(value.shape)) for name, value in model.state_dict().items()])
            initial.append(copy.deepcopy(model.state_dict()))
            first, second = model(ids, mask), model(ids, mask)
            first_outputs.append(first["main"].detach().clone())
            rng_states.append(torch.get_rng_state().clone())
            loss = joint_loss(first, second, batch, config)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            for head in model.target_heads:
                norm = float(head.weight.grad.abs().sum())
                self.assertEqual(norm > 0, weights["target_loss_weight"] > 0, arm)
            self.assertEqual(float(model.span_head.weight.grad.abs().sum()) > 0,
                             weights["span_loss_weight"] > 0, arm)
            self.assertGreater(float(model.classifier.weight.grad.abs().sum()), 0, arm)
        for index in range(1, 4):
            self.assertEqual(signatures[0], signatures[index])
            for name, value in initial[0].items():
                self.assertTrue(torch.equal(value, initial[index][name]))
            self.assertTrue(torch.equal(first_outputs[0], first_outputs[index]))
            self.assertTrue(torch.equal(rng_states[0], rng_states[index]))

    def test_smoke_configuration_keeps_loss_and_graph(self):
        original = read_json(ROOT / "configs/full_dev_v1.json")
        smoke = effective_config(original, True)
        self.assertEqual(smoke["train_limit"], 24)
        self.assertEqual(smoke["dev_limit"], 12)
        self.assertEqual(smoke["epochs"], 1)
        for key in ("target_loss_weight", "span_loss_weight", "dropout", "model_revision"):
            self.assertEqual(original[key], smoke[key])
        self.assertEqual(original["epochs"], 5)

    def test_partial_summary_does_not_claim_complete_and_pairs_same_seed(self):
        master = read_json(ROOT / "configs/aux_ablation_v1.json")
        outcomes = []
        for arm, seed, f1 in (("mts", 42, 0.7), ("m0", 42, 0.6), ("m0", 2024, 0.8)):
            result = {"primary_dev": {"macro_f1": f1, "accuracy": 0.9,
                      "per_class": [{"precision": 0.5, "recall": 0.5, "f1": 0.5}] * 3,
                      "confusion_matrix": [[10, 2, 1], [3, 4, 1], [2, 1, 5]]}}
            outcomes.append({"arm": arm, "seed": seed, "result": result})
        report = summary(master, {}, outcomes, False)
        self.assertFalse(report["complete"])
        self.assertFalse(report["significance_claim"])
        contrast = next(p for p in report["paired_macro_f1_deltas"] if p["candidate"] == "mts" and p["control"] == "m0")
        self.assertEqual(set(contrast["by_seed"]), {"42"})
        self.assertAlmostEqual(contrast["mean"], 0.1)
        self.assertEqual(report["factorial_interaction_by_seed"], {})

    def test_completed_run_rejects_modified_inputs_and_incomplete_updates(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            config = read_json(ROOT / "configs/full_dev_v1.json")
            path = folder / "config.json"
            path.write_text(json.dumps(config), encoding="utf-8")
            predictions = folder / "dev_predictions.jsonl"
            predictions.write_text('{"gold": 0, "prediction": 0}\n', encoding="utf-8")
            expected = {"code_sha256": {"trainer": "frozen"}, "environment": {"torch": "frozen"},
                        "data_manifest_sha256": "frozen", "subset_fingerprints": {"dev": "frozen"},
                        "parameters": 100, "trainable_parameters": 100}
            metadata = {**expected, "config_sha256": sha256(path), "config": config,
                        "variant": "multitask", "seed": 42, "smoke_only": False,
                        "test_loaded": False, "updates_per_epoch": 2}
            result = {"variant": "multitask", "seed": 42, "test_loaded": False, "smoke_only": False,
                      "updates_completed": 10, "best_epoch": 4,
                      "dev_predictions_sha256": sha256(predictions)}

            def store(meta, score):
                (folder / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
                (folder / "result.json").write_text(json.dumps(score), encoding="utf-8")

            store(metadata, result)
            check_run(folder, path, config, 42, False, expected)
            for changed in (dict(metadata, seed=2024), dict(metadata, parameters=101),
                            dict(metadata, environment={"torch": "changed"}),
                            dict(metadata, config=dict(config, target_loss_weight=0.0))):
                store(changed, result)
                with self.assertRaises(ValueError):
                    check_run(folder, path, config, 42, False, expected)
            for changed in (dict(result, test_loaded=True), dict(result, updates_completed=9),
                            dict(result, dev_predictions_sha256="changed"), dict(result, best_epoch=6)):
                store(metadata, changed)
                with self.assertRaises(ValueError):
                    check_run(folder, path, config, 42, False, expected)
            store(metadata, result)
            path.write_text(json.dumps(dict(config, epochs=8)), encoding="utf-8")
            with self.assertRaises(ValueError):
                check_run(folder, path, config, 42, False, expected)

    def test_blinded_sampling_is_stable_and_has_correct_and_mixed_controls(self):
        rows = [{"row_id": "persistent", "main_label": 1},
                {"row_id": "correct", "main_label": 0},
                {"row_id": "mixed", "main_label": 2}]
        predictions = {"a": {"persistent": {"prediction": 0}, "correct": {"prediction": 0}, "mixed": {"prediction": 2}},
                       "b": {"persistent": {"prediction": 0}, "correct": {"prediction": 0}, "mixed": {"prediction": 0}}}
        selected = select_cases(rows, predictions)
        self.assertEqual(selected, select_cases(list(reversed(rows)), predictions))
        self.assertEqual({category for category, _ in selected},
                         {"persistent_harmful_to_clean", "all_correct_control", "mixed_outcomes_control"})
        self.assertEqual(len({row["row_id"] for _, row in selected}), 3)


if __name__ == "__main__":
    unittest.main()
