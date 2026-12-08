import unittest

import torch

from src.vicorpreviews_data import attach_groups, select_tensors, validate_config, validate_views
from src.vicorpreviews_metrics import native_span_summary


def row(name, index, text_hash, model_hash=None):
    return {"row_id": f"vicorpreviews/{name}:{index}", "source_split": name,
            "text_group_sha256": text_hash, "model_group_sha256": model_hash or text_hash,
            "category": "CLEAN", "main_label": 0, "target_labels": [-100] * 5,
            "span_indices": None, "span_loss_mask": False}


class NativeDataTests(unittest.TestCase):
    def test_transitive_near_and_model_input_overlap_is_rejected(self):
        views = {"train": [row("train", 0, "a", "model")], "dev": [row("dev", 0, "c")]}
        with self.assertRaises(ValueError):
            attach_groups(views, [("a", "b"), ("b", "c")])
        views["dev"][0]["model_group_sha256"] = "model"
        with self.assertRaises(ValueError):
            attach_groups(views, [])

    def test_missing_targets_stay_missing_and_native_gold_is_validated(self):
        views = attach_groups({"train": [row("train", 0, "a")], "dev": [row("dev", 0, "d")]}, [])
        self.assertEqual(views["train"][0]["target_labels"], [-100] * 5)
        views["train"][0]["target_labels"][0] = 0
        with self.assertRaises(ValueError):
            validate_views(views)

    def test_test_view_and_redirected_data_are_rejected(self):
        with self.assertRaises(ValueError):
            validate_views({"train": [row("train", 0, "a")], "test": [row("test", 0, "b")]})
        config = {"test_evaluation_allowed": False, "protocol_id": "vicorpreviews_native_dev_v1_20261012",
                  "native_arm": "m0", "max_length": 256, "target_loss_weight": 0,
                  "span_loss_weight": 0, "variants": ["multitask"], "data_dir": "data/processed/pilot_v1"}
        with self.assertRaises(ValueError):
            validate_config(config)

    def test_tensor_selection_keeps_gold_masks_and_order(self):
        rows = [row("train", 0, "a"), row("train", 1, "b")]
        values = {"input_ids": torch.tensor([[1, 2], [3, 4]]), "attention_mask": torch.ones(2, 2, dtype=torch.long),
                  "main_labels": torch.zeros(2, dtype=torch.long), "target_labels": torch.full((2, 5), -100),
                  "span_labels": torch.full((2, 2), -100)}
        selected = select_tensors(values, [r["row_id"] for r in rows], rows[::-1], 2)
        self.assertEqual(selected["input_ids"].tolist(), [[3, 4], [1, 2]])
        values["span_labels"][0, 0] = 0
        with self.assertRaises(ValueError):
            select_tensors(values, [r["row_id"] for r in rows], rows, 2)


def span_record(gold, prediction, issue=None):
    return {"gold_available": gold is not None, "gold_raw_indices": gold, "predicted_raw_indices": prediction,
            "projection_issue": issue, "truncated": False, "gold_beyond_truncation": [],
            "gold_unprojectable": [], "raw_nonspace_count": 4, "retained_raw_indices": [0, 1, 2, 3]}


class NativeMetricsTests(unittest.TestCase):
    def test_unknown_gold_does_not_become_empty_success(self):
        r = native_span_summary([span_record(None, []), span_record([], []), span_record([1, 2], [2, 3])])
        self.assertEqual(r["gold_unknown_rows"], 1)
        self.assertEqual(r["positive_gold_mean_character_f1"], 0.5)
        self.assertEqual(r["empty_gold_false_positive_rate"], 0.0)
        self.assertIsNone(r["all_rows_character_f1"])

    def test_failed_projection_is_not_empty_prediction(self):
        r = native_span_summary([span_record([1], None, "changed"), span_record([], [])])
        self.assertEqual(r["gold_known_projection_supported_rows"], 1)
        self.assertEqual(r["known_gold_diagnostics"]["coverage"]["failed_rows"], 1)
        with self.assertRaises(ValueError):
            native_span_summary([span_record([1], [], "changed")])

    def test_positive_recall_and_empty_false_alarm_are_separate(self):
        r = native_span_summary([span_record([1], []), span_record([], [1])])
        self.assertEqual(r["positive_gold_any_prediction_recall"], 0)
        self.assertEqual(r["empty_gold_false_positive_rate"], 1)
        self.assertEqual(r["all_rows_character_f1"], 0)


if __name__ == "__main__":
    unittest.main()
