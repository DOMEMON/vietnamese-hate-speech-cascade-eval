import unittest

import numpy as np
import torch

from src.content_data import change_annotations, validate_control


def fixture():
    return {"input_ids": torch.arange(48).reshape(6, 8), "attention_mask": torch.ones(6, 8, dtype=torch.long),
            "main_labels": torch.tensor([0, 0, 1, 1, 2, 2]),
            "target_labels": torch.tensor([[0, 0, 0, -100, 1], [1, 0, 1, -100, 0],
                                            [2, 0, 0, 1, 0], [0, 2, 1, 0, 0],
                                            [-100] * 5, [-100] * 5]),
            "span_labels": torch.tensor([[-100, 0, 1, 1, 0, 0, -100, -100],
                                           [-100, 0, 0, 0, -100, -100, -100, -100],
                                           [-100, 1, 1, 1, -100, -100, -100, -100],
                                           [-100, 1, 0, 1, 0, 1, -100, -100],
                                           [-100] * 8, [-100, 0, 1, 0, 0, -100, -100, -100]])}


class ContentControlTests(unittest.TestCase):
    def test_train_only_scope_and_unknown_arms_rejected(self):
        for split in ("dev", "targets_dev", "spans_dev", "test"):
            with self.assertRaises(ValueError):
                change_annotations(fixture(), "srand", 4, split)
        with self.assertRaises(ValueError):
            change_annotations(fixture(), "unknown", 4)

    def test_controls_preserve_masks_counts_inputs_and_source(self):
        source = fixture()
        before = {key: value.clone() for key, value in source.items()}
        for arm in ("bridge", "tperm", "srand"):
            output, stats = change_annotations(source, arm, 111019)
            validate_control(source, output, arm)
            self.assertEqual(stats["positive_span_tokens"], int(source["span_labels"].eq(1).sum()))
            for key in source:
                self.assertTrue(torch.equal(source[key], before[key]))
        self.assertGreater(change_annotations(source, "srand", 111019)[1]["span_changed_rows"], 0)

    def test_deterministic_control_does_not_consume_training_rng(self):
        torch.manual_seed(17)
        np.random.seed(17)
        torch_before = torch.get_rng_state().clone()
        numpy_before = np.random.get_state()
        first, _ = change_annotations(fixture(), "srand", 111019)
        second, _ = change_annotations(fixture(), "srand", 111019)
        self.assertTrue(torch.equal(first["span_labels"], second["span_labels"]))
        self.assertTrue(torch.equal(torch_before, torch.get_rng_state()))
        np.testing.assert_array_equal(numpy_before[1], np.random.get_state()[1])

    def test_target_vectors_stay_inside_class_and_availability_strata(self):
        source = fixture()
        changed, _ = change_annotations(source, "tperm", 3)
        validate_control(source, changed, "tperm")
        self.assertTrue(torch.equal(source["span_labels"], changed["span_labels"]))
        self.assertTrue(torch.equal(source["target_labels"].eq(-100), changed["target_labels"].eq(-100)))

    def test_invalid_control_changes_are_detected(self):
        source = fixture()
        for key, index, value in (("main_labels", 0, 2), ("span_labels", (0, 0), 1),
                                  ("span_labels", (0, 1), 1), ("target_labels", (0, 0), 3)):
            changed = {name: tensor.clone() for name, tensor in source.items()}
            changed[key][index] = value
            with self.assertRaises(ValueError):
                validate_control(source, changed, "srand")


if __name__ == "__main__":
    unittest.main()
