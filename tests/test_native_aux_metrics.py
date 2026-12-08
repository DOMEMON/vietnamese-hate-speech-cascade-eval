"""Synthetic metric, projection and DEV-only boundary tests; no model/GPU/data."""
import contextlib
import io
import math
import unittest

from src.alignment import encode_aligned
from tools.evaluate_native_aux_dev import (
    DATA_DIR, aggregate_runs, character_f1, dev_view_path, make_parser,
    per_target_diagnostics, project_prediction, raw_projection, span_metrics, target_metrics, target_set,
)


class PieceTokenizer:
    pad_token_id = 1

    def __init__(self, pieces):
        self.pieces = pieces

    def tokenize(self, text):
        return list(self.pieces)

    def convert_tokens_to_ids(self, tokens):
        return list(range(10, 10 + len(tokens)))

    def encode(self, text, add_special_tokens=False):
        return self.convert_tokens_to_ids(self.pieces)

    def num_special_tokens_to_add(self, pair=False):
        return 2

    def build_inputs_with_special_tokens(self, ids):
        return [0] + ids + [2]

    def get_special_tokens_mask(self, ids, already_has_special_tokens=False):
        return [1] + [0] * len(ids) + [1]


def example(raw, segmented, gold):
    return {"row_id": "synthetic", "text": raw, "model_text": segmented,
            "span_indices": gold, "main_label": -100, "target_labels": [-100] * 5}


def span_record(raw="a", segmented="a", gold=None, pieces=None, labels=None, length=8):
    row = example(raw, segmented, [0] if gold is None else gold)
    projection = raw_projection(row, PieceTokenizer(["a"] if pieces is None else pieces), length)
    prediction = project_prediction(projection, [0, 1, 0, 0, 0, 0, 0, 0] if labels is None else labels)
    return {**projection, "predicted_raw_indices": prediction}


class TargetMetricTests(unittest.TestCase):
    def test_absent_clean_offensive_hate(self):
        states = [0, 1, 2, 3, 0]
        self.assertEqual(target_set(states), {1, 2, 3})
        self.assertEqual(target_set(states, True), {(1, 1), (2, 2), (3, 3)})
        for with_level in (False, True):
            score = target_metrics([states], [states], with_level)
            self.assertEqual(score["harmonic_of_mean_pr_f1"], 1)

    def test_wrong_target_right_level_is_not_a_match(self):
        for with_level in (False, True):
            score = target_metrics([[2, 0, 0, 0, 0]], [[0, 2, 0, 0, 0]], with_level)
            self.assertEqual(score["harmonic_of_mean_pr_f1"], 0)
            self.assertEqual(score["micro_positive_set_diagnostic"]["tp"], 0)

    def test_right_target_wrong_level(self):
        gold, pred = [[1, 0, 0, 0, 0]], [[3, 0, 0, 0, 0]]
        self.assertEqual(target_metrics(gold, pred)["harmonic_of_mean_pr_f1"], 1)
        self.assertEqual(target_metrics(gold, pred, True)["harmonic_of_mean_pr_f1"], 0)

    def test_exact_notebook_empty_denominator_behavior(self):
        empty, positive = [0] * 5, [1, 0, 0, 0, 0]
        for gold, pred in ((empty, empty), (empty, positive), (positive, empty)):
            metric = target_metrics([gold], [pred])
            self.assertEqual(metric["mean_example_precision"], 0)
            self.assertEqual(metric["mean_example_recall"], 0)
            self.assertEqual(metric["harmonic_of_mean_pr_f1"], 0)
            self.assertTrue(metric["aggregate_zero_pr_extension_used"])
        mixed = target_metrics([empty, positive], [empty, positive])
        self.assertEqual(mixed["harmonic_of_mean_pr_f1"], 0.5)
        self.assertEqual(mixed["both_empty_rows"], 1)

    def test_harmonic_of_mean_pr_is_not_mean_f1_or_micro(self):
        gold = [[1, 1, 0, 0, 0], [1, 0, 0, 0, 0]]
        pred = [[1, 0, 0, 0, 0], [1, 1, 1, 0, 0]]
        metric = target_metrics(gold, pred)
        self.assertAlmostEqual(metric["mean_example_precision"], 2 / 3)
        self.assertEqual(metric["mean_example_recall"], 0.75)
        self.assertAlmostEqual(metric["harmonic_of_mean_pr_f1"], 12 / 17)
        self.assertNotAlmostEqual(metric["harmonic_of_mean_pr_f1"], (2 / 3 + 0.5) / 2)
        self.assertAlmostEqual(metric["micro_positive_set_diagnostic"]["f1"], 4 / 7)

    def test_malformed_or_unobserved_targets_rejected(self):
        for states in ([0] * 4, [-100] * 5, [4] * 5, [0.0] * 5, [True] * 5):
            with self.assertRaises(ValueError):
                target_set(states)
        with self.assertRaises(ValueError):
            target_metrics([], [])
        with self.assertRaises(ValueError):
            target_metrics([[0] * 5], [])

    def test_rare_class_diagnostics_keep_all_targets_and_all_states(self):
        diagnostics = per_target_diagnostics([[0, 1, 3, 2, 0]], [[0, 3, 0, 2, 0]])
        self.assertEqual(len(diagnostics), 5)
        religion = diagnostics[2]
        self.assertEqual(religion["target"], "religion/creed")
        self.assertEqual(religion["per_state"][3]["gold_support"], 1)
        self.assertEqual(religion["per_state"][3]["f1"], 0)
        self.assertEqual(religion["per_state"][0]["predicted_count"], 1)
        self.assertEqual(religion["confusion_matrix_gold_rows_predicted_columns"][3][0], 1)
        absent = diagnostics[4]
        self.assertEqual([s["gold_support"] for s in absent["per_state"]], [1, 0, 0, 0])
        self.assertEqual([s["f1"] for s in absent["per_state"]], [1, 0, 0, 0])
        self.assertEqual(absent["four_state_macro_f1_diagnostic_not_native"], 0.25)

    def test_rare_class_diagnostics_reject_missing_annotations(self):
        with self.assertRaises(ValueError):
            per_target_diagnostics([[-100] * 5], [[0] * 5])


class CharacterMetricTests(unittest.TestCase):
    def test_both_empty_and_one_empty_conventions(self):
        for convention in (0, 1):
            self.assertEqual(character_f1([], [], convention), convention)
            self.assertEqual(character_f1([], [2], convention), 0)
            self.assertEqual(character_f1([2], [], convention), 0)
        with self.assertRaises(ValueError):
            character_f1([], [], 0.5)

    def test_character_sets_overlap_and_duplicate_predictions(self):
        self.assertAlmostEqual(character_f1([0, 1, 6], [0, 1, 4, 5]), 4 / 7)
        self.assertEqual(character_f1([1, 2], [1, 1, 2]), 1)
        self.assertEqual(character_f1([0], [1]), 0)

    def test_mean_example_character_f1_not_micro(self):
        records = [span_record(), span_record(raw="abc", segmented="abc", gold=[0, 1, 2],
                                             pieces=["abc"], labels=[0] * 8)]
        metric = span_metrics(records)
        self.assertEqual(metric["conventions"]["both_empty_1"]["all_rows_mean_f1"], 0.5)
        self.assertEqual(metric["micro_character_set_supported_diagnostic"]["f1"], 0.4)

    def test_empty_conventions_reported_separately(self):
        record = span_record(gold=[], labels=[0] * 8)
        metric = span_metrics([record])
        self.assertEqual(metric["conventions"]["both_empty_1"]["all_rows_mean_f1"], 1)
        self.assertEqual(metric["conventions"]["both_empty_0"]["all_rows_mean_f1"], 0)

    def test_failure_is_never_silently_empty_or_dropped(self):
        failed = span_record(raw="a", segmented="b", pieces=["b"])
        self.assertIsNone(failed["predicted_raw_indices"])
        metric = span_metrics([span_record(), failed])
        self.assertEqual(metric["coverage"]["total_rows"], 2)
        self.assertEqual(metric["coverage"]["supported_fraction"], 0.5)
        self.assertEqual(metric["coverage"]["gold_characters_failed_rows"], 1)
        score = metric["conventions"]["both_empty_1"]
        self.assertEqual(score["supported_rows_mean_example_f1"], 1)
        self.assertIsNone(score["all_rows_mean_f1"])
        self.assertEqual(score["all_rows_failure_zero_lower_bound"], 0.5)
        self.assertEqual(score["all_rows_failure_one_upper_bound"], 1)
        failed["predicted_raw_indices"] = []
        with self.assertRaises(ValueError):
            span_metrics([failed])

    def test_all_failed_is_undefined_with_bounds(self):
        metric = span_metrics([span_record(raw="a", segmented="b", pieces=["b"])])
        score = metric["conventions"]["both_empty_1"]
        self.assertIsNone(score["supported_rows_mean_example_f1"])
        self.assertEqual(score["all_rows_failure_zero_lower_bound"], 0)
        self.assertEqual(score["all_rows_failure_one_upper_bound"], 1)
        with self.assertRaises(ValueError):
            span_metrics([])


class RawProjectionTests(unittest.TestCase):
    def test_unicode_codepoints_not_utf8_bytes_or_utf16_units(self):
        row = example("\u1ebf \U0001f642", "\u1ebf \U0001f642", [2])
        projection = raw_projection(row, PieceTokenizer(["\u1ebf", "\U0001f642"]), 8)
        self.assertEqual(projection["raw_length"], 3)
        self.assertEqual(project_prediction(projection, [0, 0, 1, 0, 0, 0, 0, 0]), [2])

    def test_decomposed_unicode_preserved_and_normalization_rejected(self):
        row = example("e\u0301", "e\u0301", [0, 1])
        projection = raw_projection(row, PieceTokenizer(["e\u0301"]), 8)
        self.assertEqual(project_prediction(projection, [0, 1, 0]), [0, 1])
        row["model_text"] = "\u00e9"
        changed = raw_projection(row, PieceTokenizer(["\u00e9"]), 8)
        self.assertEqual(changed["projection_issue"], "segmentation_changed_nonspace_characters")

    def test_pyvi_underscore_join_excludes_space_and_special_padding(self):
        row = example("xin chao", "xin_chao", [4, 5, 6, 7])
        tokenizer = PieceTokenizer(["xin_@@", "chao"])
        projection = raw_projection(row, tokenizer, 8)
        self.assertEqual(projection["token_raw_indices"], [[0, 1, 2], [4, 5, 6, 7]])
        self.assertEqual(project_prediction(projection, [1, 0, 1, 1, 1, 1, 1, 1]), [4, 5, 6, 7])
        payload, audit = encode_aligned(row, tokenizer, 8)
        self.assertIsNone(audit["issue"])
        self.assertEqual([payload["span_labels"][i] for i in projection["active_token_positions"]], [0, 1])

    def test_repeated_tokens_monotonic_not_first_occurrence_find(self):
        row = example("ha ha", "ha ha", [3, 4])
        projection = raw_projection(row, PieceTokenizer(["ha", "ha"]), 8)
        self.assertEqual(project_prediction(projection, [0, 0, 1, 0]), [3, 4])

    def test_raw_underscore_is_not_discarded(self):
        record = span_record(raw="a_b", segmented="a_b", gold=[1], pieces=["a_b"])
        self.assertEqual(record["predicted_raw_indices"], [0, 1, 2])

    def test_gold_whitespace_not_removed_or_filled(self):
        record = span_record(raw="a b", segmented="a_b", gold=[0, 1, 2], pieces=["a_b"])
        self.assertEqual(record["predicted_raw_indices"], [0, 2])
        self.assertEqual(record["gold_unprojectable"], [1])
        self.assertEqual(character_f1(record["gold_raw_indices"], record["predicted_raw_indices"]), 0.8)

    def test_full_raw_gold_survives_truncation(self):
        record = span_record(raw="a b", segmented="a b", gold=[0, 2], pieces=["a", "b"],
                             labels=[1, 1, 1], length=3)
        self.assertTrue(record["truncated"])
        self.assertEqual(record["gold_raw_indices"], [0, 2])
        self.assertEqual(record["gold_beyond_truncation"], [2])
        self.assertEqual(record["predicted_raw_indices"], [0])
        self.assertAlmostEqual(character_f1(record["gold_raw_indices"], record["predicted_raw_indices"]), 2 / 3)

    def test_all_gold_truncated_not_treated_as_alignment_failure(self):
        row = example("a b", "a b", [2])
        tokenizer = PieceTokenizer(["a", "b"])
        payload, audit = encode_aligned(row, tokenizer, 3)
        self.assertEqual(audit["issue"], "positive_span_not_retained_after_truncation")
        self.assertEqual(payload["span_labels"], [-100] * 3)
        projection = raw_projection(row, tokenizer, 3)
        self.assertIsNone(projection["projection_issue"])
        self.assertEqual(projection["gold_raw_indices"], [2])
        self.assertEqual(character_f1([2], project_prediction(projection, [0, 0, 0])), 0)

    def test_offset_failure_and_unconsumed_suffix(self):
        bad = raw_projection(example("abc", "abc", [0]), PieceTokenizer(["<unk>"]), 8)
        self.assertEqual(bad["projection_issue"], "subword_reconstruction_mismatch")
        self.assertIsNone(project_prediction(bad, [0, 1, 0]))
        suffix = raw_projection(example("abc", "abc", [0]), PieceTokenizer(["a"]), 8)
        self.assertEqual(suffix["projection_issue"], "unconsumed_segmented_characters")

    def test_empty_raw_input_is_supported_without_character_predictions(self):
        projection = raw_projection(example("", "", []), PieceTokenizer([]), 4)
        self.assertIsNone(projection["projection_issue"])
        self.assertEqual(project_prediction(projection, [1, 1, 1, 1]), [])

    def test_bad_offsets_labels_lengths_and_budget_rejected(self):
        for gold in ([-1], [1], [0, 0], [0.0], [True], None):
            with self.assertRaises(ValueError):
                raw_projection(example("a", "a", gold), PieceTokenizer(["a"]), 8)
        projection = raw_projection(example("a", "a", [0]), PieceTokenizer(["a"]), 8)
        for labels in ([0], [0, 2, 0], [0, True, 0]):
            with self.assertRaises(ValueError):
                project_prediction(projection, labels)
        with self.assertRaises(ValueError):
            raw_projection(example("a", "a", [0]), PieceTokenizer(["a"]), 1)


class DevBoundaryTests(unittest.TestCase):
    def test_only_fixed_native_dev_views_allowed(self):
        self.assertEqual(dev_view_path("targets_dev"), (DATA_DIR / "targets_dev.jsonl").resolve())
        for name in ("test", "targets_test", "spans_test", "train", "dev", "../test"):
            with self.assertRaises(ValueError):
                dev_view_path(name)
        for path in ("data/raw/vihos/test/test.csv", "data/processed/pilot_v1/train.jsonl",
                     "data/processed/pilot_v1/test.jsonl", "../test.jsonl"):
            with self.assertRaises(ValueError):
                dev_view_path("spans_dev", path)

    def test_cli_has_no_data_checkpoint_split_or_test_override(self):
        parser = make_parser()
        args = parser.parse_args(["--arms", "MT", "MS", "MTS", "--seeds", "42", "2024", "3407", "--device", "cuda"])
        self.assertEqual(args.arms, ["mt", "ms", "mts"])
        self.assertEqual(args.seeds, [42, 2024, 3407])
        self.assertEqual(parser.parse_args([]).device, "cpu")
        for option in ("--split", "--data", "--checkpoint", "--test", "--config", "--output"):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parser.parse_args([option, "test"])

    def test_repeated_run_summary_uses_sample_sd_and_no_maximum(self):
        reports = []
        for seed, correct in ((42, True), (2024, False), (3407, True)):
            metric = target_metrics([[1, 0, 0, 0, 0]], [[1 if correct else 0, 0, 0, 0, 0]])
            reports.append({"arm": "mt", "seed": seed, "target_detection": metric, "target_with_level": metric,
                            "span_characters": span_metrics([span_record()])})
        summary = aggregate_runs(reports)
        self.assertFalse(summary["complete_nine_runs"])
        score = summary["summary"][0]["metrics"]["target_detection.harmonic_of_mean_pr_f1"]
        self.assertAlmostEqual(score["mean"], 2 / 3)
        self.assertAlmostEqual(score["sample_sd"], math.sqrt(1 / 3))
        self.assertNotIn("max", score)


if __name__ == "__main__":
    unittest.main()
