import copy
import csv
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pyvi import ViTokenizer

from src.alignment import IGNORE, encode_aligned
from tools import prepare_vicorpreviews_v1 as prep


def source(text, label="CLEAN", spans="[]"):
    return {"review": text, "category": label, "toxic_spans": spans,
            "company_name": "NEVER_USE_COMPANY_METADATA", "reviewer_id": "NEVER_USE_REVIEWER_METADATA"}


def rows(texts, split="train", labels=None, segment=lambda text: text):
    return [prep.adapt_row(source(text, labels[i] if labels else "CLEAN"), split, i, segment)
            for i, text in enumerate(texts)]


def protected(texts=(), segment=lambda text: text):
    return {"exact": {prep.group_id(text) for text in texts},
            "model_pairs": {(prep.group_id(text), prep.group_id(segment(text))) for text in texts},
            "rows": len(texts)}


class PhrasePreparationTests(unittest.TestCase):
    def test_missing_is_not_explicit_empty(self):
        for value in (None, "", " \t\n"):
            indices, diag, reasons = prep.phrase_offsets("clean", value)
            self.assertIsNone(indices)
            self.assertEqual(diag["status"], "missing")
            self.assertEqual(reasons, ["missing_span_field"])
        indices, diag, reasons = prep.phrase_offsets("clean", "[]")
        self.assertEqual(indices, [])
        self.assertTrue(diag["empty"])
        self.assertEqual(reasons, [])

    def test_unicode_offsets_and_unique_overlapping_phrases(self):
        text = "\u00e1 bad word"
        indices, diag, reasons = prep.phrase_offsets(text, '["bad", "bad word"]')
        self.assertEqual(indices, list(range(2, len(text))))
        self.assertEqual(diag["unique_intervals"], [(2, 5), (2, 10)])
        self.assertEqual(reasons, [])

    def test_any_unresolved_phrase_masks_all_including_good_subset(self):
        cases = [('bad and bad safe', '["safe", "bad"]', "repeated_occurrence_entries"),
                 ('bad safe', '["safe", "missing"]', "unmatched_entries"),
                 ('bad safe', '["safe", "safe"]', "duplicate_entries"),
                 ('aaa', '["aa"]', "repeated_occurrence_entries")]
        for text, value, reason in cases:
            with self.subTest(value=value, text=text):
                indices, _, reasons = prep.phrase_offsets(text, value)
                self.assertIsNone(indices)
                self.assertIn(reason, reasons)

    def test_invalid_and_blank_phrase_entries_mask_all(self):
        for value in ('[""]', '[" "]', '["bad", ""]', '[1]', 'null', '{}', 'not-json'):
            with self.subTest(value=value):
                self.assertIsNone(prep.phrase_offsets("bad", value)[0])

    def test_no_normalization_or_case_repair_of_offsets(self):
        for text, phrase in (("a\u0301", "\u00e1"), ("BAD", "bad"), ("bad  word", "bad word")):
            self.assertIsNone(prep.phrase_offsets(text, json.dumps([phrase]))[0])

    def test_raw_fields_model_transformations_and_placeholders_preserved(self):
        raw = " [PERSON]  l\u00e0m vi\u1ec7c \n [COMPANY] "
        item = source(raw, "OFFENSIVE", '["[PERSON]"]')
        row = prep.adapt_row(item, "dev", 12, ViTokenizer.tokenize)
        self.assertEqual(row["text"], raw)
        self.assertEqual(row["model_text"], ViTokenizer.tokenize(raw))
        self.assertEqual(row["toxic_spans_raw"], item["toxic_spans"])
        self.assertIn("[PERSON]", row["text"])
        self.assertIn("[COMPANY]", row["text"])
        self.assertIn("[PERSON]", "".join(row["model_text"].split()))
        self.assertNotIn(item["company_name"], json.dumps(row))
        self.assertNotIn(item["reviewer_id"], json.dumps(row))
        self.assertEqual(row["target_labels"], [IGNORE] * 5)

    def test_nonspace_segmentation_change_masks_whole_row_preserving_raw_intervals(self):
        row = prep.adapt_row(source("a\u0301", "HATE", json.dumps(["a\u0301"])),
                             "train", 0, lambda _: "\u00e1")
        self.assertEqual(row["raw_span_intervals"], [(0, 2)])
        self.assertIsNone(row["span_indices"])
        self.assertFalse(row["span_loss_mask"])
        self.assertEqual(row["text"], "a\u0301")
        self.assertEqual(row["model_text"], "\u00e1")

    def test_native_labels_are_exact_not_inferred_or_normalized(self):
        self.assertEqual(prep.LABELS, {"CLEAN": 0, "OFFENSIVE": 1, "HATE": 2})
        for label, ident in prep.LABELS.items():
            row = prep.adapt_row(source("sample", label, ""), "train", 0, str)
            self.assertEqual(row["main_label"], ident)
            self.assertEqual(row["category"], label)
            self.assertFalse(row["span_loss_mask"])
        for label in ("hate", " HATE", "0", "TOXIC", ""):
            with self.assertRaisesRegex(ValueError, "native label"):
                prep.adapt_row(source("sample", label), "train", 0, str)


class HygienePreparationTests(unittest.TestCase):
    def test_protected_exact_conflicts_and_stable_repetitions(self):
        train = rows(["protected dev", "protected test", "Conflict", " conflict ", "first", "FIRST", "survives"],
                     labels=["CLEAN", "CLEAN", "CLEAN", "HATE", "CLEAN", "CLEAN", "HATE"])
        dev = rows(["protected dev", "protected dev"], "dev")
        original_dev = copy.deepcopy(dev)
        kept, excluded, report = prep.guard_train(train, dev, protected(["protected test"]), [])
        self.assertEqual([r["source_row_index"] for r in kept], [4, 6])
        self.assertEqual(len(excluded), 5)
        self.assertEqual(dev, original_dev)
        self.assertEqual(report["official_dev_rows_preserved"], 2)
        self.assertEqual(report["nonexclusive_reason_counts"]["conflicting_main_labels_for_identical_text"], 2)

    def test_transitive_near_edges_include_opaque_external_bridges(self):
        train = rows(["train one", "train two", "survives"])
        dev = rows(["protected"], "dev")
        edges = [(prep.group_id(a), prep.group_id(b)) for a, b in
                 (("train one", "train two"), ("train two", "external bridge"), ("external bridge", "protected"))]
        kept, excluded, _ = prep.guard_train(train, dev, protected(), edges)
        self.assertEqual([r["text"] for r in kept], ["survives"])
        self.assertEqual(len(excluded), 2)
        self.assertTrue(all("verified_near_component" in r["reasons"] for r in excluded))

    def test_model_collision_with_test_quarantines_train_only(self):
        segment = lambda text: "one_input" if text in {"one input", "one_input"} else text
        train = rows(["one input", "unrelated"], segment=segment)
        dev = rows(["one_input", "one_input"], "dev", segment=segment)
        snapshot = copy.deepcopy(dev)
        kept, excluded, report = prep.guard_train(train, dev, protected(["one_input"], segment), [])
        self.assertEqual([r["text"] for r in kept], ["unrelated"])
        self.assertIn("model_text_in_protected", excluded[0]["reasons"])
        self.assertEqual(dev, snapshot)
        self.assertEqual(report["dev_test_exact_groups_preserved"], 1)

    def test_mixed_near_and_model_components_are_transitive(self):
        segment = lambda text: "shared" if text in {"middle", "protected"} else text
        train = rows(["near middle", "middle", "survives"], segment=segment)
        edges = [(prep.group_id("near middle"), prep.group_id("middle"))]
        kept, excluded, _ = prep.guard_train(train, [], protected(["protected"], segment), edges)
        self.assertEqual([r["text"] for r in kept], ["survives"])
        self.assertIn("combined_near_model_component", excluded[0]["reasons"])

    def test_train_model_conflicts_removed_and_repeats_keep_first(self):
        segment = lambda text: text.replace(" ", "_")
        train = rows(["same input", "same_input", "other input", "other_input", "unique"],
                     labels=["CLEAN", "HATE", "HATE", "HATE", "OFFENSIVE"], segment=segment)
        kept, _, _ = prep.guard_train(train, [], protected(), [])
        self.assertEqual([r["source_row_index"] for r in kept], [2, 4])

    def test_blank_train_excluded_but_blank_dev_not_removed(self):
        train, dev = rows(["", "safe"]), rows([""], "dev")
        kept, _, _ = prep.guard_train(train, dev, protected(), [])
        self.assertEqual([r["text"] for r in kept], ["safe"])
        self.assertEqual(len(dev), 1)

    def test_edges_fail_closed_on_schema_count_score_hash_or_incomplete_scan(self):
        audit = {"near_duplicate": {"candidate_scan_complete": True, "verified_pairs": 1,
                 "policy": {"profile": "nfc_lower", "verified_jaccard_threshold": 0.9}}}
        edge = {"left_group_sha256": "a" * 64, "right_group_sha256": "b" * 64, "jaccard": "0.95"}
        with patch.object(prep, "read_csv", return_value=(prep.EDGE_COLUMNS, [edge])):
            self.assertEqual(prep.load_edges(None, audit), [("a" * 64, "b" * 64)])
        for modified in ({**edge, "jaccard": "nan"}, {**edge, "jaccard": "0.899"},
                         {**edge, "jaccard": "1.1"}, {**edge, "left_group_sha256": "invalid"}):
            with patch.object(prep, "read_csv", return_value=(prep.EDGE_COLUMNS, [modified])):
                with self.assertRaises(ValueError):
                    prep.load_edges(None, audit)
        for columns, records in ((["text", "jaccard"], [edge]), (prep.EDGE_COLUMNS, [])):
            with patch.object(prep, "read_csv", return_value=(columns, records)):
                with self.assertRaises(ValueError):
                    prep.load_edges(None, audit)
        audit["near_duplicate"]["candidate_scan_complete"] = False
        with self.assertRaises(ValueError):
            prep.load_edges(None, audit)


class TestIsolationTests(unittest.TestCase):
    def test_streaming_reader_accesses_only_review(self):
        accessed = []

        class GuardedRecord:
            def __getitem__(self, key):
                accessed.append(key)
                if key != "review":
                    raise AssertionError("Test label/span/metadata consumption")
                return "test-only-private-text"

            def __iter__(self):
                raise AssertionError("Test record materialization")

            def values(self):
                raise AssertionError("Test values consumption")

            def items(self):
                raise AssertionError("Test items consumption")

            def get(self, key, default=None):
                raise AssertionError("Test get consumption")

        class GuardedReader:
            fieldnames = ["review", "category", "toxic_spans", "company_name"]

            def __iter__(self):
                yield GuardedRecord()
                yield GuardedRecord()

        with patch.object(Path, "open", return_value=io.StringIO("")), \
             patch.object(prep.csv, "DictReader", return_value=GuardedReader()), \
             patch.object(prep, "span_diagnostic", side_effect=AssertionError("Test span diagnostic")), \
             patch.object(prep, "encode_aligned", side_effect=AssertionError("Test BPE")):
            result = prep.read_test_hygiene(Path("unused"), lambda text: text)
        self.assertEqual(accessed, ["review", "review"])
        self.assertEqual(result["rows"], 2)
        self.assertNotIn("test-only-private-text", repr(result))
        self.assertEqual(set(result), {"rows", "exact", "model_pairs"})

    def test_real_dictreader_ignores_poison_labels_and_spans(self):
        data = 'review,category,toxic_spans,company_name\n"first\nsecond",POISON,INVALID_JSON,PRIVATE\n'
        with patch.object(Path, "open", return_value=io.StringIO(data)):
            result = prep.read_test_hygiene(Path("unused"), lambda text: text)
        self.assertEqual(result["rows"], 1)
        self.assertEqual(result["exact"], {prep.group_id("first\nsecond")})

    def test_test_rejected_before_adapter_or_tokenizer_access(self):
        with self.assertRaisesRegex(ValueError, "Only train/dev"):
            prep.adapt_row({}, "test", 0, lambda _: self.fail("Test segmented by adapter"))
        with self.assertRaisesRegex(ValueError, "Test PhoBERT"):
            prep.alignment_census_row({"source_split": "test"}, object())

    def test_no_test_exports(self):
        with self.assertRaisesRegex(ValueError, "train/dev exports"):
            prep.write_new_rows(Path("test.jsonl"), [])
        with self.assertRaisesRegex(ValueError, "train/dev exports"):
            prep.write_new_rows(Path("train.jsonl"), [{"source_split": "test"}])

    def test_existing_output_directories_are_not_overwritten(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            data_dir, audit_dir = root / "data", root / "audit"
            with patch.object(prep, "ROOT", root):
                prep.reserve_outputs(data_dir, audit_dir)
                sentinel = data_dir / "existing.json"
                prep.write_new_json(sentinel, {"untouched": True})
                with self.assertRaisesRegex(ValueError, "existing output"):
                    prep.reserve_outputs(data_dir, audit_dir)
                with self.assertRaises(FileExistsError):
                    prep.write_new_json(sentinel, {"untouched": False})
                self.assertEqual(json.loads(sentinel.read_text()), {"untouched": True})


class RealPhoBERTPreparationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer, cls.info = prep.load_tokenizer()

    def test_real_alignment_empty_missing_and_ambiguous_full_row_masks(self):
        for value, usable in (("[]", True), ("", False), ('["bad"]', False),
                              ('["bad", "safe"]', False)):
            row = prep.adapt_row(source("bad and bad safe", spans=value), "train", 0, ViTokenizer.tokenize)
            payload, audit = encode_aligned(row, self.tokenizer, 128)
            self.assertTrue(audit["token_id_parity"])
            self.assertEqual(any(v != IGNORE for v in payload["span_labels"]), usable)
            if not usable:
                self.assertEqual(payload["span_labels"], [IGNORE] * 128)
            self.assertEqual(payload["target_labels"], [IGNORE] * 5)

    def test_real_unicode_and_placeholder_alignment_token_parity(self):
        text = "[PERSON] kh\u00f4ng t\u1ed1t v\u1edbi [COMPANY]"
        row = prep.adapt_row(source(text, "OFFENSIVE", json.dumps(["kh\u00f4ng t\u1ed1t"])),
                             "dev", 0, ViTokenizer.tokenize)
        payload, audit = encode_aligned(row, self.tokenizer, 128)
        expected = self.tokenizer(row["model_text"], max_length=128, padding="max_length", truncation=True)
        self.assertEqual(payload["input_ids"], expected["input_ids"])
        self.assertIsNone(audit["issue"])
        self.assertIn(1, payload["span_labels"])
        self.assertEqual(payload["span_labels"][0], IGNORE)
        self.assertEqual(payload["span_labels"][-1], IGNORE)

    def test_truncated_all_positive_lost_masks_whole_row(self):
        text = "word " * 300 + "uniqueend"
        row = prep.adapt_row(source(text, "HATE", '["uniqueend"]'), "train", 0, str)
        result = prep.alignment_census_row(row, self.tokenizer)
        for length in prep.LENGTHS:
            self.assertTrue(result[f"truncated_{length}"])
            self.assertFalse(result[f"usable_span_{length}"])
            self.assertEqual(result[f"alignment_issue_{length}"], "positive_span_not_retained_after_truncation")

    def test_census_per_class_and_encoder_capacity(self):
        data = [prep.adapt_row(source("ordinary text", "CLEAN"), "dev", 0, str),
                prep.adapt_row(source("bad words", "HATE", '["bad"]'), "dev", 1, str)]
        census = {row["row_id"]: prep.alignment_census_row(row, self.tokenizer) for row in data}
        summary = prep.summarize(data, census)
        self.assertEqual(summary["ALL"]["rows"], 2)
        self.assertEqual(summary["OFFENSIVE"]["rows"], 0)
        self.assertEqual(summary["CLEAN"]["by_max_length"]["128"]["usable_empty_span_rows"], 1)
        self.assertEqual(summary["HATE"]["by_max_length"]["128"]["usable_positive_span_rows"], 1)
        self.assertEqual(self.info["encoder_length_ceiling"], 256)


if __name__ == "__main__":
    unittest.main()
