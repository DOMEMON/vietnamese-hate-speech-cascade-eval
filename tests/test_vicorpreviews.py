import unittest

from tools.audit_vicorpreviews import occurrences, overlap, schema_report, span_diagnostic
from tools.vicorpreviews_followup import without_accents


class ViCorpReviewsAuditTests(unittest.TestCase):
    def test_unique_phrase_projection_preserves_raw_unicode_positions(self):
        text = "t\u00f4i kh\u00f4ng th\u00edch c\u00e1ch l\u00e0m n\u00e0y"
        phrase = "kh\u00f4ng th\u00edch"
        result = span_diagnostic(text, '["kh\u00f4ng th\u00edch"]')
        self.assertTrue(result["safe_unique_projection"])
        start, end = result["unique_intervals"][0]
        self.assertEqual(text[start:end], phrase)

    def test_repeated_phrase_is_not_assigned_to_arbitrary_occurrence(self):
        result = span_diagnostic("bad and bad", '["bad"]')
        self.assertFalse(result["safe_unique_projection"])
        self.assertEqual(result["repeated_occurrence_entries"], 1)
        self.assertEqual(result["unique_intervals"], [])
        self.assertEqual(occurrences("aaa", "aa"), [(0, 2), (1, 3)])

    def test_invalid_duplicate_empty_and_normalized_only_spans(self):
        self.assertEqual(span_diagnostic("text", "not json")["status"], "invalid_json")
        self.assertEqual(span_diagnostic("text", "[1, 2]")["status"], "not_nonempty_string_list")
        self.assertFalse(span_diagnostic("bad", '["bad", "bad"]')["safe_unique_projection"])
        empty = span_diagnostic("clean", "[]")
        self.assertTrue(empty["safe_unique_projection"])
        self.assertTrue(empty["empty"])
        nfc = span_diagnostic("a\u0301", '["\u00e1"]')
        self.assertEqual(nfc["nfc_only_recoverable_entries"], 1)
        self.assertFalse(nfc["safe_unique_projection"])

    def test_test_labels_and_spans_are_not_used_in_schema_report(self):
        columns = ["review", "category", "toxic_spans", "reviewer_id", "company_name", "is_review"]
        row = {"review": "sample", "category": "MUST_NOT_VALIDATE", "toxic_spans": "invalid json",
               "reviewer_id": "one", "company_name": "example", "is_review": "TRUE"}
        report, issues = schema_report("test", columns, [row], {"text_column": "review"})
        self.assertFalse(report["labels_used"])
        self.assertFalse(report["span_annotations_used"])
        self.assertNotIn("label_counts", report)
        self.assertNotIn("span_diagnostics", report)
        self.assertEqual(issues, [])

    def test_overlap_reports_rows_and_groups_separately(self):
        left = [{"review": " Same "}, {"review": "same"}, {"review": "other"}]
        right = [{"review": "SAME"}, {"review": "new"}]
        self.assertEqual(overlap(left, right, "review"), {"shared_unique": 1, "left_rows": 2, "right_rows": 1})

    def test_accent_insensitive_diagnostic_does_not_make_an_unsafe_span_valid(self):
        raw, phrase = "v\u00e3i", "v\u00e1i"
        self.assertEqual(without_accents(raw), without_accents(phrase))
        result = span_diagnostic(raw, '["v\u00e1i"]')
        self.assertFalse(result["safe_unique_projection"])
        self.assertEqual(result["unique_intervals"], [])


if __name__ == "__main__":
    unittest.main()
