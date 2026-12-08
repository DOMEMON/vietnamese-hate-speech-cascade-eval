import unittest

from tools.analyze_native_span_weight import panel_indices, transition


class AnalysisTests(unittest.TestCase):
    def test_transition_orientation(self):
        self.assertEqual(transition(1, 0, 1), "rescued")
        self.assertEqual(transition(1, 1, 0), "regressed")
        self.assertEqual(transition(1, 1, 1), "both_correct")
        self.assertEqual(transition(1, 0, 2), "both_wrong")

    def test_panel_unique_groups_deterministic_bounded(self):
        rows = [{"row_id": str(i), "group_id": str(i // 2), "main_label": i % 3} for i in range(50)]
        statuses = [["rescued", "regressed", "both_wrong"] if i % 2 else ["both_correct"] * 3 for i in range(50)]
        panel = panel_indices(rows, statuses, 12)
        self.assertEqual(panel, panel_indices(rows, statuses, 12))
        self.assertEqual(len(panel), 12)
        self.assertEqual(len({rows[i]["group_id"] for i, _ in panel}), 12)


if __name__ == "__main__":
    unittest.main()
