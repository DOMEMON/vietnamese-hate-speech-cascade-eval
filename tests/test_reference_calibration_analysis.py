import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from tools.analyze_reference_calibration import compare, curve_summary, replay_summary
from tools.analyze_aux_ablation import SEEDS, metrics
from tools.audit_common import ROOT, read_csv, write_csv


class AnalysisTests(unittest.TestCase):
    def test_evidence_csv_export_signature(self):
        rows = [{"arm": "a0", "macro_f1": .78}]
        with TemporaryDirectory(dir=ROOT / "audits") as directory:
            path = Path(directory) / "arms.csv"
            write_csv(path, rows, list(rows[0]))
            columns, saved = read_csv(path)
            self.assertEqual(columns, ["arm", "macro_f1"])
            self.assertEqual(saved, [{"arm": "a0", "macro_f1": "0.78"}])

    def test_curve_earliest_tie_and_post_five(self):
        h = [{"epoch": i, "primary_dev": {"macro_f1": s}, "mean_training_loss": 1/i}
             for i, s in enumerate([.6, .7, .8, .8, .75, .74, .73], 1)]
        r = {"epochs_completed": 7, "best_epoch": 3, "primary_dev": {"macro_f1": .8}}
        c = curve_summary(h, r)
        self.assertEqual(c["best_epoch"], 3)
        self.assertFalse(c["best_after_epoch5"])
        self.assertAlmostEqual(c["best_after5_minus_best_first5"], -.06)

    def test_bad_selection_rejected(self):
        h = [{"epoch": 1, "primary_dev": {"macro_f1": .8}, "mean_training_loss": 1}]
        with self.assertRaises(ValueError):
            curve_summary(h, {"epochs_completed": 1, "best_epoch": 2, "primary_dev": {"macro_f1": .8}})

    def test_contrasts_preserve_pairing(self):
        gold = np.array([0, 0, 1, 1, 2, 2])
        predictions, scores = {}, {}
        for seed in SEEDS:
            predictions["a0", seed] = gold.copy()
            predictions["a1", seed] = np.array([0, 0, 0, 1, 1, 2])
            for arm in ("a0", "a1"):
                scores[arm, seed] = metrics(gold, predictions[arm, seed])
        result = compare(gold, predictions, "a1", "a0", scores)
        self.assertEqual(result["wins"], 0)
        self.assertFalse(result["screen_passed"])
        self.assertLess(result["off_recall_delta"], 0)
        self.assertEqual(result["sign_flip_descriptive_only"]["minimum_possible_two_sided_p"], .25)

    def test_replay_drift_not_assumed_to_be_initialization_change(self):
        meta = {"initial_model_state_sha256": "same", "environment": {"torch": "x"}}
        new_meta = {"initial_model_sha256": "same", "environment": {"torch": "x"}}
        old = {"primary_dev": {"macro_f1": .78}, "dev_predictions_sha256": "old"}
        new = {"primary_dev": {"macro_f1": .79}, "dev_predictions_sha256": "new"}
        h = [{"primary_dev": old["primary_dev"], "mean_training_loss": .2}]
        nh = [{"primary_dev": new["primary_dev"], "mean_training_loss": .21}]
        r = replay_summary(old, new, h, nh, meta, new_meta)
        self.assertTrue(r["same_initial_model"])
        self.assertFalse(r["same_exported_predictions"])
        self.assertFalse(r["cause_established"])
        self.assertEqual(r["first_divergent_epoch"], 1)


if __name__ == "__main__":
    unittest.main()
