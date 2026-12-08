from __future__ import annotations

import json
import unittest
from pathlib import Path

import numpy as np
from openpyxl import load_workbook

from tools.audit_common import ROOT, read_json, sha256
from tools.test_assets import requires_research_assets
from tools.evaluate_calibrated_cascade_20261123 import (
    CONFIG_PATH,
    build_cascade_probabilities,
    compute_risk_coverage,
    extended_metrics,
    shannon_entropy,
    temp_scale,
)


class TestCalibratedCascadeProtocol18(unittest.TestCase):
    def test_config_and_protocol_locked(self):
        cfg = read_json(CONFIG_PATH)
        self.assertEqual(cfg["protocol_id"], "calibrated_cascade_and_multicorpus_v1_20261123")
        self.assertFalse(cfg["raw_text_export_allowed"])
        self.assertEqual(cfg["seeds"], [42, 2024, 3407])
        self.assertEqual(cfg["primary_budgets"], [0.10, 0.20])
        self.assertEqual(cfg["canonical_stage2_temperature"], 2.0)
        self.assertTrue((ROOT / cfg["protocol_path"]).is_file())
        self.assertTrue(cfg["datasets"])
        for entry in cfg["datasets"].values():
            self.assertRegex(entry["sha256"], r"^[A-Fa-f0-9]{64}$")

    @requires_research_assets
    def test_research_dataset_hashes(self):
        cfg = read_json(CONFIG_PATH)
        for name, entry in cfg["datasets"].items():
            path = ROOT / entry["path"]
            self.assertTrue(path.is_file(), f"Missing dataset file for {name}")
            self.assertEqual(sha256(path), entry["sha256"], f"Hash mismatch for {name}")

    def test_temperature_scaling_and_entropy_properties(self):
        probs = np.array([[0.90, 0.08, 0.02], [0.34, 0.33, 0.33]], dtype=np.float64)
        ent = shannon_entropy(probs)
        self.assertLess(ent[0], ent[1])
        soft = temp_scale(probs, 2.0)
        self.assertTrue(np.allclose(soft.sum(axis=1), 1.0, atol=1e-6))
        self.assertLess(soft[0, 0], probs[0, 0])
        self.assertGreater(shannon_entropy(soft)[0], ent[0])

    def test_cascade_routing_invariants(self):
        p1 = np.array([
            [0.96, 0.03, 0.01],  # low entropy
            [0.35, 0.34, 0.31],  # highest entropy
            [0.45, 0.44, 0.11],  # second highest entropy
            [0.92, 0.05, 0.03],  # low entropy
        ], dtype=np.float64)
        p2 = np.array([
            [0.10, 0.80, 0.10],
            [0.05, 0.15, 0.80],
            [0.10, 0.75, 0.15],
            [0.85, 0.10, 0.05],
        ], dtype=np.float64)

        zero = build_cascade_probabilities(p1, p2, 0.0, "entropy", "avg_softT2", seed=42, t2=2.0)
        self.assertTrue(np.allclose(zero, p1))

        half_rep = build_cascade_probabilities(p1, p2, 0.50, "entropy", "replace", seed=42)
        # Rows 1 and 2 have highest entropy and must be replaced; rows 0 and 3 remain p1
        self.assertTrue(np.allclose(half_rep[0], p1[0]))
        self.assertTrue(np.allclose(half_rep[3], p1[3]))
        self.assertTrue(np.allclose(half_rep[1], p2[1]))
        self.assertTrue(np.allclose(half_rep[2], p2[2]))

    def test_risk_coverage_bounds(self):
        gold = np.array([0, 1, 2, 0, 1, 2, 0, 1, 2, 0], dtype=np.int64)
        p1 = {s: np.eye(3)[gold] * 0.8 + 0.2 / 3.0 for s in (42, 2024, 3407)}
        p2 = {s: np.eye(3)[gold] * 0.9 + 0.1 / 3.0 for s in (42, 2024, 3407)}
        rc = compute_risk_coverage(gold, p1, p2, [1.0, 0.8])
        for sys_val in rc.values():
            self.assertEqual(sys_val["aurc_error_rate_50_100_mean"], 0.0)
            self.assertEqual(sys_val["curve"][0]["macro_f1_mean"], 1.0)

    def test_completed_audit_artifacts_and_no_raw_text(self):
        cfg = read_json(CONFIG_PATH)
        out_dir = ROOT / cfg["output_dir"]
        analysis_path = out_dir / "analysis.json"
        if not analysis_path.exists():
            self.skipTest("Audit analysis not yet generated")
        payload = read_json(analysis_path)
        self.assertFalse(payload["new_training_performed"])
        self.assertFalse(payload["raw_text_exported"])

        # Verify DEV metrics match known locked Protocol 16 / Exp 1 values
        dev_arms = payload["vicorpreviews_arms"]["dev"]
        self.assertAlmostEqual(dev_arms["vicorp_phobert_linear"]["macro_f1_mean"], 0.782192, places=6)
        self.assertAlmostEqual(dev_arms["proposed_entropy_softT2_10pct"]["macro_f1_mean"], 0.787478, places=6)
        self.assertAlmostEqual(dev_arms["proposed_entropy_softT2_20pct"]["macro_f1_mean"], 0.789349, places=6)

        # Verify official TEST split was scored and has valid bounds
        test_arms = payload["vicorpreviews_arms"]["test"]
        for arm_name, summary in test_arms.items():
            self.assertGreater(summary["macro_f1_mean"], 0.70, f"Unexpectedly low test Macro-F1 for {arm_name}")
            self.assertLess(summary["macro_f1_mean"], 0.95)

        # Verify workbook sheets match CSVs and no raw text column exists
        wb_path = out_dir / "Calibrated_Cascade_Evidence_20261123.xlsx"
        self.assertTrue(wb_path.is_file())
        wb = load_workbook(wb_path, read_only=True)
        expected_sheets = [
            "vicorp_dev_test_arms",
            "vicorp_paired_contrasts",
            "vicorp_cascade_curves",
            "vicorp_risk_coverage",
            "vihsd_dev_test_arms",
            "cross_corpus_ontology",
            "victsd_transfer",
            "seahatecheck_overall",
            "seahatecheck_22_functions",
        ]
        for sname in expected_sheets:
            self.assertIn(sname, wb.sheetnames)
            csv_path = out_dir / f"{sname}.csv"
            self.assertTrue(csv_path.is_file())
            header = csv_path.read_text(encoding="utf-8").splitlines()[0].split(",")
            for forbidden in ("review", "free_text", "Comment", "c_testcase", "raw_text"):
                self.assertNotIn(forbidden, header)
        wb.close()


if __name__ == "__main__":
    unittest.main()
