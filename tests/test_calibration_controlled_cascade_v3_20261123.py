from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from openpyxl import load_workbook

from tools.audit_common import ROOT, read_json, sha256
from tools.test_assets import requires_research_assets
from tools.evaluate_calibration_controlled_cascade_v3_20261123 import (
    CONFIG_PATH,
    apply_controlled_online_cascade,
    main as v3_main,
    paired_cluster_bootstrap_4metrics,
)
from tools.evaluate_cascade_online_e2e_v2_20261123 import extended_metrics, temp_scale


class TestCalibrationControlledProtocol20(unittest.TestCase):
    def test_config_and_protocol_locked(self):
        cfg = read_json(CONFIG_PATH)
        self.assertEqual(cfg["protocol_id"], "calibration_controlled_cascade_v3_20261123")
        self.assertTrue(cfg["posthoc_after_protocol18_test_access"])
        self.assertFalse(cfg["raw_text_export_allowed"])
        self.assertTrue((ROOT / cfg["protocol_path"]).is_file())
        self.assertTrue(cfg["datasets"])
        for entry in cfg["datasets"].values():
            self.assertRegex(entry["sha256"], r"^[A-Fa-f0-9]{64}$")

    @requires_research_assets
    def test_research_dataset_hashes(self):
        cfg = read_json(CONFIG_PATH)
        for name, entry in cfg["datasets"].items():
            path = ROOT / entry["path"]
            self.assertTrue(path.is_file(), f"Missing dataset for {name}")
            self.assertEqual(sha256(path), entry["sha256"], f"Hash mismatch for {name}")

    def test_allcal_hard_replace_preserves_uncal_argmax_exactly(self):
        """Scalar temperature scaling is monotonic: replace_allcal must have identical predictions to replace_uncal."""
        rng = np.random.default_rng(123)
        raw1 = rng.dirichlet([1.0, 1.0, 1.0], size=40)
        raw2 = rng.dirichlet([1.0, 1.0, 1.0], size=40)
        out_u, rate_u = apply_controlled_online_cascade(raw1, raw2, "entropy", 0.7, "replace_uncal", t1=2.1, t2=3.7)
        out_c, rate_c = apply_controlled_online_cascade(raw1, raw2, "entropy", 0.7, "replace_allcal", t1=2.1, t2=3.7)
        self.assertEqual(rate_u, rate_c)
        self.assertTrue(np.array_equal(out_u.argmax(axis=1), out_c.argmax(axis=1)))
        # Per-example invariance check for soft_allcal
        out_s, _ = apply_controlled_online_cascade(raw1, raw2, "entropy", 0.7, "soft_allcal", t1=2.1, t2=3.7)
        out_one, _ = apply_controlled_online_cascade(raw1[5:6], raw2[5:6], "entropy", 0.7, "soft_allcal", t1=2.1, t2=3.7)
        self.assertTrue(np.allclose(out_s[5], out_one[0], atol=1e-12))

    def test_bootstrap_4metrics_exactness(self):
        gold = np.array([0, 0, 1, 1, 2, 2, 0, 1, 2, 0, 1, 2], dtype=np.int64)
        groups = [f"g{i}" for i in range(len(gold))]
        base_p = np.eye(3)[gold] * 0.92 + 0.04
        base_p[0] = [0.02, 0.96, 0.02]
        cand_p = temp_scale(base_p, 2.2)
        res = paired_cluster_bootstrap_4metrics(
            gold, groups, {s: cand_p for s in (42, 2024, 3407)}, {s: base_p for s in (42, 2024, 3407)}, replicates=200, seed=9
        )
        mc, mb = extended_metrics(gold, cand_p), extended_metrics(gold, base_p)
        self.assertAlmostEqual(res["mean_delta_macro_f1"], mc["macro_f1"] - mb["macro_f1"], places=5)
        self.assertAlmostEqual(res["mean_delta_ece_15"], mc["ece_15_bins"] - mb["ece_15_bins"], places=5)
        self.assertAlmostEqual(res["mean_delta_brier"], mc["brier"] - mb["brier"], places=5)
        self.assertAlmostEqual(res["mean_delta_nll"], mc["nll"] - mb["nll"], places=5)

    def test_strict_write_once_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            fake_out = tmp_path / "out_v3"
            fake_out.mkdir()
            (fake_out / "analysis.json").write_text('{"existing": true}\n', encoding="utf-8")
            with patch("tools.evaluate_calibration_controlled_cascade_v3_20261123.read_json", return_value={"output_dir": "out_v3"}), \
                 patch("tools.evaluate_calibration_controlled_cascade_v3_20261123.ROOT", tmp_path):
                with self.assertRaises(FileExistsError):
                    v3_main()

    def test_completed_v3_artifacts_and_no_raw_text(self):
        cfg = read_json(CONFIG_PATH)
        out_dir = ROOT / cfg["output_dir"]
        analysis_path = out_dir / "analysis.json"
        if not analysis_path.exists():
            self.skipTest("Protocol 20 V3 analysis not yet generated")
        payload = read_json(analysis_path)
        self.assertTrue(payload["posthoc_after_protocol18_test_access"])
        self.assertFalse(payload["new_training_performed"])
        self.assertFalse(payload["raw_text_exported"])

        # Calibrated single models must preserve Macro-F1 identically to uncalibrated
        by_sys = {r["system"]: r for r in payload["calibration_controlled_vicorp_test_arms"]}
        for base in ("phobert_linear", "phobert_pac", "student_kd", "xlmr_large"):
            self.assertAlmostEqual(by_sys[f"{base}_uncal"]["macro_f1_mean"], by_sys[f"{base}_cal"]["macro_f1_mean"], places=6)
        self.assertAlmostEqual(
            by_sys["online_entropy_replace_uncal_tau20"]["macro_f1_mean"],
            by_sys["online_entropy_replace_allcal_tau20"]["macro_f1_mean"],
            places=6,
        )

        wb_path = out_dir / "Calibration_Controlled_Cascade_V3_20261123.xlsx"
        self.assertTrue(wb_path.is_file())
        wb = load_workbook(wb_path, read_only=True)
        for sname in ("cal_controlled_arms", "cal_controlled_contrasts", "cal_abstention_summary"):
            self.assertIn(sname, wb.sheetnames)
            csv_path = out_dir / f"{sname}.csv"
            self.assertTrue(csv_path.is_file())
            header = csv_path.read_text(encoding="utf-8").splitlines()[0].split(",")
            for forbidden in ("review", "free_text", "Comment", "raw_text"):
                self.assertNotIn(forbidden, header)
        wb.close()

    def test_mask_overlap_audit_reproducibility_and_no_raw_text(self):
        overlap_path = ROOT / "audits/escalation_abstention_mask_overlap_20261124/mask_overlap_analysis.json"
        if not overlap_path.exists():
            self.skipTest("Mask overlap audit not yet generated")
        payload = read_json(overlap_path)
        self.assertFalse(payload["raw_text_exported"])
        self.assertEqual(payload["test_rows"], 2122)

        p19 = payload["by_variant_and_seed"]["protocol_19_soft_partialcal_tau20_disagreement"]
        for s_str, exp_count in (("42", 403), ("2024", 437), ("3407", 428)):
            self.assertEqual(p19[s_str]["test_escalated_count"], exp_count)
            self.assertEqual(p19[s_str]["test_abstained_count"], exp_count)
            self.assertEqual(p19[s_str]["intersection_esc_and_abstain"], exp_count)
            self.assertEqual(p19[s_str]["symmetric_diff_count"], 0)
            self.assertTrue(p19[s_str]["exact_mask_match_with_escalated"])
            self.assertTrue(p19[s_str]["strict_score_separation_on_test"])

        p20_ent = payload["by_variant_and_seed"]["protocol_20_soft_allcal_tau20_entropy"]
        self.assertEqual(p20_ent["42"]["intersection_esc_and_abstain"], 332)
        self.assertEqual(p20_ent["2024"]["intersection_esc_and_abstain"], 382)
        self.assertEqual(p20_ent["3407"]["intersection_esc_and_abstain"], 387)
        for s_str in ("42", "2024", "3407"):
            self.assertFalse(p20_ent[s_str]["exact_mask_match_with_escalated"])
            self.assertFalse(p20_ent[s_str]["strict_score_separation_on_test"])

        csv_path = ROOT / "audits/escalation_abstention_mask_overlap_20261124/mask_overlap_by_seed.csv"
        self.assertTrue(csv_path.is_file())
        header = csv_path.read_text(encoding="utf-8").splitlines()[0].split(",")
        for forbidden in ("review", "free_text", "Comment", "raw_text"):
            self.assertNotIn(forbidden, header)


if __name__ == "__main__":
    unittest.main()
