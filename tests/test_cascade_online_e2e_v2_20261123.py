from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from openpyxl import load_workbook

from tools.audit_common import ROOT, read_json, sha256, write_json
from tools.test_assets import requires_research_assets
from tools.evaluate_cascade_online_e2e_v2_20261123 import (
    CONFIG_PATH,
    apply_online_threshold_cascade,
    ece_15_bins,
    extended_metrics,
    main as v2_main,
    paired_cluster_bootstrap_f1_and_ece,
    shannon_entropy,
    temp_scale,
)


class TestCascadeOnlineE2EProtocol19(unittest.TestCase):
    def test_config_and_protocol_locked(self):
        cfg = read_json(CONFIG_PATH)
        self.assertEqual(cfg["protocol_id"], "cascade_online_e2e_and_aux_functional_v2_20261123")
        self.assertTrue(cfg["posthoc_after_protocol18_test_access"])
        self.assertFalse(cfg["raw_text_export_allowed"])
        self.assertEqual(cfg["seeds"], [42, 2024, 3407])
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

    def test_online_threshold_per_example_invariance(self):
        """Online fixed-threshold routing must depend ONLY on row i, never on other rows in the batch."""
        p1_a = np.array([
            [0.95, 0.03, 0.02],  # low entropy (~0.23)
            [0.40, 0.35, 0.25],  # high entropy (~1.08)
            [0.50, 0.40, 0.10],  # medium entropy (~0.94)
        ], dtype=np.float64)
        p2_a = np.array([
            [0.10, 0.80, 0.10],
            [0.05, 0.15, 0.80],
            [0.10, 0.70, 0.20],
        ], dtype=np.float64)

        # Perturb rows 0 and 2 heavily in p1_b, keep row 1 identical
        p1_b = np.array([
            [0.34, 0.33, 0.33],
            [0.40, 0.35, 0.25],  # identical to p1_a[1]
            [0.34, 0.33, 0.33],
        ], dtype=np.float64)

        tau = 1.00
        for routing in ("entropy", "1_minus_conf"):
            thr = tau if routing == "entropy" else 0.55
            for fusion in ("replace", "avg_uncal", "avg_softT2", "avg_devfitT"):
                out_a, _ = apply_online_threshold_cascade(p1_a, p2_a, routing, thr, fusion, t1=1.5, t2=2.5)
                out_b, _ = apply_online_threshold_cascade(p1_b, p2_a, routing, thr, fusion, t1=1.5, t2=2.5)
                out_single, rate_single = apply_online_threshold_cascade(
                    p1_a[1:2], p2_a[1:2], routing, thr, fusion, t1=1.5, t2=2.5
                )
                self.assertTrue(np.allclose(out_a[1], out_b[1], atol=1e-12))
                self.assertTrue(np.allclose(out_a[1], out_single[0], atol=1e-12))
                self.assertEqual(rate_single, 1.0)
                # Row 0 in p1_a must NOT escalate under either routing threshold
                self.assertTrue(np.allclose(out_a[0], p1_a[0], atol=1e-12))

    def test_paired_cluster_bootstrap_f1_and_ece_exactness(self):
        gold = np.array([0, 0, 1, 1, 2, 2, 0, 1, 2, 0, 1, 2], dtype=np.int64)
        groups = [f"g{i}" for i in range(len(gold))]
        # Overconfident baseline vs better-calibrated & more accurate candidate
        base_p = np.eye(3)[gold] * 0.90 + 0.05
        base_p[0] = [0.02, 0.96, 0.02]  # wrong & overconfident
        base_p[2] = [0.96, 0.02, 0.02]  # wrong & overconfident
        cand_p = temp_scale(base_p, 2.0)
        cand_p[0] = [0.70, 0.20, 0.10]  # fixed!

        ctrl_probs = {s: base_p for s in (42, 2024, 3407)}
        cand_probs = {s: cand_p for s in (42, 2024, 3407)}
        res = paired_cluster_bootstrap_f1_and_ece(gold, groups, cand_probs, ctrl_probs, replicates=200, seed=7)

        exp_df1 = extended_metrics(gold, cand_p)["macro_f1"] - extended_metrics(gold, base_p)["macro_f1"]
        exp_dece = ece_15_bins(gold, cand_p) - ece_15_bins(gold, base_p)
        self.assertAlmostEqual(res["mean_delta_macro_f1"], exp_df1, places=5)
        self.assertAlmostEqual(res["mean_delta_ece_15"], exp_dece, places=5)
        self.assertEqual(res["positive_seeds_macro_f1"], 3)
        self.assertLessEqual(res["ci95_macro_f1"][0], res["ci95_macro_f1"][1])
        self.assertLessEqual(res["ci95_ece_15"][0], res["ci95_ece_15"][1])

    def test_strict_write_once_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            fake_out = tmp_path / "out_v2"
            fake_out.mkdir()
            (fake_out / "analysis.json").write_text('{"existing": true}\n', encoding="utf-8")
            fake_cfg = {"output_dir": "out_v2"}
            with patch("tools.evaluate_cascade_online_e2e_v2_20261123.read_json", return_value=fake_cfg), \
                 patch("tools.evaluate_cascade_online_e2e_v2_20261123.ROOT", tmp_path):
                with self.assertRaises(FileExistsError):
                    v2_main()

    def test_completed_v2_audit_artifacts_and_no_raw_text(self):
        cfg = read_json(CONFIG_PATH)
        out_dir = ROOT / cfg["output_dir"]
        analysis_path = out_dir / "analysis.json"
        if not analysis_path.exists():
            self.skipTest("Protocol 19 V2 analysis not yet generated")
        payload = read_json(analysis_path)
        self.assertTrue(payload["posthoc_after_protocol18_test_access"])
        self.assertFalse(payload["new_training_performed"])
        self.assertFalse(payload["raw_text_exported"])

        # Latency sections present and physically positive
        lat = payload["true_e2e_latency_rtx5060ti"]
        self.assertIn("streaming_batch1_500_rows", lat)
        self.assertIn("batched_e2e_2122_rows", lat)
        self.assertGreater(lat["streaming_batch1_500_rows"]["online_cascade_tau20"]["total"]["mean_ms"], 0.0)
        self.assertGreater(lat["batched_e2e_2122_rows"]["online_cascade_tau20"]["total_e2e_sec"], 0.0)

        # Standard AURC@[0,1] and pAURC@[0.5,1] present
        abst = payload["selective_abstention_aurc_and_online_deferral"]
        for sys_name, vals in abst.items():
            self.assertGreater(vals["standard_aurc_0_100_mean"], 0.0)
            self.assertGreater(vals["partial_paurc_50_100_mean"], 0.0)

        # All 6 matched ViHSD auxiliary control arms evaluated
        aux_arms = [r["arm"] for r in payload["matched_aux_factorial_controls_shc_and_external"]]
        self.assertEqual(aux_arms, ["m0", "mt", "ms", "mts", "tperm", "srand"])

        # Workbook & CSVs present with zero raw-text columns
        wb_path = out_dir / "Cascade_Online_E2E_V2_20261123.xlsx"
        self.assertTrue(wb_path.is_file())
        wb = load_workbook(wb_path, read_only=True)
        expected_sheets = [
            "online_vicorp_test_arms",
            "online_ood_escalation_shift",
            "online_contrasts_f1_ece",
            "matched_aux_controls_summary",
            "matched_aux_paired_contrasts",
            "matched_aux_shc_22_funcs",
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
