"""Check published aggregates only; runnable without data, weights or dependencies."""
import csv
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUPP = ROOT / "paper/supplement"
AUDITS = ROOT / "audits"


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


class ReleaseEvidence(unittest.TestCase):
    def test_shared_csv_exports_match(self):
        for item in SUPP.glob("*.csv"):
            if item.name == "development_screen.csv":  # Supplement-only table
                continue
            with self.subTest(table=item.name):
                original, = AUDITS.rglob(item.name)
                self.assertEqual(rows(item), rows(original))

    def test_overlap_counts_use_query_rows(self):
        query_rows = {(r["left"], r["right"]): int(r["right_overlapping_rows"])
                      for r in rows(SUPP / "exact_overlap.csv") if r["profile"] == "nfc_lower"}
        self.assertEqual(query_rows["vihsd_legacy/train", "vithsd/test"], 1546)
        self.assertEqual(query_rows["vihos/train", "vithsd/test"], 1177)
        self.assertEqual(query_rows["vihsd_legacy/test", "vithsd/train"], 970)

    def test_calibrated_workplace_result(self):
        systems = {r["system"]: r for r in rows(SUPP / "cal_controlled_arms.csv")}
        soft = "online_entropy_soft_allcal_tau20"
        hard = "online_entropy_replace_allcal_tau20"
        self.assertEqual(f'{float(systems[soft]["macro_f1_mean"]):.4f}', "0.7766")
        self.assertEqual(f'{float(systems[soft]["macro_f1_sd"]):.4f}', "0.0065")
        self.assertEqual(f'{float(systems[soft]["realized_stage2_rate_mean"]):.1%}', "19.9%")
        self.assertEqual(systems[soft]["realized_stage2_rate_mean"], systems[hard]["realized_stage2_rate_mean"])
        contrast, = (r for r in rows(SUPP / "cal_controlled_contrasts.csv")
                     if r["contrast"] == soft + "__vs__" + hard)
        lo, hi = json.loads(contrast["ci95_macro_f1"])
        self.assertLess(lo, 0)
        self.assertGreater(hi, 0)
        for metric in ("ece_15", "brier", "nll"):
            self.assertLess(max(json.loads(contrast["ci95_" + metric])), 0)

    def test_latency_is_the_protocol_19_measurement(self):
        profile = json.loads((SUPP / "latency_profile.json").read_text(encoding="utf-8-sig"))
        original = AUDITS / "cascade_online_e2e_v2_20261123/analysis.json"
        measurement = json.loads(original.read_text(encoding="utf-8-sig"))["true_e2e_latency_rtx5060ti"]
        for key in ("streaming_batch1_500_rows", "batched_e2e_2122_rows"):
            self.assertEqual(profile[key], measurement[key])
        streams = profile["streaming_batch1_500_rows"]
        cascade = streams["online_cascade_tau20"]
        self.assertEqual(cascade["realized_escalation_rate"], .178)
        self.assertLess(cascade["total"]["mean_ms"], streams["full_ensemble_100pct"]["total"]["mean_ms"])
        self.assertGreater(cascade["total"]["p95_ms"], streams["xlmr_large_linear"]["total"]["p95_ms"])

    def test_review_20261217_five_seed_dev_release(self):
        rev_supp = ROOT / "paper/review_20261217/supplement"
        self.assertEqual(rows(rev_supp / "exact_overlap.csv"), rows(AUDITS / "exact_overlap.csv"))
        self.assertEqual(
            rows(rev_supp / "confusion_by_seed.csv"),
            rows(AUDITS / "review_readiness_20261216/confusion_by_seed.csv"),
        )
        # Verify ViTHSD Dev overlap row matches exact_overlap.csv
        query_rows = {(r["left"], r["right"]): int(r["right_overlapping_rows"])
                      for r in rows(rev_supp / "exact_overlap.csv") if r["profile"] == "nfc_lower"}
        self.assertEqual(query_rows["vihsd_legacy/train", "vithsd/dev"], 1031)
        # Verify Proposition 1 exact identity on every seed in dev_errors.csv
        err_rows = rows(rev_supp / "dev_errors.csv")
        self.assertEqual(len(err_rows), 10)
        for r in err_rows:
            fa, miss, swap, total = (int(r["clean_false_alarm"]), int(r["harmful_as_clean"]),
                                     int(r["off_hate_swap"]), int(r["total"]))
            self.assertEqual(fa + miss + swap, total)
        # Verify matched 5-seed PAC DEV macro-F1 matches dev_analysis.json
        matched = json.loads((AUDITS / "matched_pac_v1/dev_analysis.json").read_text(encoding="utf-8"))
        self.assertFalse(matched["test_loaded"])
        self.assertEqual(f'{matched["cells"]["work_to_work"]["summary"]["macro_f1"]["mean"]:.4f}', "0.7822")
        self.assertEqual(f'{matched["cells"]["social_to_work"]["summary"]["macro_f1"]["mean"]:.4f}', "0.5233")
        self.assertEqual(f'{matched["cells"]["social_to_social"]["summary"]["macro_f1"]["mean"]:.4f}', "0.6561")
        self.assertEqual(f'{matched["cells"]["work_to_social"]["summary"]["macro_f1"]["mean"]:.4f}', "0.4457")
        # Verify 5-seed ViCorp DEV ViSoBERT, PAC, Soft 20 and PAC contrast
        dev5 = json.loads((AUDITS / "review_dev_5seeds_20261214/analysis.json").read_text(encoding="utf-8"))
        self.assertFalse(dev5["test_loaded"])
        self.assertEqual(f'{dev5["summary"]["visobert_linear"]["macro_f1"]["mean"]:.4f}', "0.7270")
        self.assertEqual(f'{dev5["summary"]["phobert_pac"]["macro_f1"]["mean"]:.4f}', "0.7822")
        self.assertEqual(f'{dev5["summary"]["phobert_linear_20_soft"]["macro_f1"]["mean"]:.4f}', "0.7885")
        contrasts = {r["control"]: r for r in rows(rev_supp / "dev_cascade_contrasts.csv")}
        self.assertEqual(f'{float(contrasts["phobert_pac"]["delta"]):.4f}', "0.0063")
        self.assertLess(float(contrasts["phobert_pac"]["lo"]), 0.0)
        self.assertGreater(float(contrasts["phobert_pac"]["hi"]), 0.0)

    def test_jiis_20261222_release_aggregates_and_governance(self):
        import zipfile
        jiis_aud = AUDITS / "jiis_revision_20261218"
        jiis_dir = ROOT / "paper/JIIS_10844_20261222"
        # 1. Verify DiD overlap inflation
        did = json.loads((jiis_aud / "g04_overlap_impact.json").read_text(encoding="utf-8"))
        self.assertEqual(f'{did["did_inflation"]["did_3cls_mean"]:.4f}', "0.0781")
        self.assertEqual(f'{did["did_inflation"]["did_bin_mean"]:.4f}', "0.0948")
        # 2. Verify locked 5-seed official Work TEST benchmark & in-domain flips
        ta = {r["system"]: r for r in rows(jiis_aud / "official_test_locked/tableA_work_test_5seed_benchmark.csv")}
        self.assertEqual(f'{float(ta["pac_20_soft"]["macro_f1_mean"]):.4f}', "0.7832")
        self.assertEqual(f'{float(ta["pac_20_soft"]["ece15_mean"]):.4f}', "0.0236")
        flips = json.loads((jiis_aud / "official_test_locked/official_work_test_indomain_flips.json").read_text(encoding="utf-8"))
        self.assertEqual(flips["pac_20_soft"]["total_net_rescues_5seeds"], 139)
        self.assertEqual(flips["linear_20_soft"]["total_net_rescues_5seeds"], 113)
        # 3. Verify 200-case dual-coder IAA & zero validation issues
        ct06 = json.loads((jiis_aud / "ct06_final_adjudicated_summary.json").read_text(encoding="utf-8"))
        self.assertEqual(ct06["validation_issues"], [])
        self.assertEqual(ct06["pooled_round1_iaa_n200"]["n_cases"], 200)
        self.assertEqual(f'{ct06["pooled_round1_iaa_n200"]["cohen_kappa"]:.4f}', "0.5964")
        # 4. Verify 5-seed P23 calibrated GPU latency parity
        lat = json.loads((AUDITS / "review_latency_20261214/p23_5seed_latency_summary.json").read_text(encoding="utf-8"))
        for sys_info in lat["systems"].values():
            self.assertEqual(sys_info["online_oracle_mismatches_total"], 0)
        self.assertLess(lat["systems"]["phobert_pac_20_soft"]["mean_ms_mean"], lat["systems"]["full_fusion"]["mean_ms_mean"])
        # 5. Verify ESM_1.zip and JIIS_LaTeX.zip exist and contain zero private spreadsheets/docs
        self.assertTrue((jiis_dir / "JIIS_Review.pdf").exists())
        for zname in ("JIIS_LaTeX.zip", "ESM_1.zip"):
            with zipfile.ZipFile(jiis_dir / zname, "r") as zf:
                for member in zf.namelist():
                    low = member.lower()
                    self.assertFalse(low.endswith((".xlsx", ".docx", ".pt", ".npy")))
                    self.assertNotIn("error_coding_kit_private", low)
                    self.assertNotIn("prob_cache_private", low)


if __name__ == "__main__":
    unittest.main()
