import unittest

import numpy as np

from tools.analyze_severity import aggregate_arm, threshold_diagnostics
from tools.analyze_reference_calibration import compare
from tools.analyze_aux_ablation import SEEDS, metrics


class SeverityAnalysisTests(unittest.TestCase):
    def test_conditional_diagnostics_without_threshold_tuning(self):
        gold=np.array([0,1,2])
        probs=np.array([[1.,0.,0.],[.6,.2,.2],[.1,.2,.7]])
        d=threshold_diagnostics(gold,probs)
        self.assertEqual(d["gold_off_pred_clean"],1)
        self.assertEqual(d["gold_off_pred_hate"],0)
        self.assertAlmostEqual(d["mean_p_harmful_by_gold"]["HATE"],.9)

    def test_two_seed_wins_do_not_imply_mean_improvement(self):
        gold=np.array([0,0,1,1,2,2])
        pred={(a,s):gold.copy() for a in ("flat_ce","corn") for s in SEEDS}
        score={k:metrics(gold,v) for k,v in pred.items()}
        for s,delta in zip(SEEDS,[.001,.003,-.016]):
            score["corn",s]["macro_f1"]+=delta
        result=compare(gold,pred,"corn","flat_ce",score)
        self.assertEqual(result["wins"],2)
        self.assertLess(result["macro_delta"]["mean"],0)
        self.assertFalse(result["screen_passed"])

    def test_aggregate_reports_sample_sd_and_class_metrics(self):
        gold=np.array([0,1,2])
        scores,runs={},{}
        for s in SEEDS:
            scores["corn",s]=metrics(gold,gold)
            runs["corn",s]={"result":{"best_epoch":5,"elapsed_seconds":3600},"curve":{},
                            "calibration":{"ece_15_bins":0.}}
        d=aggregate_arm(scores,runs,"corn")
        self.assertEqual(d["macro_f1"],{"mean":1.,"sample_sd":0.})
        self.assertEqual(d["mean_trainer_hours"],1.)
        self.assertEqual(d["classes"]["OFFENSIVE"]["f1"]["mean"],1.)


if __name__=="__main__":
    unittest.main()
