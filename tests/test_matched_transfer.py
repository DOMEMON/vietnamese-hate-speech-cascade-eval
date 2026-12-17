import unittest

import numpy as np

from src import matched_transfer as p25, review_extension as review
from src.train import scores
from tools.analyze_matched_transfer import aggregate, metrics
from tools.audit_common import ROOT
from tools.prepare_matched_transfer import keep_train_groups
from tools.wait_for_matched_transfer import decision


class MatchedPAC(unittest.TestCase):
    def test_scope_and_recipe(self):
        c = p25.master_config()
        self.assertEqual(len(p25.PLAN),5)
        self.assertFalse(c["test_evaluation_allowed"])
        with self.assertRaises(ValueError):
            p25.run_folder(c,"phobert_linear",42)
        with self.assertRaises(ValueError):
            p25.run_folder(c,p25.PAC,0)
        a = p25.resolved(c,p25.PAC)
        b = review.resolved(review.master_config(),p25.PAC)
        diff = {k for k in a if a[k]!=b[k]}
        self.assertEqual(diff,{"protocol_id","experiment_id","output_dir","smoke_output_dir","data_dir"})
        self.assertEqual((a["epochs"],a["max_length"],a["variants"]),(5,256,["pac"]))

    def test_frozen_training_logic(self):
        def body(name):
            return (ROOT/"src"/name).read_text(encoding="utf-8").split("    c = master_config()",1)[1]
        self.assertEqual(body("train_matched_transfer.py"),body("train_review_extension.py"))

    def test_group_exclusion_no_labels(self):
        rows = [{"group_id":g} for g in ("a","b","a","c")]
        self.assertEqual(keep_train_groups(rows,["x","z","y","w"],{"x"}),([1,3],1))
        with self.assertRaises(ValueError):
            keep_train_groups(rows,[],set())

    def test_handoff(self):
        base = dict(state="complete",completed_runs=11,test_loaded=False)
        self.assertEqual(decision(base,False,False),"ready")
        self.assertEqual(decision(base,True,False),"waiting")
        self.assertEqual(decision(base,False,True),"blocked")
        for change in (dict(state="failed"),dict(state="paused"),dict(state="running"),
                       dict(completed_runs=10),dict(test_loaded=True)):
            self.assertEqual(decision(dict(base,**change),False,False),"blocked")

    def test_orientation_and_binary_collapse(self):
        cm = [[10,1,2],[1,3,2],[3,1,1]]
        result = metrics(cm)
        self.assertAlmostEqual(result["offensive_to_hate"],2/6)
        self.assertAlmostEqual(result["hate_to_offensive"],1/5)
        gold,pred = np.array([(i,j) for i,row in enumerate(cm)
                                  for j,n in enumerate(row) for _ in range(n)]).T
        self.assertAlmostEqual(result["macro_f1"],scores(gold,pred,[0,1,2])["macro_f1"])
        self.assertAlmostEqual(result["binary_macro_f1"],scores(gold>0,pred>0,[0,1])["macro_f1"])
        with self.assertRaises(ValueError):
            metrics([[1,0,0],[0,0,0],[0,0,1]])

    def test_same_destination_and_seed_panel(self):
        matrices = {a+"_to_"+b:{s:[[10,0,0],[0,4,0],[0,0,7]] for s in review.SEEDS}
                    for a in ("social","work") for b in ("social","work")}
        matrices["social_to_work"][5678][1] = [0,2,2]
        report = aggregate(matrices)
        self.assertEqual(report["cells"]["social_to_work"]["support"],[10,4,7])
        self.assertAlmostEqual(report["cross_minus_native"]["work"]["summary"]["offensive_to_hate"]["mean"],.1)
        matrices["work_to_social"][42][0][0] += 1
        with self.assertRaises(ValueError):
            aggregate(matrices)
