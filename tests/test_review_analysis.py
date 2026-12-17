import unittest
import numpy as np

from tools.analyze_review_dev import compare, LINEAR, PAC, LARGE, transitions
from tools.evaluate_calibration_controlled_cascade_v3_20261123 import (
    paired_cluster_bootstrap_4metrics as old, shannon_entropy)
from tools.review_bootstrap import paired_cluster_bootstrap_4metrics as paired


class ReviewAnalysis(unittest.TestCase):
    def setUp(self):
        self.gold = np.arange(60) % 3
        self.groups = [str(i//2) for i in range(len(self.gold))]
        rng = np.random.default_rng(73)
        self.p = {s:rng.dirichlet([2,3,4], size=60) for s in (42,2024,3407,1234,5678)}
        self.q = {s:v[:,::-1].copy() for s,v in self.p.items()}

    def test_three_matches_old(self):
        args = self.gold, self.groups, dict(list(self.p.items())[:3]), dict(list(self.q.items())[:3]), 51, 4
        self.assertEqual(old(*args), paired(*args))

    def test_five_counts_extra_seeds(self):
        control = np.eye(3)[(self.gold+1)%3]
        p = {s: control for s in self.p}
        q = {**p, 1234: np.eye(3)[self.gold], 5678: np.eye(3)[self.gold]}
        report = paired(self.gold,self.groups,q,p,51,4)
        self.assertEqual(report["f1_improved_seeds"],2)
        self.assertAlmostEqual(report["mean_delta_macro_f1"],.4)
        self.assertEqual(report["ci95_macro_f1"],[.4,.4])
        self.assertEqual(report["sign_flip_nll_descriptive"]["minimum_possible_two_sided_p"],.0625)

    def test_invalid_pair(self):
        self.q.pop(42)
        with self.assertRaises(ValueError):
            paired(self.gold,self.groups,self.p,self.q,10,1)

    def test_changes(self):
        first = np.eye(3)[[0,1,2,2]]
        final = np.eye(3)[[1,0,1,2]]
        y = np.array([1,1,0,0])
        mask = np.array([True,True,True,False])
        counts = transitions(y,first,final,mask)
        self.assertEqual([counts[k] for k in ("changed","fixed","harmed","wrong_to_wrong")],[3,1,1,1])
        with self.assertRaises(ValueError):
            transitions(y,first,final,~mask)

    def test_routing_uses_raw_uncertainty(self):
        data = dict(zip((LINEAR,PAC,LARGE),self.p.values()))
        res = compare(self.gold,data)
        for arm in (LINEAR,PAC):
            tau = res["thresholds"][arm+"_20"]
            self.assertAlmostEqual(tau,np.quantile(shannon_entropy(data[arm]),.8))
            for mode in ("replace","soft"):
                self.assertEqual(res["changes"][arm+"_20_"+mode]["calls"],12)
