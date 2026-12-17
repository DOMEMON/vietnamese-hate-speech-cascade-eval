import unittest

import numpy as np

from tools.benchmark_review_latency import LINEAR, PAC, LARGE, SYSTEMS, online, oracle, summary
from src.review_extension import ARMS


class OnlineParity(unittest.TestCase):
    def test_every_timing_arm_matches_offline_with_conditional_calls(self):
        rng = np.random.default_rng(987)
        raw = {a:rng.dirichlet([.4,.7,.9],size=37) for a in ARMS}
        fit = {"temperatures":dict(zip(ARMS,[1.2,1.7,2.0,1.4])),
               "thresholds":{f"{a}_{b}":.72 for a in (LINEAR,PAC) for b in (10,20,30)}}
        for name,spec in SYSTEMS.items():
            with self.subTest(system=name):
                expected,mask = oracle(raw,spec,fit)
                for i in range(len(mask)):
                    called = []

                    def predict(arm, text):
                        self.assertEqual(text,"raw input")
                        called.append(arm)
                        return raw[arm][i:i+1]

                    out, flag = online(predict,"raw input",spec,fit)
                    self.assertEqual(flag, mask[i])
                    self.assertEqual(called,[spec[0]]+([LARGE] if flag else []))
                    np.testing.assert_allclose(out[0],expected[i],atol=1e-12,rtol=0)

    def test_below_threshold_still_calibrates(self):
        p = np.array([[.98,.01,.01]])
        fit = {"temperatures":{LINEAR:2.0}, "thresholds":{LINEAR+"_20":.9}}
        out,esc = online(lambda *_:p, "", (LINEAR,20,"soft"),fit)
        self.assertFalse(esc)
        self.assertLess(out[0,0],.98)

    def test_milliseconds(self):
        self.assertEqual(summary(np.array([1.,3.]))["serial_rows_per_second"],500.)
