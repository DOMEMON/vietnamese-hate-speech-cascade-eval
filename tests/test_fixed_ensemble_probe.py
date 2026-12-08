import unittest

import numpy as np

from tools.probe_fixed_ensemble_20261108 import uniform_probabilities


class FixedEnsembleProbeTests(unittest.TestCase):
    def test_exact_fixed_average_preserves_simplex(self):
        a, b = np.array([[.8,.1,.1]]), np.array([[.2,.6,.2]])
        combined = uniform_probabilities(a,b)
        np.testing.assert_allclose(combined, [[.5,.35,.15]])
        np.testing.assert_allclose(combined.sum(1), [1.])
        np.testing.assert_array_equal(a, [[.8,.1,.1]])

    def test_bad_shapes_or_probabilities_rejected(self):
        with self.assertRaises(ValueError):
            uniform_probabilities([[1.,0.,0.]], [[1.,0.]])
        with self.assertRaises(ValueError):
            uniform_probabilities([[1.,0.,0.]], [[.5,.5,.5]])


if __name__ == '__main__':
    unittest.main()
