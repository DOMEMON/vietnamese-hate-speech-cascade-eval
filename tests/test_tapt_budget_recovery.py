import unittest

from tools.recover_tapt_budget import conservative_charge


class TaptBudgetRecoveryTests(unittest.TestCase):
    def test_charge_never_resets_receipts(self):
        self.assertEqual(conservative_charge(10000, 1000, 2000), 11800)

    def test_wall_time_and_unsaved_margin_are_charged(self):
        self.assertEqual(conservative_charge(1000, 1000, 11000), 11800)

    def test_invalid_time_rejected(self):
        with self.assertRaises(ValueError):
            conservative_charge(1000, 2000, 1000)


if __name__ == '__main__':
    unittest.main()
