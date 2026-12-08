"""Unit tests for ranking diagnostics that do not require model weights or data."""
import importlib.util
import unittest
from pathlib import Path

MODULE_PATH = Path(__file__).resolve().parents[1] / "eda" / "score_diagnostics.py"
SPEC = importlib.util.spec_from_file_location("score_diagnostics", MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class RankMetricTests(unittest.TestCase):
    def test_identical_orders(self):
        order = ["a", "b", "c", "d"]
        self.assertAlmostEqual(MODULE.spearman_from_orders(order, order), 1.0)
        self.assertAlmostEqual(MODULE.kendall_tau(order, order), 1.0)

    def test_reverse_orders(self):
        left = ["a", "b", "c", "d"]
        right = list(reversed(left))
        self.assertAlmostEqual(MODULE.spearman_from_orders(left, right), -1.0)
        self.assertAlmostEqual(MODULE.kendall_tau(left, right), -1.0)

    def test_partial_permutation(self):
        left = ["a", "b", "c", "d"]
        right = ["a", "c", "b", "d"]
        self.assertAlmostEqual(MODULE.spearman_from_orders(left, right), 0.8)
        self.assertAlmostEqual(MODULE.kendall_tau(left, right), 2 / 3)

    def test_candidate_set_mismatch_rejected(self):
        with self.assertRaises(ValueError):
            MODULE.spearman_from_orders(["a", "b"], ["a", "c"])

    def test_quantile_interpolates(self):
        self.assertAlmostEqual(MODULE.quantile([0, 10], .25), 2.5)

    def test_empty_description(self):
        self.assertEqual(MODULE.describe([])["n"], 0)


if __name__ == "__main__":
    unittest.main()
