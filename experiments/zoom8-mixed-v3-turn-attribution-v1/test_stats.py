from pathlib import Path
import importlib.util
import unittest

path = Path(__file__).with_name("stats.py")


class RetrospectiveStatistics(unittest.TestCase):
    def setUp(self):
        self.assertTrue(path.exists(), "archived-result statistics are missing")
        spec = importlib.util.spec_from_file_location("archived_turn_stats", path)
        self.module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.module)

    def test_two_seats_share_a_cluster_and_zeros_remain_in_denominator(self):
        # These signed sums are measured in integer ticks, two hands per deck.
        result = self.module.describe_clusters([400, 0, -200, 0], 2)
        self.assertEqual(result["gain_bb100"], 12.5)
        self.assertEqual(result["positive_cluster_contribution_bb100"], 25.0)
        self.assertEqual(result["negative_cluster_contribution_bb100"], -12.5)
        self.assertEqual(result["nonzero_clusters"], 2)
        self.assertEqual(result["drop_largest_absolute"][0]["remaining_gain_bb100"], -50/3)

    def test_cross_source_pairing_cancels_shared_shocks(self):
        result = self.module.cross_source([605,405,-95], [600,400,-100], 1)
        self.assertEqual(result["gain_bb100"], 2.5)
        self.assertEqual(result["ci95"], [2.5,2.5])


if __name__ == "__main__":
    unittest.main()
