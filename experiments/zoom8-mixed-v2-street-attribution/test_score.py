import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np


spec = importlib.util.spec_from_file_location("street_swap_score", Path(__file__).with_name("score.py"))
score = importlib.util.module_from_spec(spec)
spec.loader.exec_module(score)


class StreetSwapMath(unittest.TestCase):
    def test_shapley_uses_all_coalitions_and_partitions_interactions(self):
        # Single street return 8 ticks, 2-street interaction 12 ticks, and
        # a 4-street interaction -20 ticks. Each synergy splits equally.
        values = np.zeros((16, 3), dtype=np.int64)
        for mask in range(16):
            effect = 8 * bool(mask & 1) + 12 * (mask & 6 == 6) - 20 * (mask == 15)
            values[mask] = np.array([13, 90, -5]) + np.array([1, 2, -1]) * effect
        units = score.shapley_twelfths(values)
        np.testing.assert_array_equal(units[:, 0], np.array([3, 1, 1, -5]) * 12)
        np.testing.assert_array_equal(units.sum(axis=0), 12 * (values[-1] - values[0]))
        np.testing.assert_array_equal(units[:, 2], -units[:, 0])

    def test_paired_interval_clusters_first_and_uses_original_bb_scale(self):
        # Identical replications of the same deal never narrow this interval.
        a = np.array([[200,200,200,200], [600,600,600,600]], dtype=float)
        basic = score.cluster_interval(a)
        duplicate = score.cluster_interval(np.repeat(a, 10, axis=1))
        self.assertEqual(basic,duplicate)
        self.assertAlmostEqual(basic["bb100"],200)
        self.assertAlmostEqual(basic["se_bb100"],100)
        np.testing.assert_allclose(basic["ci95"], [4,396], atol=1e-10)

    def test_rejects_missing_arm_or_nonintegral_raw_ticks(self):
        with self.assertRaises(ValueError):
            score.shapley_twelfths(np.ones((15, 4), dtype=int))
        with self.assertRaises(ValueError):
            score.shapley_twelfths(np.ones((16, 4), dtype=float))

    def test_nested_preflop_endpoints_bracket_correct_postflop_source(self):
        self.assertEqual([score.pre_arm(i, p) for p in (0,1) for i in (0,1,15)],
                         ["street-0","pre-1-post-0","street-1",
                          "street-14","pre-1-post-1","street-15"])

    def test_group_contribution_uses_full_hand_denominator_and_absent_deals(self):
        groups = score.FirstGroups(2, 1, 1)
        ev = dict(context="limped",from_paid=0,to_paid=80,price=0,pot=120,current_bet=50,
                  hero_stack=2200,early_source=1,late_source=0,factor=3,**{"from":"check","to":"raise"})
        groups.add(0,0,0,ev,1600)
        result = groups.report(["source"])["by_context"]["limped"]["all"]
        self.assertEqual(result["trials"],1)
        self.assertEqual(result["opportunities"],16)
        self.assertEqual(result["bb100"],50)  # 1600 ticks / 16 hands * 100 / 200.
        self.assertEqual(result["deals"],2)

    def test_rejects_mutated_raw_and_wrong_native_binary(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as directory:
            path = Path(directory)/"seed-11.jsonl"
            path.write_bytes(b"raw")
            receipt = dict(executable_sha256="a"*64, raw_sha256=score.sha(path))
            path.with_suffix(".receipt.json").write_text(json.dumps(receipt))
            self.assertEqual(score.bound_receipt(path, "a"*64), (receipt["raw_sha256"], "a"*64))
            with self.assertRaisesRegex(ValueError, "executable"):
                score.bound_receipt(path, "b"*64)
            path.write_bytes(b"other")
            with self.assertRaisesRegex(ValueError, "raw"):
                score.bound_receipt(path, "a"*64)


if __name__ == "__main__":
    unittest.main()
