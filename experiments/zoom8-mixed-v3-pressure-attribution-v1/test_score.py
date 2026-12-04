from statistics import NormalDist
import unittest

import score


def fixture():
    """Only the second deal changes. One seed has an interacting preflop/flop gain."""
    for c in range(2):
        rows = []
        for seed in score.SEEDS:
            for hero in range(8):
                active = c == 1 and seed == 11
                masks = [100 + 200 * (active and mask & 3 == 3) for mask in range(16)]
                support = [[1, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]]
                late_support = [[0, 1, 0], *support[1:]] if active else support
                first = dict(step=5, street=0, early_action="call", late_action="raise",
                             early_paid=400, late_paid=1100, to_call=400, pot=1000) if active else None
                rows.append(dict(cluster=c, seed=seed, hero=hero, source=score.PRESSURE,
                                 mask_ticks=masks, early_ticks=100, late_ticks=masks[-1], first=first,
                                 early_rake_ticks=3, late_rake_ticks=3,
                                 early_support=support, late_support=late_support))
        yield rows


class TestScoring(unittest.TestCase):
    def test_street_interaction_and_sign(self):
        masks = [900 - 30 * ((mask & 1) > 0) + 240 * ((mask & 14) == 14)
                 for mask in range(16)]
        self.assertEqual(score.shapley_twelfths(masks), [-360, 960, 960, 960])

    def test_deal_cluster_pairing_and_observational_partition(self):
        r = score.summarize(fixture(), 2)
        gain = r["endpoints"]["gain_bb100"]
        self.assertAlmostEqual(gain["estimate"], 100 / 6)
        z = NormalDist().inv_cdf(.975)
        self.assertAlmostEqual(gain["ci95"][0], (1 - z) * 100 / 6)
        self.assertAlmostEqual(r["street_shapley"]["flop"]["estimate"], 100 / 12)
        self.assertEqual(r["street_shapley"]["turn"]["ci95"], [0, 0])
        self.assertEqual(r["by_seed"]["22"]["endpoints"]["gain_bb100"]["estimate"], 0)
        group = r["first_action"]["preflop"]["call->raise"]
        self.assertEqual(group["hands"], 8)
        self.assertAlmostEqual(group["frequency_pct"]["estimate"], 100 / 6)
        self.assertEqual(group["contribution_bb100"], gain)
        self.assertEqual(group["conditional_gain_bb_per_hand"]["ci95"], [1, 1])
        self.assertEqual(r["first_street"]["same_path"]["hands"], 40)
        self.assertEqual(r["lookup_support"]["any_fallback"]["conditional_late_bb_per_hand"]["estimate"], 1.5)
        self.assertEqual(r["lookup_support"]["both_all_hit"]["hands"], 40)
        sizes = r["first_size"]["preflop"]["call->raise"]
        self.assertEqual(sum(x["hands"] for x in sizes.values()), 8)

    def test_same_path_mismatch_rejected_even_when_payoff_difference_zero(self):
        rows = list(fixture())
        rows[0][0]["late_rake_ticks"] += 1
        with self.assertRaisesRegex(ValueError, "same path"):
            score.summarize(rows, 2)

    def test_context_marginals_and_paired_order_dependence(self):
        r = score.summarize(fixture(), 2)
        pre = r["street_context"]["preflop"]
        self.assertEqual(pre["marginal_by_preceding_mask"]["0"]["estimate"], 0)
        self.assertAlmostEqual(pre["marginal_by_preceding_mask"]["2"]["estimate"], 100/6)
        self.assertEqual(pre["last_minus_first_bb100"], r["endpoints"]["gain_bb100"])
        self.assertEqual(r["street_context"]["river"]["last_minus_first_bb100"]["ci95"], [0, 0])

    def test_endpoint_and_coordinate_mismatch_rejected(self):
        rows = list(fixture())
        rows[0][0]["mask_ticks"][15] = 5
        with self.assertRaisesRegex(ValueError, "endpoint"):
            score.summarize(rows, 2)
        rows = list(fixture())
        rows[0][-1] = rows[0][0]
        with self.assertRaisesRegex(ValueError, "coordinate"):
            score.summarize(rows, 2)

    def test_nonconstant_ratio_uses_paired_cluster_influence(self):
        rows = list(fixture())
        # One fallback on the first deal gains zero. The other eight each gain one BB.
        rows[0][0]["early_support"][0] = [0, 0, 1]
        result = score.summarize(rows, 2)["lookup_support"]["any_fallback"]
        ratio = result["conditional_gain_bb_per_hand"]
        self.assertAlmostEqual(ratio["estimate"], 8 / 9)
        self.assertAlmostEqual(ratio["se"], 16 / 81)

if __name__ == "__main__":
    unittest.main()
