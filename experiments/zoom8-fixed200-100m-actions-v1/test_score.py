import unittest

import numpy as np

import score


class SwitchScoringTests(unittest.TestCase):
    def test_frequency_denom_and_deal_pairing_include_zero_terminal_deltas(self):
        result = score.Group(4)
        result.add(0, 0, 200)
        result.add(0, 0, 200)
        result.add(1, 2, 0)
        row = result.summarize(26)
        self.assertAlmostEqual(row["bb100"], 100*2/96)
        self.assertAlmostEqual(row["changes_per_100"], 100*3/96)
        self.assertAlmostEqual(row["bb_per_change"], 2/3)
        self.assertAlmostEqual(row["by_seed_bb100"]["11"], 100*2/32)
        xi = np.array([2., 0., 0., 0.])*100/24
        self.assertAlmostEqual(row["ci95"][1], xi.mean() + 1.96*xi.std(ddof=1)/2)
        self.assertGreater(row["family95"][1], row["ci95"][1])

    def test_action_classes_and_late_minus_early_telescope(self):
        e = dict(hero=3,k=1,old="call",new="raise_large",old_ticks=100,new_ticks=800,
                 old_src=0,new_src=1,price_ticks=100,pot_ticks=700,raises=1,
                 facing=True,street=0,delta=-100)
        before = [0]*8
        after = [0]*8
        after[3] = -100
        visit = [1]*8
        score.check_seats(before, after, visit, [e])
        pairs = dict(score.labels(e))
        self.assertEqual(pairs["street_transition"], "preflop/passive/raise")
        self.assertEqual(pairs["street_action"], "preflop/call/raise_large")
        with self.assertRaisesRegex(ValueError, "telescop"):
            score.check_seats(before, before, visit, [e])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            score.check_seats(before, after, visit, [e,e])

    def test_tail_decisions_are_attributed_and_unchanged_moves_rejected(self):
        e = dict(hero=0,k=10,old="raise_large",new="raise_small",old_ticks=900,new_ticks=500,
                 old_src=0,new_src=0,price_ticks=0,pot_ticks=600,raises=0,
                 facing=False,street=3,delta=0)
        v = [10]+[0]*7
        score.check_seats([0]*8, [0]*8, v, [e])
        self.assertEqual(dict(score.labels(e))["order"],"9+")
        self.assertEqual(dict(score.labels(e))["street_transition"],"river/raise/raise")
        with self.assertRaisesRegex(ValueError, "unchanged"):
            score.check_seats([0]*8,[0]*8,v,[dict(e,new="raise_large",new_ticks=900)])


if __name__ == "__main__":
    unittest.main()
