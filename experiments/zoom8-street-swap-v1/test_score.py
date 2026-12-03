import unittest

import numpy as np

from score import HYBRIDS, cluster_components, effects, interpret, screen, select


class StreetSwapScoringTests(unittest.TestCase):
    def test_factorial_and_ordered_effects_respect_pairing(self):
        # Same correlated deal values across arms, changed components vary per deal.
        base = np.array([20.,-200.,4.,78.])
        pre = np.array([1.,2.,-2.,0.])
        post = np.array([4.,-2.,7.,9.])
        joint = np.array([-1.,3.,6.,5.])
        s = cluster_components(base,base+pre,base+post,base+pre+post+joint)
        np.testing.assert_array_equal(s["interaction"],joint)
        np.testing.assert_array_equal(s["pre_with_late_post"],pre+joint)
        np.testing.assert_array_equal(s["post_with_early_pre"],post)
        np.testing.assert_array_equal(s["symmetric_pre"],pre+joint/2)
        np.testing.assert_array_equal(s["symmetric_post"],post+joint/2)
        np.testing.assert_array_equal(s["symmetric_pre_minus_post"],pre-post)

    def test_uses_deal_as_independent_unit_and_original_bb(self):
        a = np.zeros((3,5,8),dtype=int)
        rank_only = np.zeros_like(a)
        rank_only[0,:,:] = 200
        arms = {k:dict(ticks=v) for k,v in zip(("early",*HYBRIDS,"late"),(a,rank_only,a,rank_only))}
        e = effects(arms)
        self.assertEqual(e["overall"]["total"]["independent_deal_clusters"],5)
        self.assertAlmostEqual(e["overall"]["total"]["net_bb100"],100/3)
        self.assertEqual(e["rank_price_tree"]["symmetric_pre"]["ci95"],[100.,100.])
        self.assertEqual(interpret(e["rank_price_tree"])["larger_contribution_in_direction_of_net"],"preflop")
        self.assertEqual(interpret(e["categorical_spend_budget"])["net_direction"],"unresolved")

    def test_diagnostic_gate_is_weaker_than_confirmation_gate(self):
        early = np.zeros((3,10,8),dtype=int)
        # The left tail is fixed. The categorical point improves, but its CI crosses zero.
        early[:,0:2] = -40_000
        mixed = early.copy()
        mixed[0,2:] += 300
        mixed[1,2:] += np.array([90,-90]*3+[90,-80])[:,None]
        late = mixed.copy()
        late[1,2:] -= 120
        fold = np.zeros_like(early)-20000
        d = screen(mixed,early,late,fold,25,False)
        c = screen(mixed,early,late,fold,25,True)
        self.assertTrue(d["eligible"])
        self.assertFalse(c["eligible"])
        self.assertEqual(c["failed_checks"],["categorical_lower_nonnegative_vs_early"])
        self.assertEqual(select(dict.fromkeys(HYBRIDS,d)),"late_pre")
        self.assertIsNone(select(dict.fromkeys(HYBRIDS,c)))


if __name__ == "__main__":
    unittest.main()
