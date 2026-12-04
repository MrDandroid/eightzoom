import unittest

import numpy as np

from score import FROZEN_SHA256, PROTOCOL, coverage, deal_mean, digest, rank_effects


class Fixed200ScoreTests(unittest.TestCase):
    def test_exact_preregistration(self):
        self.assertEqual(digest(PROTOCOL), FROZEN_SHA256)

    def test_street_coverage_weights_actual_visits(self):
        old = np.zeros((3,3,5,4,3),int)
        old[:,:,0,:,0] = 20
        old[:,:,1:,:,2] = 1
        new = old.copy()
        new[:,:,1:,:,0] = 1
        new[:,:,1:,:,2] = 0
        r = coverage(old,new)["all"]["river"]
        self.assertAlmostEqual(r["old"]["point"],20/24)
        self.assertEqual(r["old"]["counts"],dict(matched=180, empty=0, missing=36))
        self.assertEqual(r["new"]["point"],1)
        self.assertAlmostEqual(r["improvement"]["point"],4/24)

    def test_action_repair_uses_all_hands_and_exact_money(self):
        # Just one of 16 seat hands per seed is affected, so a 2BB repair contributes
        # 12.5BB/100, despite providing 2BB on each hand where it actually fired.
        net = np.zeros((3,3,2,8),np.int32)
        alt = np.zeros((3,2,2,8),np.int32)
        mask = np.zeros_like(alt)
        alt[:,0,0,0] = 400
        mask[:,0,0,0] = 1
        result, effects = rank_effects(net,alt,mask)
        jam = result["first_optional_shove"]
        self.assertEqual(jam["bb100"]["point"],12.5)
        self.assertEqual(jam["hands_per100"]["point"],6.25)
        self.assertEqual(jam["affected_hands"],3)
        self.assertAlmostEqual(deal_mean(effects[0]*.5)["point"],6.25)


if __name__ == "__main__":
    unittest.main()
