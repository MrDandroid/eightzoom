"""Small exact examples for correlated deals, fractional tails and source vetoes."""
import math
import unittest

import numpy as np

from score import compare, paired_group


class MultiSeedScores(unittest.TestCase):
    def test_reused_seed_fields_and_seats_do_not_multiply_deal_count(self):
        early = np.zeros((3,3,4,8),dtype=np.int64)
        deck_changes = np.array([-200,0,0,600])
        late = early + deck_changes[None,None,:,None]
        result = compare(early,late,early[0],25)
        delta = result["overall"]["delta"]
        self.assertEqual(delta["independent_deal_clusters"],4)
        self.assertAlmostEqual(delta["net_bb100"],50)
        manual_half = 1.96*np.std([-100,0,0,300],ddof=1)/math.sqrt(4)
        self.assertAlmostEqual(delta["ci95"][0],50-manual_half)
        self.assertEqual(len(result["by_seed"]),3)
        self.assertEqual(len(result["by_source"]),3)
        self.assertEqual(result["by_seed"]["22"]["by_source"]["categorical_spend_budget"]["delta"],delta)

    def test_pooled_tail_uses_actual_hands_not_averaged_wallets(self):
        early = np.zeros((3,3,10,8),dtype=np.int64)
        for s in range(3):
            early[s,:,:,s] = -40000
        result = compare(early, early, early[0],25)["overall"]
        self.assertEqual(result["tail_difference"]["early"]["cvar10_bb"],-200)
        self.assertTrue(result["tail_difference"]["early_floor_saturated"])
        self.assertEqual(result["tail_difference"]["ci95"],[0,0])
        self.assertEqual(result["full_stack_loss_pct"]["early"],12.5)
        self.assertEqual(result["full_stack_loss_pct"]["delta_pp"],0)

    def test_fractional_mass_and_tail_difference_are_separate_marginals(self):
        early = np.zeros((2,8),dtype=np.int64)
        late = early.copy()
        early[0,:2] = [-40000,-2000]
        late[1,:2] = [-40000,-2000]
        result = paired_group(early,late)
        risk = result["tail_difference"]
        self.assertAlmostEqual(risk["late"]["cvar10_bb"],(-200-.6*10)/1.6)
        self.assertEqual(risk["delta_cvar10_bb"],0)
        self.assertLess(risk["ci95"][0],0)
        self.assertEqual(risk["late"]["worst10_mean_bb"],-105)

    def test_growth_does_not_overrule_a_source_regression(self):
        early = np.zeros((3,3,10,8),dtype=np.int64)
        late = early+600
        late[:,1,:,:] = -100
        report = compare(early,late,early[0],25)
        self.assertTrue(report["gate"]["growth_evidence_pass"])
        self.assertEqual(report["gate"]["positive_seeds"],3)
        self.assertEqual(report["gate"]["adverse_sources"],["categorical_spend_budget"])
        self.assertEqual(report["gate"]["conclusion"],"FAIL")

    def test_floor_can_hide_growth_in_bust_frequency(self):
        early = np.zeros((10,8),dtype=np.int64)
        early[:,0] = -40000
        late = early.copy()
        late[:,1] = -40000
        report = paired_group(early,late)
        self.assertEqual(report["tail_difference"]["delta_cvar10_bb"],0)
        self.assertEqual(report["full_stack_loss_pct"]["delta_pp"],12.5)


if __name__ == "__main__":
    unittest.main()
