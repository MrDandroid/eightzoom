import importlib.util
from pathlib import Path
import unittest
import numpy as np

spec=importlib.util.spec_from_file_location("bank_score",Path(__file__).with_name("score.py"))
score=importlib.util.module_from_spec(spec)
spec.loader.exec_module(score)


class Statistics(unittest.TestCase):
    def test_no_pseudoreplication(self):
        a=np.arange(48).reshape(4,12)
        self.assertEqual(score.interval(a),score.interval(np.repeat(a,4,axis=1)))

    def test_lower_tail_uses_individual_hands_not_averaged_draws(self):
        a=np.array([[[-2000,2000]]*4,[[0,0]]*4])
        est,_=score.tails(a)
        self.assertEqual(est["cvar10_bb"],-10)
        self.assertEqual(est["worst10_mean_bb"],-10)

    def test_draw_quantile_coupling_and_no_field_or_training_seed(self):
        draws=[score.component(127,c,h,r,64) for c in range(32) for h in range(8) for r in range(4)]
        self.assertEqual(set(draws),set(range(64)))
        small=[score.component(127,c,h,r,16) for c in range(32) for h in range(8) for r in range(4)]
        self.assertEqual(small,[x//4 for x in draws])

    def test_power_for_actual_effect_has_both_selected_constraints(self):
        plan=score.power_plan(850,700,1200)
        self.assertTrue(plan["feasible"])
        self.assertGreaterEqual(plan["primary_probability"],.8)
        self.assertGreaterEqual(max(plan["path_A_probability"],plan["path_B_joint_lower_bound"]),.8)
        self.assertEqual(plan["total_blind_deals"],2*plan["primary_iid_deals"])
        self.assertFalse(score.power_plan(1e6,1e6,1e6)["feasible"])

    def test_separates_bank_improvement_from_relative_to_legacy_and_folds(self):
        L=np.arange(8).reshape(4,1,1,2,1)
        early=np.broadcast_to(L,(4,3,3,2,1))
        bank=np.repeat(early,4,axis=-1)
        arms={"bank_early":bank,"bank_late":bank+100,"legacy_early":early,"legacy_late":early+350,"fold":early}
        s=score.subset_report(arms,np.s_[:])
        self.assertEqual(s["bank_gain"]["bb100"],50)
        self.assertEqual(s["late_bank_minus_legacy"]["bb100"],-125)
        by={n:s for n in ("iid","interior","boundary")}
        self.assertTrue(score.gate(by,"dev",[1]*4)["eligible_for_blind"])
        formal=score.gate(by,"confirm",[1]*4)
        self.assertEqual(formal["verdict"],"INCONCLUSIVE")
        self.assertFalse(formal["path_A"] or formal["path_B"])

    def test_source_regression_stops_dev_even_with_pooled_gains(self):
        scale=np.zeros((4,3,3,8,4))
        late=scale+100
        late[:,:,1]=-25
        arms={"bank_early":scale,"bank_late":late,"legacy_early":scale,"legacy_late":scale,"fold":scale}
        s=score.subset_report(arms,np.s_[:])
        g=score.gate({n:s for n in ("iid","interior","boundary")},"dev",[1]*4)
        self.assertFalse(g["eligible_for_blind"])
        self.assertIn("negative categorical_spend_budget stage gain",g["reasons"])


if __name__ == "__main__":
    unittest.main()
