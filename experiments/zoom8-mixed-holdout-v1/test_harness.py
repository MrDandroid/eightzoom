import unittest
import numpy as np
from protocol import make_schedules
from score import compare, depth_delta, power_plan, tails


class HoldoutChecks(unittest.TestCase):
    def test_layout_orbits_and_fractional_ticks(self):
        specs=make_schedules(80,120)
        all_rows=[v for spec in specs.values() for v in spec["stacks"]]
        self.assertEqual(len({tuple(sorted(v)) for v in all_rows}),200)
        for s in specs.values():
            self.assertTrue(all(v%200 for row in s["stacks"][2::4] for v in row))
            self.assertTrue(all(min(row)==10000 and max(row)==60000 for row in s["stacks"][3::4]))

    def test_whole_stack_and_cvar_use_actual_hero_stacks(self):
        stacks=np.array([[10000,12000,14000,16000,18000,20000,22000,24000]]*4)
        e=np.zeros((4,3,3,8),dtype=int)
        l=e.copy()
        e[:,:,:,0]=-10000
        result=compare(e,l,l[:,0:1],stacks)
        self.assertEqual(result["whole_stack_loss"]["early_pct"],12.5)
        self.assertEqual(result["tail"]["early"]["cvar10_bb"],-50)
        self.assertEqual(result["gain"]["bb100"],625)
        self.assertEqual(result["gain"]["deals"],4)
        self.assertEqual(depth_delta(e,l,stacks<11000)["gain_bb100"],5000)

    def test_fractional_tail_and_paired_power(self):
        tail,_=tails(np.array([[-20.,-10.,0.,0.,0.,0.],[0.,0.,0.,0.,0.,0.]]))
        self.assertAlmostEqual(tail["cvar10_bb"],(-20-.2*10)/1.2)
        spec=dict(power_sd_inflation=1.15,power=.8,power_alternative_bb100=50,
                  practical_gain_bb100=25,minimum_confirm_iid_deals=1024,max_confirm_deals=24576)
        p=power_plan(900,spec)
        self.assertTrue(p["feasible"])
        self.assertGreaterEqual(p["expected_primary_pass_probability"],.8)
        self.assertFalse(power_plan(7000,spec)["feasible"])


if __name__=="__main__":
    unittest.main()
