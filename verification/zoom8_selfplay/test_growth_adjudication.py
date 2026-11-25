import unittest
import numpy as np
from .growth_adjudication import tail_contrast,tail_decision,audit_formal_arm

class TailChecks(unittest.TestCase):
    def test_valid_manifest_cannot_impersonate_another_training_seed(self):
        m={'seed':11,'profile':{'seed':11},'completed_boundary':50000}
        with self.assertRaises(ValueError):
            audit_formal_arm(m,{},seed=22,stage=50000,digest='a',frozen_digest='a',clusters=8,deck=1)
    def test_freeze_and_actual_consumed_manifest_must_both_match(self):
        m={'seed':11,'profile':{'seed':11},'completed_boundary':50000,'game':{},'sizing':{}}
        p={'arm':'test','deck_seed':1,'clusters_per_field':8,'consumed_sha256':{'test':'changed'},'game':{},'sizing':{}}
        with self.assertRaises(ValueError):audit_formal_arm(m,p,seed=11,stage=50000,digest='a',frozen_digest='a',clusters=8,deck=1)
    def test_small_adverse_point_with_wide_interval_does_not_fail(self):
        self.assertEqual(tail_decision(dict(delta_cvar10_bb=-.01,ci95=[-1,1])),'UNRESOLVED_ADVERSE_POINT')
    def test_constant_full_buyin_tail_has_exact_zero_paired_change(self):
        a=np.full((3,3,12,8),-200.)
        a[:,:,6:,:]=0
        r=tail_contrast(a,a)
        self.assertEqual(r['delta_cvar10_bb'],0)
        self.assertEqual(r['ci95'],[0,0])
        self.assertEqual(r['left_cvar10_bb'],-200)
    def test_exact_constant_tail_shift_is_detected_in_bb_not_bb100(self):
        a=np.full((3,3,12,8),-200.)
        b=np.full_like(a,-190.)
        r=tail_contrast(a,b)
        self.assertEqual(r['delta_cvar10_bb'],-10)
        self.assertEqual(r['ci95'],[-10,-10])
        self.assertEqual(tail_decision(r),'SIGNIFICANT_REGRESSION')

if __name__=='__main__':unittest.main()
