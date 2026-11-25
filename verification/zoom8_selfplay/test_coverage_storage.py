import unittest
from . import coverage_storage as c

class Tests(unittest.TestCase):
    def test_budget_guard(self):
        base=dict(elapsed=0,rss=0,available=8*c.GIB,free=100*c.GIB,added=0)
        self.assertIsNone(c.guard(**base))
        for key,value in [('elapsed',7200),('rss',15*c.GIB),('available',3*c.GIB),('free',79*c.GIB),('added',21*c.GIB)]:
            self.assertIsNotNone(c.guard(**(base|{key:value})))

    def test_duplicates_and_nonfinite_are_not_outcomes(self):
        import numpy as np
        with self.assertRaises(ValueError):c.check_complete(np.array([float('nan')]))
        c.check_complete(np.array([1.,2.]))

    def test_protocol_rejects_wrong_mode_or_configuration(self):
        frozen=dict(evaluation=dict(deck_seed=17,clusters=8))
        config={'game':{'cap_bb':10}}
        p=dict(type='protocol',configuration=config,deck_seed=17,clusters_per_field=8,models=['a'],unknown_policy='uniform')
        c.verify_eval_protocol(p,frozen,config,['a'])
        with self.assertRaises(ValueError):c.verify_eval_protocol(p,frozen,{'game':{'cap_bb':5}},['a'])

    def test_final_model_receipt_must_match_frozen_hash(self):
        c.verify_model_receipt({'a':'hash'},{'model_sha256':{'a':'hash'}},['a'])
        with self.assertRaises(ValueError):c.verify_model_receipt({'a':'hash'},{'model_sha256':{'a':'changed'}},['a'])

    def test_next_seed_admission_reserves_evaluation_space(self):
        self.assertTrue(c.admit_next(10*c.GIB,[4*c.GIB]))
        self.assertFalse(c.admit_next(17*c.GIB,[4*c.GIB]))
        self.assertFalse(c.admit_next(19*c.GIB,[c.GIB]))

if __name__=='__main__':unittest.main()
