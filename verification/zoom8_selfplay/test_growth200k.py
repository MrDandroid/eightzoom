import unittest
from . import growth200k as g
from .growth_watchdog import stop_order,stop_verdict

class ContinuationChecks(unittest.TestCase):
    def test_duplicate_controller_cannot_write_another_completion(self):
        import tempfile
        from pathlib import Path
        base=Path('E:/eightzoom/outputs/zoom8-test-temp');base.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=base) as d:
            root=Path(d);g.claim_run(root)
            with self.assertRaises(FileExistsError):g.claim_run(root)
            self.assertFalse((root/'result.json').exists());self.assertFalse((root/'completion.json').exists())
    def test_resource_stop_overrides_any_provisional_pass(self):
        r=stop_verdict('deadline',[11],{'conclusion':'PASS'})
        self.assertEqual(r['conclusion'],'INCONCLUSIVE')
        self.assertEqual(r['completed200kseeds'],[11])
    def test_admission_reserves_other_seeds_and_evaluation(self):
        self.assertTrue(g.admit_time(5000,[600],3))
        self.assertFalse(g.admit_time(1500,[600],3))
    def test_watchdog_survives_until_controller_is_stopped(self):
        root=(1,1.);child=(2,2.);shim=(3,3.);watcher=(4,4.)
        self.assertEqual(stop_order([root,child,shim,watcher],{shim,watcher},root),[child,root])
    def test_current_deadline_is_absolute_and_fixed(self):
        self.assertEqual(g.DEADLINE,g.jobs.DEADLINE)
    def test_source_regression_cannot_be_hidden_by_positive_overall_gain(self):
        import numpy as np
        early=np.zeros((3,3,8,8));late=np.ones_like(early);late[:,0]=-1
        r=g.compute_scores(early,late,np.zeros((3,8,8)))
        self.assertTrue(r['growth_evidence_pass'])
        self.assertTrue(r['adverse_source'])
        self.assertFalse(r['quality_promotion_pass'])
        self.assertEqual(r['conclusion'],'FAIL')
        self.assertAlmostEqual(r['delta_200k_minus100k']['net_bb100'],100/3)
    def test_fixed_seed_and_source_axes_are_clustered_before_confidence_interval(self):
        import numpy as np
        early=np.full((3,3,8,8),-1.);late=np.zeros_like(early)
        r=g.compute_scores(early,late,np.zeros((3,8,8)))
        self.assertEqual(r['delta_200k_minus100k']['ci95'],[100,100])
        self.assertEqual(r['delta_200k_minus100k']['clusters'],8)
        self.assertEqual(r['positive_seeds'],3)
        self.assertEqual(r['conclusion'],'PASS')

if __name__=='__main__':unittest.main()
