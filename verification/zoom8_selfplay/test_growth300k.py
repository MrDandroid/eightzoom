import unittest
from . import growth300k as g

class BoundedContinuation(unittest.TestCase):
    def test_dead_aggregate_watchdog_prevents_individual_job_admission(self):
        class Dead:
            def poll(self):return 1
        self.assertIsNotNone(g.watchdog_problem(Dead()))
        class Alive:
            def poll(self):return None
        self.assertIsNone(g.watchdog_problem(Alive()))
    def test_stop_receipt_names_actual_completed_stage(self):
        from .growth_watchdog import stop_verdict
        r=stop_verdict('deadline',[11],{},stage=300000)
        self.assertEqual(r['completed300kseeds'],[11])
        self.assertNotIn('completed200kseeds',r)
    def test_full_evaluation_cost_separates_startup_from_per_cluster_work(self):
        # Model restore/hash verification are paid once per arm, not N/devN times.
        jobs=[dict(wall=40.,loop=10.)]*6
        self.assertEqual(g.projected_seconds(jobs,256,8192),2910.)
    def test_inconsistent_timer_cannot_admit_an_underestimated_final(self):
        with self.assertRaises(ValueError):
            g.projected_seconds([dict(wall=1.,loop=2.)],256,8192)
    def test_original_deadline_and_new_decks_remain_frozen(self):
        self.assertEqual(g.DEADLINE,g.jobs.DEADLINE)
        self.assertEqual((g.REFERENCE,g.TARGET),(200000,300000))
        self.assertEqual((g.DEV,g.FINAL),(202611261701,202611261702))
    def test_two_seed_waves_fit_but_missing_evaluation_reserve_is_rejected(self):
        self.assertTrue(g.admit_time(3000,[],3))
        self.assertFalse(g.admit_time(2600,[],3))
        self.assertFalse(g.admit_time(1000,[800],1))

if __name__=='__main__':unittest.main()
