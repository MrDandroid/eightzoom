import unittest
from . import growth1m as g

class ControlledMillion(unittest.TestCase):
    def test_training_and_checkpoint_share_authorized_wall_time_without_seed_division(self):
        parent,native=g.training_budget(10800)
        self.assertGreater(parent,10000)
        self.assertEqual(parent-native,30)
        self.assertLess(parent,10800)
        self.assertLessEqual(g.training_budget(50000)[0],36000)
        with self.assertRaises(ValueError):g.training_budget(40)
    def test_disappearing_build_temp_retries_without_freshening_missing_sample(self):
        from .growth_watchdog import DiskSampler
        import time
        calls=[]
        def query():
            calls.append(1)
            if len(calls)==1:raise FileNotFoundError('temporary compiler directory disappeared')
            return {'added':123,'free':456}
        sampler=DiskSampler(query)
        try:
            time.sleep(.2)
            self.assertIsNone(sampler.error)
            self.assertEqual(sampler.latest['added'],123)
            self.assertGreaterEqual(len(calls),2)
        finally:sampler.close()
    def test_persistently_missing_paths_still_fail_closed(self):
        from .growth_watchdog import DiskSampler
        import time
        def missing():raise FileNotFoundError('missing root')
        sampler=DiskSampler(missing)
        try:
            time.sleep(.35)
            self.assertIsNotNone(sampler.error)
            self.assertIsNone(sampler.latest)
        finally:sampler.close()
    def test_new_disk_limit_preserves_ram_and_deadline_guards(self):
        args=dict(now=g.OLD_DEADLINE-1,rss=0,available=5*g.jobs.GIB,free=90*g.jobs.GIB,added=30*g.jobs.GIB)
        self.assertIsNone(g.campaign_guard(**args))
        for change in [dict(added=40*g.jobs.GIB+1),dict(rss=14*g.jobs.GIB+1),dict(available=4*g.jobs.GIB-1),dict(now=g.DEADLINE)]:
            self.assertIsNotNone(g.campaign_guard(**(args|change)))
    def test_all_three_jobs_and_judge_must_fit(self):
        self.assertFalse(g.admit_time(1200,[],3))
        self.assertTrue(g.admit_time(23000,[],3))
    def test_disk_admission_carries_old_cost_and_reserves_remaining_seeds(self):
        gb=g.jobs.GIB
        self.assertTrue(g.admit_disk(19*gb,3,5*gb))
        self.assertFalse(g.admit_disk(25*gb,3,5*gb))
    def test_incomplete_power_is_rejected_before_formal_returns(self):
        self.assertEqual(g.required_clusters(8000),8192)
        with self.assertRaises(ValueError):g.required_clusters(65537)

if __name__=='__main__':unittest.main()
