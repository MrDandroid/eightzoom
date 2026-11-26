import unittest
import numpy as np
from . import corrected_growth as old
from . import growth500k as g

class AuthorizedContinuation(unittest.TestCase):
    def test_slow_disk_scan_does_not_block_resource_monitor_heartbeat(self):
        from .growth_watchdog import DiskSampler
        import time
        def slow():time.sleep(.3);return {'added':7,'free':90}
        sampler=DiskSampler(slow)
        try:
            start=time.monotonic();self.assertIsNone(sampler.latest)
            self.assertLess(time.monotonic()-start,.1)
            time.sleep(.4)
            self.assertEqual(sampler.latest['added'],7)
        finally:sampler.close()
    def test_secondary_guard_stops_owned_parent_without_foreground_polling(self):
        import tempfile,json,subprocess,sys,os,time,psutil
        from pathlib import Path
        base=Path('E:/eightzoom/outputs/zoom8-test-temp');base.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=base) as folder:
            root=Path(folder);(root/'parent-watchdog.jsonl').write_text(json.dumps({'epoch':time.time()-10})+'\n')
            # Only this test's newly created toy process is a kill target.
            owner=subprocess.Popen([sys.executable,'-c','import time;time.sleep(30)','verification.zoom8_selfplay.growth500k'],creationflags=subprocess.CREATE_NO_WINDOW)
            try:
                created=psutil.Process(owner.pid).create_time();env=dict(os.environ,ZOOM8_CORRECTED_GROWTH_ROOT=str(root))
                guard=subprocess.run([sys.executable,'-X','utf8','-m','verification.zoom8_selfplay.growth500k','sentinel',str(owner.pid),repr(created)],
                    env=env,capture_output=True,timeout=10,creationflags=subprocess.CREATE_NO_WINDOW)
                self.assertEqual(guard.returncode,0,guard.stderr.decode(errors='replace'))
                self.assertIsNotNone(owner.poll())
                self.assertEqual(json.loads((root/'sentinel-guard-stop.json').read_bytes())['conclusion'],'INCONCLUSIVE')
            finally:
                if owner.poll() is None:owner.kill()
                owner.wait()
    def test_recovery_cannot_adopt_after_formal_results_or_from_a_live_owner(self):
        g.validate_adoption(planned=True,prior_conclusion='INCONCLUSIVE',formal_started=False,owner_alive=False)
        for change in [{'planned':False},{'formal_started':True},{'owner_alive':True},{'prior_conclusion':'PASS'}]:
            args=dict(planned=True,prior_conclusion='INCONCLUSIVE',formal_started=False,owner_alive=False)|change
            with self.assertRaises(ValueError):g.validate_adoption(**args)
    def test_hung_watchdog_is_not_healthy_merely_because_pid_is_alive(self):
        self.assertIsNotNone(g.heartbeat_problem({'epoch':10},now=14))
        self.assertIsNone(g.heartbeat_problem({'epoch':10},now=11))
    def test_partially_published_completion_cannot_crash_watchdog(self):
        import tempfile
        from pathlib import Path
        from .growth_watchdog import read_completion
        base=Path('E:/eightzoom/outputs/zoom8-test-temp');base.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=base) as folder:
            p=Path(folder)/'completion.json';p.write_text('{')
            self.assertIsNone(read_completion(p))
            p.write_text('{"epoch":1}')
            self.assertEqual(read_completion(p),{'epoch':1})
    def test_deadline_extension_is_explicit_and_does_not_change_old_default(self):
        args=dict(now=old.DEADLINE+1,rss=0,available=5*old.GIB,free=90*old.GIB,added=0)
        self.assertIsNotNone(old.guard(**args))
        self.assertIsNone(old.guard(**args,deadline=g.DEADLINE))
        self.assertEqual(g.DEADLINE-old.DEADLINE,4*3600)
    def test_serial_admission_reserves_all_seeds_and_judge(self):
        self.assertTrue(g.admit_time(12000,[],3))
        self.assertFalse(g.admit_time(3000,[1000],3))
    def test_prior_bytes_are_not_reset_by_new_directory(self):
        self.assertEqual(g.charge(prior=10,current=5,build=8,build_baseline=6),17)
    def test_physical_space_admission_reserves_next_uncompressed_checkpoint(self):
        self.assertTrue(g.admit_disk(10*old.GIB,6*old.GIB))
        self.assertFalse(g.admit_disk(15*old.GIB,6*old.GIB))
    def test_primary_and_marginal_contrasts_cannot_be_confused(self):
        a=np.zeros((3,3,8,8));b=a+1;c=a+.5;fold=np.zeros((3,8,8))
        r=g.score_versions({200000:a,300000:b,500000:c},fold)
        self.assertAlmostEqual(r['primary']['delta_500k_minus200k']['net_bb100'],50)
        self.assertAlmostEqual(r['marginal']['delta_500k_minus300k']['net_bb100'],-50)
        self.assertEqual(r['conclusion'],'FAIL')

if __name__=='__main__':unittest.main()
