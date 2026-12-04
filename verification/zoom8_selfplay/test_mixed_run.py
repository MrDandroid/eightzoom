import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from verification.zoom8_selfplay import mixed_run as runner


class MixedOperatorTests(unittest.TestCase):
    def test_versioned_rake_cap_and_public_profile_must_agree(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'setup.json'
            for version, cap in (('v5', 10), ('v6', 5)):
                profile = 'zoom8-mixed-depth-' + version
                config = dict(format=profile, game=dict(players=8, sb=100, bb=200, rake_bps=500,
                              cap_bb=cap, rake_preflop=False), mixed_depth=dict(min_ticks=10000,
                              max_ticks=60000, rake_bps=500, rake_cap_bb=cap, rake_preflop=False))
                path.write_text(json.dumps(config))
                self.assertEqual(runner.validated_config(path, profile), config)
                wrong_cap = 10 if cap == 5 else 5
                for field, value in (('cap_bb', wrong_cap), ('rake_preflop', True), ('rake_bps', 400)):
                    path.write_text(json.dumps(config | {'game': config['game'] | {field: value}}))
                    with self.assertRaises(ValueError):
                        runner.validated_config(path, profile)
                if version == 'v6':
                    for field, value in (('rake_cap_bb', wrong_cap), ('rake_preflop', True), ('rake_bps', 400)):
                        path.write_text(json.dumps(config | {'mixed_depth': config['mixed_depth'] | {field: value}}))
                        with self.assertRaises(ValueError):
                            runner.validated_config(path, profile)

    def test_auto_respects_affinity_and_host_reserve(self):
        spec = runner.capacity(20*runner.GIB, 900*runner.GIB, 12, 0, None)
        self.assertEqual(spec['threads'], 12)
        self.assertGreater(spec['store_gb'], 0)
        self.assertLessEqual(spec['planned_peak_bytes']+runner.MIN_RAM, 20*runner.GIB)
        for memory, disk in [(4*runner.GIB,100*runner.GIB),(20*runner.GIB,50*runner.GIB)]:
            with self.assertRaises(ValueError):
                runner.capacity(memory,disk,12,0,None)
        with self.assertRaises(ValueError):
            runner.capacity(20*runner.GIB,100*runner.GIB,12,13,None)
        with self.assertRaises(ValueError):
            runner.capacity(20*runner.GIB,100*runner.GIB,12,2,100.)

    def test_only_completed_mixed_checkpoints_count(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            one=root/'checkpoint-100'; one.mkdir()
            (one/'complete.json').write_text('{"iteration":100,"rules":"zoom8-mixed-depth-v1"}')
            (root/'checkpoint-200').mkdir()
            self.assertEqual(runner.latest(root)[0],100)
            (one/'complete.json').write_text('{"iteration":100,"rules":"zoom8-200bb"}')
            with self.assertRaises(ValueError): runner.latest(root)

    def test_guard_requests_soft_stop_and_enforces_floor(self):
        self.assertEqual(runner.pressure(8*runner.GIB,100*runner.GIB),'ok')
        self.assertEqual(runner.pressure(5*runner.GIB,100*runner.GIB),'save')
        self.assertEqual(runner.pressure(10*runner.GIB,51*runner.GIB),'save')
        self.assertEqual(runner.pressure(3*runner.GIB,100*runner.GIB),'hard_stop')
        self.assertEqual(runner.pressure(10*runner.GIB,49*runner.GIB),'hard_stop')

    def test_separate_versions_cannot_resume_each_other(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            generation=folder/'checkpoint-5'
            generation.mkdir()
            (generation/'complete.json').write_text('{"iteration":5,"rules":"zoom8-mixed-depth-v2"}')
            with self.assertRaises(ValueError):
                runner.latest(folder,'zoom8-mixed-depth-v1')
            self.assertEqual(runner.latest(folder,'zoom8-mixed-depth-v2')[0],5)

    def test_relocated_buckets_and_stop_bound_to_this_process(self):
        with patch.dict('os.environ', {'ZOOM8_THREADS':'900','ZOOM8_STORE_GB':'999',
                                       'ZOOM8_ARENA_GB':'90','ZOOM8_INDEX_GB':'90'},clear=False):
            env=runner.child_environment(Path('relocated'),Path('run/stop'),3,.8)
        self.assertEqual(env['ZOOM8_BUCKETS'],str(Path('relocated').resolve()))
        self.assertEqual(env['ZOOM8_THREADS'],'3')
        self.assertEqual(env['ZOOM8_STORE_GB'],'0.8')
        self.assertNotIn('ZOOM8_INDEX_GB',env)
        self.assertNotIn('ZOOM8_ARENA_GB',env)
        self.assertEqual(env['ZOOM8_STOP_FILE'],str(Path('run/stop').resolve()))


if __name__=='__main__':
    unittest.main()
