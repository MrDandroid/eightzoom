"""Operational checks for server_threads.py. Uses no models or server data."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
spec = importlib.util.spec_from_file_location('server_threads', ROOT / 'server_threads.py')
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


class Profile(unittest.TestCase):
    def test_fresh_target_uses_native_schedule_and_validates_other_fields(self):
        original = dict(seed=11, threads=112, memory_gb=1200.0, planned_iterations=50000000000,
                        buckets='legacy-path', bucket_hashes=['abc'], snapshot_every=868055400, batch_size=256,
                        schedule=dict(discount_interval=41666666, lcfr_until=1785714285, prune_after=862068965,
                                      avg_after=3472221600, strategy_interval=10000))
        with tempfile.TemporaryDirectory() as path:
            root = Path(path)
            source = root / 'old.json'
            source.write_text(json.dumps(original))
            dest = root / 'config.json'
            target = 30000000000
            candidate = dict(original, planned_iterations=target, buckets='actual-path', snapshot_every=520833200,
                             schedule=dict(original['schedule'], discount_interval=25000000, lcfr_until=1071428571,
                                           prune_after=517241379, avg_after=2083332800))
            def init(command, check):
                self.assertEqual(command[1], 'init-mixed-v7')
                self.assertEqual(command[3:], ['actual-path', '11', str(target), '112', '1200.0'])
                Path(command[2]).write_text(json.dumps(candidate))
            with patch.object(mod.subprocess, 'run', side_effect=init):
                got = mod.emit_config(source, dest, mod.digest(source), target, 'trainer', 'actual-path')
                self.assertEqual(got, mod.digest(dest))
                self.assertEqual(json.loads(dest.read_text()), dict(candidate, buckets='legacy-path'))
                self.assertEqual(json.loads(source.read_text()), original)
                dest.unlink()
                candidate['bucket_hashes'] = ['different']
                with self.assertRaisesRegex(RuntimeError, 'non-schedule'):
                    mod.emit_config(source, dest, mod.digest(source), target, 'trainer', 'actual-path')
                self.assertFalse(dest.exists())

    def test_only_full_host_can_probe_both_pools(self):
        self.assertEqual(mod.settings({}, Path('t'), 224, 8, adaptive=True)['ZOOM8_AUTO_SOCKET'], '1')
        self.assertEqual(mod.settings({}, Path('t'), 224, 8)['ZOOM8_AUTO_SOCKET'], '0')
        for v in ('0', 1, None):
            with self.assertRaises(ValueError):
                mod.settings({}, Path('t'), 224, 8, adaptive=v)
        for n in (112, 168):
            with self.assertRaises(ValueError):
                mod.settings({}, Path('t'), n, 8, adaptive=True)

    def test_request_grouping_is_opt_in_and_requires_fast_claims(self):
        run = Path('t')
        inherited = {'ZOOM8_COMBINE_CLAIMS': '1', 'ZOOM8_AUTO_SOCKET': '1'}
        env = mod.settings(inherited, run, 224, 8)
        self.assertEqual((env['ZOOM8_COMBINE_CLAIMS'], env['ZOOM8_AUTO_SOCKET']), ('0', '0'))
        env = mod.settings({}, run, 224, 8, parallel=True, combine=True)
        self.assertEqual(env['ZOOM8_COMBINE_CLAIMS'], '1')
        with self.assertRaises(ValueError):
            mod.settings({}, run, 224, 8, combine=True)
        with self.assertRaises(ValueError):
            mod.settings({}, run, 224, 8, parallel=True, combine='1')

    def test_cpu_sets(self):
        for count in (112, 168, 224):
            ids = mod.cpu_ids(count)
            self.assertEqual(len(ids), count)
            self.assertEqual(len(set(ids)), count)
            self.assertEqual(set(i % 112 for i in ids), set(range(112)))
            self.assertEqual({sum(i % 112 // 14 == n for i in ids) for n in range(8)}, {count // 8})
        self.assertEqual(set(mod.cpu_ids(224)), set(range(224)))
        for n in (0, 113, 225):
            with self.assertRaises(ValueError):
                mod.cpu_ids(n)

    def test_measured_socket_zero_placement_uses_both_siblings(self):
        ids = mod.cpu_ids(112, single_socket=True)
        self.assertEqual(ids, list(range(56)) + list(range(112, 168)))
        self.assertEqual(mod.cpu_ids(112), list(range(112)))
        for other in (56, 168, 224):
            with self.assertRaises(ValueError):
                mod.cpu_ids(other, single_socket=True)
        with self.assertRaises(ValueError):
            mod.cpu_ids(112, single_socket='false')

    def test_environment_is_consistent_and_preserves_guards(self):
        with tempfile.TemporaryDirectory() as path:
            run = Path(path)
            baseline = dict(ZOOM8_THREADS='112', RAYON_NUM_THREADS='112',
                            ZOOM8_STOP_FILE='old/stop.request', ZOOM8_NUMA_INTERLEAVE='1',
                            ZOOM8_INDEX_GUARD_PCT='65', ZOOM8_STORE_GB='1200')
            for workers in (112, 168, 224):
                env = mod.settings(baseline, run, workers, 8)
                for key in ('ZOOM8_THREADS', 'RAYON_NUM_THREADS'):
                    self.assertEqual(env[key], str(workers))
                self.assertEqual(env['ZOOM8_PRETOUCH_THREADS'], '8')
                self.assertEqual(env['ZOOM8_STOP_FILE'], str(run / 'stop.request'))
                for key in ('ZOOM8_NUMA_INTERLEAVE', 'ZOOM8_INDEX_GUARD_PCT', 'ZOOM8_STORE_GB'):
                    self.assertEqual(env[key], baseline[key])
            self.assertEqual(baseline['ZOOM8_THREADS'], '112')
            for threads in (-1, 33):
                with self.assertRaises(ValueError):
                    mod.settings(baseline, run, 224, threads)

    def test_throughput_switches_follow_the_selected_release(self):
        env = mod.settings({}, Path('scratch'), 112, 8, parallel=True)
        self.assertEqual(env['ZOOM8_FAST_CLAIMS'], '1')
        self.assertEqual(mod.settings({}, Path('scratch'), 112, 8)['ZOOM8_FAST_CLAIMS'], '0')

    def test_ledger_selection_is_explicit_and_independent_of_the_input_environment(self):
        run = Path('x')
        normal = mod.settings({'ZOOM8_PARALLEL_LEDGER': '1'}, run, 224, 8, parallel=True)
        self.assertEqual(normal['ZOOM8_PARALLEL_LEDGER'], '0')
        self.assertEqual(mod.settings({}, run, 224, 8, parallel=True, ledger=True)['ZOOM8_PARALLEL_LEDGER'], '1')
        with self.assertRaises(ValueError):
            mod.settings({}, run, 224, 8, parallel=True, ledger="false")

    def test_online_profile_owns_runtime_geometry_and_requires_native_support(self):
        from auto_capacity import GEOMETRY
        old = dict(zip(GEOMETRY, ['3', '4', '8']))
        old.update(ZOOM8_ONLINE_GROWTH='1', ZOOM8_INDEX_GUARD_PCT='65')
        fixed = mod.settings(old, Path('x'), 112, 8)
        self.assertEqual(fixed['ZOOM8_ONLINE_GROWTH'], '0')
        self.assertEqual([fixed[k] for k in GEOMETRY], ['3', '4', '8'])
        online = mod.settings(old, Path('x'), 112, 8, online_growth=True)
        self.assertEqual(online['ZOOM8_ONLINE_GROWTH'], '1')
        self.assertTrue(all(k not in online for k in GEOMETRY))
        self.assertEqual(online['ZOOM8_INDEX_GUARD_PCT'], '65')
        with self.assertRaises(ValueError):
            mod.settings({}, Path('x'), 112, 8, online_growth='false')
        features = {'v7_supervised_growth': True}
        mod.check_capabilities(features, False)
        with self.assertRaisesRegex(RuntimeError, 'online'):
            mod.check_capabilities(features, True)
        mod.check_capabilities(dict(features, v7_online_growth=True), True)

    def test_sealed_generations_require_explicit_compatible_profile(self):
        old = {'ZOOM8_SEALED_GENERATIONS': '1'}
        self.assertEqual(mod.settings(old, Path('x'), 112, 8)['ZOOM8_SEALED_GENERATIONS'], '0')
        with self.assertRaises(ValueError):
            mod.settings({}, Path('x'), 112, 8, sealed_generations=True)
        settings = mod.settings({}, Path('x'), 224, 8, online_growth=True, sealed_generations=True)
        self.assertEqual(settings['ZOOM8_SEALED_GENERATIONS'], '1')
        features = dict(v7_supervised_growth=True, v7_online_growth=True)
        with self.assertRaisesRegex(RuntimeError, 'sealed'):
            mod.check_capabilities(features, True, True)
        mod.check_capabilities(dict(features, v7_sealed_generations=True), True, True)

    def test_guarded_stage_preparation_is_explicit_and_capability_checked(self):
        old = {'ZOOM8_STAGE_PREP_WORKERS': '8', 'ZOOM8_STAGE_PREP_MODE': 'sync'}
        self.assertEqual(mod.settings(old, Path('x'), 112, 8)['ZOOM8_STAGE_PREP_WORKERS'], '0')
        for n in (1, 4, 8):
            cfg = mod.settings(old, Path('x'), 112, 8, online_growth=True, sealed_generations=True,
                               stage_prep_workers=n, stage_prep_mode='overlap')
            self.assertEqual((str(n), 'overlap'), (cfg['ZOOM8_STAGE_PREP_WORKERS'], cfg['ZOOM8_STAGE_PREP_MODE']))
        for n in (True, 2, 16, -1):
            with self.assertRaises(ValueError):
                mod.settings({}, Path('x'), 112, 8, online_growth=True, sealed_generations=True, stage_prep_workers=n)
        with self.assertRaises(ValueError):
            mod.settings({}, Path('x'), 112, 8, stage_prep_workers=4)
        features = dict(v7_supervised_growth=True, v7_online_growth=True, v7_sealed_generations=True)
        with self.assertRaisesRegex(RuntimeError, 'stage preparation'):
            mod.check_capabilities(features, True, True, 4)
        mod.check_capabilities(dict(features, v7_stage_prepare=True), True, True, 4)

    def test_existing_runs_never_reused_for_fresh_launch(self):
        with tempfile.TemporaryDirectory() as path:
            folder = Path(path)
            folder.joinpath('runs').mkdir()
            folder.joinpath('runs', 'old').mkdir()
            for name in ['old', '../old', 'other/run', '', '/tmp/bad', '.', '..']:
                with self.assertRaises(ValueError):
                    mod.fresh_path(folder, name)
            self.assertEqual(mod.fresh_path(folder, 'seed11-new'), folder / 'runs' / 'seed11-new')

    def test_resume_requires_original_target_config_and_committed_checkpoint(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            run = root/'runs'/'seed11'
            run.mkdir(parents=True)
            path = run/'config.json'
            path.write_text('{"planned_iterations":30}')
            receipt = root/'receipt.json'
            original = dict(name='seed11', target=30, config_sha256=mod.digest(path))
            receipt.write_text(json.dumps(original))
            with self.assertRaisesRegex(ValueError, 'committed checkpoint'):
                mod.resume_path(root,'seed11',receipt,30)
            (run/'checkpoint-10').mkdir()
            (run/'checkpoint-10'/'complete.json').touch()
            self.assertEqual(mod.resume_path(root,'seed11',receipt,30), (run,original))
            for name,target in [('seed11',31),('../seed11',30)]:
                with self.assertRaises(ValueError):
                    mod.resume_path(root,name,receipt,target)
            path.write_text('{"planned_iterations":30, "seed":22}')
            with self.assertRaisesRegex(ValueError, 'identity mismatch'):
                mod.resume_path(root,'seed11',receipt,30)


if __name__ == '__main__':
    unittest.main()
