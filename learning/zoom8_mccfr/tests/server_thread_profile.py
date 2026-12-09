"""Operational checks for server_threads.py. Uses no models or server data."""
import importlib.util
from pathlib import Path
import tempfile
import unittest

spec = importlib.util.spec_from_file_location('server_threads', Path(__file__).resolve().parents[1] / 'server_threads.py')
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


class Profile(unittest.TestCase):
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

    def test_existing_runs_never_reused_for_fresh_launch(self):
        with tempfile.TemporaryDirectory() as path:
            folder = Path(path)
            folder.joinpath('runs').mkdir()
            folder.joinpath('runs', 'old').mkdir()
            for name in ['old', '../old', 'other/run', '', '/tmp/bad', '.', '..']:
                with self.assertRaises(ValueError):
                    mod.fresh_path(folder, name)
            self.assertEqual(mod.fresh_path(folder, 'seed11-new'), folder / 'runs' / 'seed11-new')


if __name__ == '__main__':
    unittest.main()
