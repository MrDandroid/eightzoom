"""Safety policy regression tests; no pressure or large-file workload."""
import unittest
import os
from pathlib import Path
import tempfile
import sys
import json
try:
    from . import guard
except ImportError:
    import guard
try:
    from .guard import StopPolicy, tree_sizes
except ImportError:
    from guard import StopPolicy, tree_sizes


class GuardPolicyTests(unittest.TestCase):
    def setUp(self):
        self.policy = StopPolicy(deadline=1000, job_deadline=900, pagefile_start=10)

    def sample(self, **overrides):
        sample = dict(now=1, available_ram=8 * 1024**3, child_rss=1,
                      disk_free=600_000_000_000, allocated=0,
                      pages_output=5000, page_writes=40, pagefile_usage=10.5,
                      sample_gap=1, counters_ok=True)
        sample.update(overrides)
        return self.policy.check(**sample)

    def test_global_paging_requires_five_consecutive_samples(self):
        for _ in range(4):
            self.assertIsNone(self.sample())
        self.assertEqual(self.sample(), 'severe_global_paging_proxy')

    def test_paging_streak_resets_and_threshold_is_strict(self):
        for _ in range(4):
            self.sample()
        self.assertIsNone(self.sample(pages_output=4096))
        for _ in range(4):
            self.assertIsNone(self.sample())
        self.assertEqual(self.sample(), 'severe_global_paging_proxy')

    def test_all_three_paging_conditions_required(self):
        for values in [dict(page_writes=32), dict(pagefile_usage=10.49)]:
            for _ in range(8):
                self.assertIsNone(self.sample(**values))

    def test_memory_boundaries(self):
        self.assertIsNone(self.sample(available_ram=4 * 1024**3, pages_output=0))
        self.assertEqual(self.sample(available_ram=4 * 1024**3-1), 'available_ram_below_4gib')
        self.assertEqual(self.sample(child_rss=2 * 1024**3), 'child_rss_reached_2gib')

    def test_disk_and_deadline(self):
        for values, expected in [
            (dict(disk_free=499_999_999_999), 'e_free_below_500gb'),
            (dict(allocated=45_000_000_001), 'new_allocation_exceeds_45gb'),
            (dict(now=1000), 'session_deadline'),
            (dict(now=900), 'job_timeout'),
        ]:
            self.assertEqual(self.sample(**values), expected)

    def test_lag_requires_two_consecutive_samples_and_resets(self):
        self.assertIsNone(self.sample(sample_gap=2.01))
        self.assertIsNone(self.sample(sample_gap=2))
        self.assertIsNone(self.sample(sample_gap=2.01))
        self.assertEqual(self.sample(sample_gap=2.01), 'telemetry_lag_proxy')

    def test_missing_critical_counter_stops_without_fabricated_zero(self):
        self.assertEqual(self.sample(counters_ok=False, pages_output=None), 'critical_counter_unavailable')


@unittest.skipUnless(os.name == 'nt', 'Windows file allocation metadata')
class AllocationTests(unittest.TestCase):
    def test_sparse_logical_extent_does_not_count_as_physical_allocation(self):
        import ctypes
        from ctypes import wintypes
        import msvcrt
        kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        kernel.DeviceIoControl.argtypes = [wintypes.HANDLE, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD,
                                          ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD), ctypes.c_void_p]
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as directory:
            path = Path(directory) / 'tiny-sparse.bin'
            with path.open('w+b') as stream:
                returned = wintypes.DWORD()
                self.assertTrue(kernel.DeviceIoControl(msvcrt.get_osfhandle(stream.fileno()), 0x900C4,
                                None, 0, None, 0, ctypes.byref(returned), None), ctypes.get_last_error())
                stream.truncate(16 * 1024**2)
            result = tree_sizes(directory)
            self.assertEqual(result['logical_bytes'], 16_777_216)
            # The C runtime can allocate one final sparse compression unit when
            # extending the file. Either zero or that small real extent is valid.
            self.assertLess(result['allocated_bytes'], 1_000_000)

    def test_budget_counts_allocated_clusters_instead_of_plain_file_length(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as directory:
            path = Path(directory) / 'tiny-test.bin'
            path.write_bytes(b'x' * 8193)
            if path.stat().st_file_attributes & 0x800:
                self.skipTest('Fixture directory uses NTFS compression')
            result = tree_sizes(directory)
            self.assertEqual(result['logical_bytes'], 8193)
            self.assertGreater(result['allocated_bytes'], 8193)


@unittest.skipUnless(os.name == 'nt' and os.environ.get('SHARINGAN_GUARD_NATIVE_SMOKE') == '1',
                     'Opt-in tiny Windows subprocess smoke; no pressure workload')
class NativeWindowTests(unittest.TestCase):
    def test_short_job_has_disk_window_and_final_pdh_sample(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as directory:
            root = Path(directory)
            (root / 'session.json').write_text(json.dumps({'deadline_utc': '2026-11-24T07:20:13Z'}))
            result = guard.run_job('tiny-window', [sys.executable, '-c', 'print(42)'], root=root, data_dir=root, max_seconds=10)
            self.assertIsNone(result['stop_reason'], result)
            self.assertIsInstance(result.get('disk_io_before'), dict)
            self.assertIsInstance(result.get('disk_io_after'), dict)
            self.assertLess(result['disk_io_before_monotonic'], result['disk_io_after_monotonic'])
            self.assertIn('page_reads', result['pdh_final'])
            metrics = [json.loads(line) for line in (root / 'tiny-window.metrics.jsonl').read_text().splitlines()]
            self.assertEqual(metrics[-1]['event'], 'final')
            self.assertIn('disk_io_raw', metrics[-1])


if __name__ == '__main__':
    unittest.main()
