import mmap
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from unittest.mock import patch

from fast_disk_store import Storage


def rows():
    for key in [0, 2**64 - 1, 2**63, *range(1, 193)]:
        yield key, 2, True, (-2**31, 11, 1000, 2**31 - 1)


class DiskSnapshots(unittest.TestCase):
    def test_twenty_workers_repeated_updates_eviction_and_reopen(self):
        with tempfile.TemporaryDirectory() as directory:
            store = Storage(directory, 3, shards=2)
            store.initialize(rows())
            gate = Barrier(20)
            def worker(i):
                gate.wait()
                for _ in range(10):
                    for key in (0, 2**64 - 1, i + 1):
                        store.update(key, 1, 1)
                        store.update(key, 3, 10**10)
            with ThreadPoolExecutor(20) as pool:
                list(pool.map(worker, range(20)))
            self.assertEqual(store.read(0)[2], (-2**31, 211, 1000, 2**31 - 1))
            self.assertEqual(store.cache_stats()["updates"], 1200)
            self.assertLessEqual(store.cache_stats()["resident_rows"], 3)
            self.assertGreater(store.cache_stats()["dirty_evictions"], 0)
            store.checkpoint()
            store.update(2**63, 1, -998761)
            store.close()
            store = Storage(directory, 0, shards=2)
            actual = dict((k, (n,a,v)) for k,n,a,v in store.iter_rows())
            self.assertEqual(len(actual), 195)
            self.assertEqual(actual[2**63][2][1], 11 - 998761)
            self.assertEqual(actual[13][2][1], 21)
            self.assertEqual(actual[2**64 - 1][2][1], 211)
            with self.assertRaises(KeyError):
                store.update(9999, 0, 1)
            with self.assertRaises(IndexError):
                store.update(1, -1, 1)
            store.close()

    def test_killed_process_stale_epoch_never_becomes_committed(self):
        with tempfile.TemporaryDirectory() as d:
            s = Storage(d, 0, shards=2)
            s.initialize(rows())
            s.close()
            for value in (1024, 200003):
                script = ("import os,sys; from fast_disk_store import Storage; "
                          "s=Storage(sys.argv[1],0,shards=2); "
                          f"[s.update(k,1,{value}) for k in (0,17,21)]; "
                          # Persist BOTH uncommitted bank copies before the kill.
                          "[p.sync(s.epoch) for p in s.parts]; "
                          "os._exit(27)")
                code = subprocess.run([sys.executable,"-c",script,d],cwd=Path(__file__).parent)
                self.assertEqual(code.returncode, 27)
                s = Storage(d, 0, shards=2)
                self.assertEqual(s.read(17)[2][1], 11)
                s.update(0, 2, 1)
                s.checkpoint()
                s.close()
            s = Storage(d, 1, shards=2)
            self.assertEqual(s.read(0)[2],(-2**31,11,1002,2**31 - 1))
            self.assertEqual(s.read(21)[2][1],11)
            s.close()

    def test_failed_import_can_retry_and_mixed_formats_refused(self):
        with tempfile.TemporaryDirectory() as d:
            s = Storage(d,1,shards=3)
            with self.assertRaises(ValueError):
                s.initialize([(1,1,True,(0,20)),(1,1,False,(3,))])
            self.assertEqual(list(s.iter_rows()), [])
            s.initialize([(2**64 - 1,8,True,tuple(range(16)))])
            with self.assertRaises(OSError):
                Storage(d,1,shards=3)
            s.close()
            with self.assertRaises(ValueError):
                Storage(d,1,shards=2)

    def test_exit_during_cross_shard_flush_and_after_publication(self):
        with tempfile.TemporaryDirectory() as d:
            s = Storage(d,8,shards=2)
            s.initialize((k,1,False,(1,)) for k in range(8))
            s.close()
            for stop,code,expected in [
                ("s.parts[1].sync=lambda epoch: os._exit(28); s.checkpoint()",28,1),
                ("s.checkpoint(); os._exit(29)",29,18001),
            ]:
                script = ("import os,sys; from fast_disk_store import Storage; "
                          "s=Storage(sys.argv[1],8,shards=2); "
                          "[s.update(k,0,18000) for k in range(8)]; " + stop)
                run = subprocess.run([sys.executable,"-c",script,d],cwd=Path(__file__).parent)
                self.assertEqual(run.returncode,code)
                s = Storage(d,0,shards=2)
                self.assertEqual(dict((k,v[0]) for k,_,_,v in s.iter_rows()),
                                 dict.fromkeys(range(8),expected))
                s.close()

    def test_padded_records_at_window_boundary_dirty_eviction_and_commit(self):
        # Keep the mapping offset legal on Windows, while exercising several
        # truly distinct views without processing millions of test rows.
        size = mmap.ALLOCATIONGRANULARITY
        width = 8 + 1 + 16 * 4
        rows_per_view = size // width
        count = 3 * rows_per_view + 2
        keys = [0,rows_per_view - 1,2 * rows_per_view,rows_per_view + 1,
                3 * rows_per_view,rows_per_view,2 * rows_per_view - 1,count-1]
        expected = {key: 0 for key in keys}
        with tempfile.TemporaryDirectory() as d, patch("fast_disk_store._WINDOW",size):
            s = Storage(d,0,shards=1)
            s.initialize((k,8,True,(0,)*16) for k in range(count))
            self.assertEqual(s.parts[0].slot(rows_per_view),size)
            self.assertEqual(s.parts[0].slot(2 * rows_per_view),2 * size)
            for turn in range(3):
                for j,key in enumerate(keys):
                    change = (-1 if j % 2 else 1) * (1 << (7 * (1 + turn)))
                    s.update(key,15,change)
                    expected[key] += change
                    self.assertEqual(s.read(key)[2][15],expected[key])
                s.checkpoint()
            s.close()
            s = Storage(d,1,shards=1)
            self.assertTrue(all(n == 8 and avg and v[:15] == (0,)*15
                                and v[15] == expected.get(k,0)
                                for k,n,avg,v in s.iter_rows()))
            s.close()


if __name__ == "__main__":
    unittest.main()
