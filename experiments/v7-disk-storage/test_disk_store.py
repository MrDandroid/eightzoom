import os
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

from disk_store import Storage


class ExactDiskRows(unittest.TestCase):
    def test_hot_cold_shared_key_and_reopen(self):
        keys = [0, 1, 2**63, 2**64-1, 3, 4]
        with tempfile.TemporaryDirectory() as d:
            store = Storage(d, 2, shards=2)
            store.initialize((k, 2, True, [-2**31, 11, 1000, 2**31-1]) for k in keys)
            start = Barrier(20)
            def work(t):
                start.wait()
                for _ in range(30):
                    for k in keys:
                        store.update(k, 1, 1)
                    store.update(keys[t%len(keys)], 3, 200)
            with ThreadPoolExecutor(20) as pool:
                list(pool.map(work, range(20)))
            self.assertGreater(store.cache_stats()["dirty_evictions"], 0)
            self.assertEqual(store.cache_stats()["updates"], 4200)
            store.checkpoint()
            store.close()
            recovered = Storage(d, 1, shards=2)
            want = (2, True, (-2**31, 611, 1000, 2**31-1))
            self.assertEqual({r[0]:r[1:] for r in recovered.iter_rows()}, dict.fromkeys(keys, want))
            recovered.update(0, 0, -500)
            self.assertEqual(recovered.read(0), want)
            with self.assertRaises(KeyError):
                recovered.update(88, 0, 1)
            with self.assertRaises(IndexError):
                recovered.update(0, -1, 1)
            recovered.close()

    def test_forced_exit_preserves_last_coordinated_checkpoint(self):
        with tempfile.TemporaryDirectory() as d:
            s = Storage(d, 2, shards=2)
            s.initialize((k, 1, False, (0,)) for k in range(200))
            s.update(3, 0, -1441)
            s.checkpoint()
            s.close()
            child = (
                "import os,sys; from disk_store import Storage; "
                "s=Storage(sys.argv[1],2,shards=2); "
                "[s.update(i,0,13) for i in range(200)]; "
                # Make pending SQLite pages durable in one shard only, before global publication.
                "s._parts[0].db.commit(); os._exit(17)"
            )
            run = subprocess.run([sys.executable, "-c", child, d], cwd=os.path.dirname(__file__))
            self.assertEqual(run.returncode, 17)
            s = Storage(d, 1, shards=2)
            self.assertEqual(sorted((k, c[0]) for k,n,a,c in s.iter_rows()),
                             [(k, -1441 if k == 3 else 0) for k in range(200)])
            s.close()

    def test_no_mutation_on_invalid_rows_or_duplicate(self):
        with tempfile.TemporaryDirectory() as d:
            s = Storage(d, 2, shards=2)
            for rows in [[(1, 1, False, ())], [(1, 1, False, (2**31,))],
                         [(1, 1, False, (0,)), (1, 1, False, (7,))]]:
                with self.assertRaises((ValueError, OverflowError)):
                    s.initialize(rows)
                self.assertEqual(list(s.iter_rows()), [])
            s.initialize([(1,1,False,(0,))])
            s.close()
            with self.assertRaises(ValueError):
                Storage(d, 8, shards=3)

    def test_interrupted_merge_replays_whole_published_checkpoint(self):
        with tempfile.TemporaryDirectory() as d:
            s = Storage(d, 0, shards=2)
            s.initialize((k, 1, False, (0,)) for k in range(200))
            s.close()
            child = (
                "import os,sys; from disk_store import Storage; "
                "s=Storage(sys.argv[1],0,shards=2); "
                "[s.update(i,0,40001) for i in range(200)]; "
                # Kill in shard 1 after global publication + completed merge of shard 0.
                "s._parts[1].finish=lambda published:os._exit(18); s.checkpoint()"
            )
            run = subprocess.run([sys.executable, "-c", child, d], cwd=os.path.dirname(__file__))
            self.assertEqual(run.returncode, 18)
            s = Storage(d, 0, shards=2)
            self.assertEqual(sorted((k,c[0]) for k,_,_,c in s.iter_rows()),
                             [(k,40001) for k in range(200)])
            with self.assertRaises(OSError):
                Storage(d, 0, shards=2)
            s.update(0, 0, -(1<<40))
            self.assertEqual(s.read(0), (1,False,(-2**31,)))
            s.close()


if __name__ == "__main__":
    unittest.main()
