from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
import unittest

from growing_store import GrowingStore


class GrowingRows(unittest.TestCase):
    def test_twenty_workers_see_updates_before_first_disk_write(self):
        with tempfile.TemporaryDirectory() as root:
            store = GrowingStore(root, cache_rows=2, shards=3, batch_rows=32)
            barrier = Barrier(20, timeout=15)
            def work(i):
                barrier.wait()
                created, values = store.visit(2**64 - 1, 2, True, 3, 1)
                barrier.wait()
                snapshot = store.read(2**64 - 1)
                barrier.wait()
                result = store.visit(2**64 - 1, 2, True, 3, 1)[1][3]
                return created, values[3], snapshot, result
            with ThreadPoolExecutor(20) as pool:
                completed = list(pool.map(work, range(20)))
            self.assertEqual(sum(x[0] for x in completed), 1)
            self.assertEqual(sorted(x[1] for x in completed), list(range(1, 21)))
            self.assertTrue(all(x[2] == (2, True, (0, 0, 0, 20)) for x in completed))
            self.assertEqual(sorted(x[3] for x in completed), list(range(21, 41)))
            self.assertEqual(store.stats()["batch_writes"], 0)
            self.assertEqual(list(store.iter_rows()), [(2**64 - 1, 2, True, (0, 0, 0, 40))])
            store.close()
            reopened = GrowingStore(root, shards=3, cache_rows=0)
            self.assertEqual(reopened.visit(2**64 - 1, 2, True), (False, (0, 0, 0, 40)))
            reopened.close()

    def test_hot_pending_limits_and_recover_all_records(self):
        for batch in (1, 8):
            with self.subTest(batch=batch), tempfile.TemporaryDirectory() as root:
                store = GrowingStore(root, cache_rows=4, shards=2, batch_rows=batch)
                expected = {}
                for index in range(501):
                    key = index * 7 if index % 3 else index % 17
                    expected[key] = min(2**31 - 1, expected.get(key, 0) + 2**27)
                    store.visit(key, 1, False, 0, 2**27)
                with self.assertRaises(ValueError):
                    store.visit(0, 2, False)
                with self.assertRaises(IndexError):
                    store.visit(99999, 2, False, -1, 3)
                with self.assertRaises(KeyError):
                    store.read(99999)
                for _ in range(3):
                    self.assertEqual({k: v[0] for k, _, _, v in store.iter_rows()}, expected)
                    store.checkpoint()
                stats = store.stats()
                self.assertLessEqual(stats["max_pending_rows_sum"], 2 * batch)
                self.assertLessEqual(stats["peak_hot_rows_sum"], 4)
                store.close()
                store = GrowingStore(root, cache_rows=2, shards=2, batch_rows=batch)
                self.assertEqual({k: v[0] for k, _, _, v in store.iter_rows()}, expected)
                with self.assertRaises(OSError):
                    GrowingStore(root, shards=2)
                self.assertEqual(store.visit(0, 1, False, 0, -(1 << 50))[1], (-2**31,))
                store.close()

    def test_retry_after_rejected_flush_preserves_every_row_exactly_once(self):
        with tempfile.TemporaryDirectory() as root:
            store = GrowingStore(root, shards=1, batch_rows=3, cache_rows=0)
            store.visit(1, 1, False, 0, 1)
            store.visit(2, 1, False, 0, 2)
            store._db.execute(
                "CREATE TEMP TRIGGER reject BEFORE INSERT ON records WHEN new.k=3 "
                "BEGIN SELECT RAISE(ABORT, 'simulated write error'); END")
            with self.assertRaises(sqlite3.IntegrityError):
                store.visit(3, 1, False, 0, 3)
            self.assertEqual(store.read(2)[2], (2,))
            with self.assertRaises(KeyError):
                store.read(3)
            store._db.execute("DROP TRIGGER reject")
            self.assertEqual(store.visit(3, 1, False, 0, 3), (True, (3,)))
            store.close()
            store = GrowingStore(root, shards=1)
            self.assertEqual(sorted((k, v[0]) for k, _, _, v in store.iter_rows()), [(1,1),(2,2),(3,3)])
            store.close()

    def test_hard_exit_pending_written_and_committed(self):
        for phase in ("before", "during", "after"):
            with self.subTest(phase=phase), tempfile.TemporaryDirectory() as root:
                store = GrowingStore(root, shards=4, batch_rows=3)
                for key in range(40):
                    store.visit(key, 1, False, 0, 1)
                store.close()
                script = """
import os, sys
from growing_store import GrowingStore
s = GrowingStore(sys.argv[1], shards=4, batch_rows=3, cache_rows=0)
for k in range(103):
    s.visit(k, 1, False, 0, 2)
if sys.argv[2] == "during":
    def interrupt(sql):
        if sql == "COMMIT":
            os._exit(19)
    s._db.set_trace_callback(interrupt)
if sys.argv[2] != "before":
    s.checkpoint()
os._exit(19)
"""
                run = subprocess.run([sys.executable, "-B", "-c", script, root, phase], cwd=Path(__file__).parent)
                self.assertEqual(run.returncode, 19)
                reopened = GrowingStore(root, shards=4)
                expected = ({k: 1 for k in range(40)} if phase != "after" else
                            {k: 3 if k < 40 else 2 for k in range(103)})
                self.assertEqual({k:v[0] for k, _, _, v in reopened.iter_rows()}, expected)
                for key, value in expected.items():
                    self.assertEqual(reopened.read(key), (1, False, (value,)))
                reopened.close()

    def test_sqlite_forced_full_rollback_requires_reopen_and_discards_unpublished_rows(self):
        with tempfile.TemporaryDirectory() as root:
            store = GrowingStore(root, shards=2, batch_rows=1)
            store.visit(7, 1, False, 0, 19)
            store.checkpoint()
            store.visit(7, 1, False, 0, 7)
            store.visit(8, 1, False, 0, 8)
            store._db.execute(
                "CREATE TEMP TRIGGER abort_txn BEFORE INSERT ON records WHEN new.k=9 "
                "BEGIN SELECT RAISE(ROLLBACK, 'simulated automatic rollback'); END")
            with self.assertRaises(sqlite3.IntegrityError):
                store.visit(9, 1, False, 0, 3)
            with self.assertRaises(RuntimeError):
                store.read(7)
            store.close()
            reopened = GrowingStore(root, shards=2, batch_rows=1)
            self.assertEqual(list(reopened.iter_rows()), [(7, 1, False, (19,))])
            reopened.close()

    def test_saturated_filter_keeps_new_existing_and_missing_keys_distinct(self):
        with tempfile.TemporaryDirectory() as root:
            store = GrowingStore(root, shards=2, batch_rows=3, cache_rows=0)
            for part in store._parts:
                part.bits[:] = bytes([255]) * len(part.bits)
            for key in range(231):
                self.assertEqual(store.visit(key, 1, False, 0, 7), (True, (7,)))
            store.close()
            reopened = GrowingStore(root, shards=2, batch_rows=4, cache_rows=1)
            for key in range(231):
                self.assertEqual(reopened.visit(key, 1, False, 0, -3), (False, (4,)))
            self.assertEqual(reopened.visit(232, 1, False), (True, (0,)))
            with self.assertRaises(KeyError):
                reopened.read(233)
            self.assertEqual(reopened.stats()["filter_negatives"], 0)
            reopened.close()


if __name__ == "__main__":
    unittest.main()
