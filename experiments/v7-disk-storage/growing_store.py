"""Growing V7 storage experiment. Threads share the latest row before it reaches disk.

A single SQLite transaction spans all memory shards, including the on-disk
existence filters. A process exit discards all writes since the last checkpoint.
The SQL page cache, hot rows, pending rows and filters all have explicit bounds.
"""
import sqlite3
import threading
from collections import OrderedDict
from contextlib import ExitStack, contextmanager
from functools import lru_cache
from pathlib import Path

from disk_store import MAX_I32, MIN_I32, _take_process_lock, decode, encode, partition, signed_key


_FILTER_BYTES = 1 << 16
_FILTER_MASK = _FILTER_BYTES * 8 - 1
_U64 = (1 << 64) - 1
_MISSING = object()


def _positions(key):
    # Three disjoint bit ranges of a mixed unsigned key select filter bits.
    v = (key ^ (key >> 30)) * 0xbf58476d1ce4e5b9 & _U64
    v = (v ^ (v >> 27)) * 0x94d049bb133111eb & _U64
    v ^= v >> 31
    return (v & _FILTER_MASK, (v >> 19) & _FILTER_MASK, (v >> 38) & _FILTER_MASK)


@lru_cache(maxsize=64)
def _upsert(size):
    placeholders = ",".join(["(?,?)"] * size)
    return ("INSERT INTO records(k,v) VALUES " + placeholders +
            " ON CONFLICT(k) DO UPDATE SET v=excluded.v")


class _Shard:
    def __init__(self, capacity, bits):
        self.lock = threading.Lock()
        self.capacity = capacity
        self.bits = bytearray(bits)
        self.filter_changed = False
        self.hot = OrderedDict()
        self.pending = {}
        self.visits = self.created = self.updates = self.hot_hits = self.pending_hits = 0
        self.sql_lookups = self.filter_negatives = self.false_positive_lookups = 0
        self.batch_writes = self.rows_written = self.peak_pending = self.peak_hot = 0

    def admit(self, key, row):
        if not self.capacity:
            return
        self.hot[key] = row
        self.hot.move_to_end(key)
        if len(self.hot) > self.capacity:
            self.hot.popitem(last=False)
        self.peak_hot = max(self.peak_hot, len(self.hot))

    def remember_key(self, positions):
        for pos in positions:
            self.bits[pos >> 3] |= 1 << (pos & 7)
        self.filter_changed = True


class GrowingStore:
    def __init__(self, directory, cache_rows=16384, shards=20, batch_rows=256, sqlite_cache_kib=256):
        if cache_rows < 0 or min(shards, batch_rows, sqlite_cache_kib) < 1:
            raise ValueError("invalid growing-store limits")
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self._owner = _take_process_lock(self.directory / "owner.lock")
        self._db = None
        self._db_lock = threading.Lock()
        self._parts = []
        self._closed = self._broken = False
        self._batch = batch_rows
        self._checkpoints = 0
        try:
            path = self.directory / "growing.sqlite"
            if not path.exists() and any(p.name != "owner.lock" for p in self.directory.iterdir()):
                raise ValueError("unexpected files in growing-store destination")
            db = self._db = sqlite3.connect(path, isolation_level=None, check_same_thread=False)
            if batch_rows * 2 > db.getlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER):
                raise ValueError("requested batch exceeds SQLite parameter limit")
            db.execute("PRAGMA journal_mode=DELETE")
            db.execute("PRAGMA synchronous=FULL")
            db.execute("PRAGMA mmap_size=0")
            db.execute(f"PRAGMA cache_size=-{sqlite_cache_kib * shards}")
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if not version:
                if db.execute("SELECT COUNT(*) FROM sqlite_master").fetchone()[0]:
                    raise ValueError("unexpected schema in growing store")
                db.execute("BEGIN IMMEDIATE")
                db.execute("CREATE TABLE records(k INTEGER PRIMARY KEY, v BLOB NOT NULL)")
                db.execute("CREATE TABLE filters(shard INTEGER PRIMARY KEY, bits BLOB NOT NULL)")
                db.executemany("INSERT INTO filters VALUES(?,zeroblob(?))",
                               ((i, _FILTER_BYTES) for i in range(shards)))
                db.execute("PRAGMA user_version=1")
                db.commit()
            elif version != 1:
                raise ValueError("unknown growing-store version")
            for i, bits in db.execute("SELECT shard,bits FROM filters ORDER BY shard"):
                if i != len(self._parts) or len(bits) != _FILTER_BYTES:
                    raise ValueError("invalid growing-store filter")
                capacity = cache_rows // shards + (i < cache_rows % shards)
                self._parts.append(_Shard(capacity, bits))
            if len(self._parts) != shards:
                raise ValueError("shard count differs from existing store")
        except BaseException:
            self._release()
            raise

    def _release(self):
        try:
            if self._db:
                self._db.close()
        finally:
            self._owner.close()
            self._closed = True

    def _ready(self):
        if self._closed or self._broken:
            raise RuntimeError("closed store or aborted transaction; reopen the last checkpoint")

    @contextmanager
    def _quiesce(self):
        with ExitStack() as locks:
            for p in self._parts:
                locks.enter_context(p.lock)
            yield

    def _find(self, p, key, k):
        row = p.hot.get(k)
        if row is not None:
            p.hot_hits += 1
            return row, None
        row = p.pending.get(k)
        if row is not None:
            p.pending_hits += 1
            return row, None
        positions = _positions(key)
        for pos in positions:
            if not p.bits[pos >> 3] & (1 << (pos & 7)):
                p.filter_negatives += 1
                return None, positions
        p.sql_lookups += 1
        with self._db_lock:
            self._ready()
            found = self._db.execute("SELECT v FROM records WHERE k=?", (k,)).fetchone()
        if found:
            return decode(found[0]), None
        p.false_positive_lookups += 1
        return None, positions

    def _begin(self):
        if not self._db.in_transaction:
            self._db.execute("BEGIN IMMEDIATE")

    def _flush(self, p, extra=None):
        if not p.pending and extra is None:
            return
        items = list(p.pending.items())
        if extra is not None:
            items.append(extra)
        items.sort(key=lambda item: item[0])
        bindings = []
        for k, row in items:
            bindings.extend((k, encode(*row)))
        with self._db_lock:
            self._ready()
            self._begin()
            try:
                self._db.execute(_upsert(len(items)), bindings)
            except sqlite3.Error:
                # ABORT leaves earlier statements intact; a full transaction
                # rollback (e.g. SQLITE_IOERR) instead requires checkpoint recovery.
                if not self._db.in_transaction:
                    self._broken = True
                raise
        p.batch_writes += 1
        p.rows_written += len(items)
        p.pending.clear()

    def _stage(self, p, k, row):
        # A failed write never exposes a partially accepted visit. Previously
        # buffered rows stay published in memory and may be flushed again.
        if len(p.pending) + 1 == self._batch and k not in p.pending:
            self._flush(p, (k, row))
            p.peak_pending = max(p.peak_pending, self._batch)
        else:
            p.pending[k] = row
            p.peak_pending = max(p.peak_pending, len(p.pending))

    def visit(self, key, n, avg, cell=None, delta=0):
        k = signed_key(key)
        if not 1 <= n <= 8 or avg not in (False, True):
            raise ValueError("invalid V7 shape")
        width = n * (1 + int(avg))
        if cell is not None and not 0 <= cell < width:
            raise IndexError(cell)
        if not isinstance(delta, int) or (cell is None and delta != 0):
            raise ValueError("invalid integer counter update")
        p = self._parts[partition(key, len(self._parts))]
        with p.lock:
            self._ready()
            row, positions = self._find(p, key, k)
            created = row is None
            if created:
                row = n, bool(avg), (0,) * width
            elif row[:2] != (n, avg):
                raise ValueError("V7 action or average shape changed for existing key")
            changed = False
            if cell is not None:
                values = row[2]
                value = max(MIN_I32, min(MAX_I32, values[cell] + delta))
                if value != values[cell]:
                    row = n, bool(avg), values[:cell] + (value,) + values[cell+1:]
                    changed = True
            if created or changed:
                self._stage(p, k, row)
            if created:
                p.remember_key(positions)
                p.created += 1
            else:
                # First-touch traffic stays in the write batch and never evicts
                # a frequent row from the shared hot cache.
                p.admit(k, row)
            p.visits += 1
            p.updates += cell is not None
            return created, row[2]

    def read(self, key):
        k = signed_key(key)
        p = self._parts[partition(key, len(self._parts))]
        with p.lock:
            self._ready()
            row, _ = self._find(p, key, k)
            if row is None:
                raise KeyError(key)
            p.admit(k, row)
            return row

    def _checkpoint(self):
        for p in self._parts:
            self._flush(p)
        if not self._db.in_transaction:
            return
        try:
            self._db.executemany("UPDATE filters SET bits=? WHERE shard=?",
                                 ((p.bits, i) for i, p in enumerate(self._parts) if p.filter_changed))
            self._db.commit()
        except sqlite3.Error:
            if not self._db.in_transaction:
                self._broken = True
            raise
        for p in self._parts:
            p.filter_changed = False
        self._checkpoints += 1

    def checkpoint(self):
        with self._quiesce():
            self._ready()
            self._checkpoint()

    def close(self):
        with self._quiesce():
            if not self._closed:
                if self._broken:
                    self._release()
                    return
                self._checkpoint()
                self._release()

    def iter_rows(self):
        with self._quiesce():
            self._ready()
            waiting = {k:row for p in self._parts for k, row in p.pending.items()}
            for k, data in self._db.execute("SELECT k,v FROM records"):
                row = waiting.pop(k, _MISSING)
                yield (k & _U64, *(decode(data) if row is _MISSING else row))
            for k, row in waiting.items():
                yield (k & _U64, *row)

    def stats(self):
        with self._quiesce():
            self._ready()
            fields = ("visits", "created", "updates", "hot_hits", "pending_hits", "sql_lookups",
                      "filter_negatives", "false_positive_lookups", "batch_writes", "rows_written")
            stats = {field: sum(getattr(p, field) for p in self._parts) for field in fields}
            stats.update(max_pending_rows_sum=sum(p.peak_pending for p in self._parts),
                         peak_hot_rows_sum=sum(p.peak_hot for p in self._parts),
                         current_pending_rows=sum(len(p.pending) for p in self._parts),
                         current_hot_rows=sum(len(p.hot) for p in self._parts),
                         filter_bytes=_FILTER_BYTES * len(self._parts),
                         checkpoints=self._checkpoints)
            return stats
