"""Local storage-only pilot. The identifier is the unchanged V7 unsigned 64-bit key.

One owning process, concurrent worker threads. A checkpoint first makes every
shard's staging rows durable, then atomically publishes them through the
manifest. Recovery finishes an interrupted publish or discards unpublished rows.
"""
import os
import sqlite3
import struct
import threading
from collections import OrderedDict
from contextlib import ExitStack, contextmanager
from pathlib import Path


MIN_I32, MAX_I32 = -(1 << 31), (1 << 31) - 1
_FORMATS = {(count, width): struct.Struct("<" + str(count) + letter)
            for count in range(1, 17) for width, letter in enumerate(("b", "h", "i"))}
_STAGE = "INSERT OR REPLACE INTO stage(k,v) VALUES (?,?)"


def partition(key, shards):
    return (key ^ (key >> 32)) % shards


def signed_key(key):
    if not 0 <= key < 1 << 64:
        raise ValueError("key outside unsigned 64 bits")
    return key if key < 1 << 63 else key - (1 << 64)


def encode(n, avg, values):
    if not 1 <= n <= 8 or avg not in (False, True) or len(values) != n * (1 + int(avg)):
        raise ValueError("invalid row shape")
    lo, hi = min(values), max(values)
    if lo >= -128 and hi <= 127:
        code = 0
    elif lo >= -32768 and hi <= 32767:
        code = 1
    elif lo >= MIN_I32 and hi <= MAX_I32:
        code = 2
    else:
        raise ValueError("counter outside i32")
    return bytes([n | (int(avg) << 4) | (code << 5)]) + _FORMATS[len(values),code].pack(*values)


def decode(data):
    header = data[0]
    n, avg, code = header & 15, bool(header & 16), header >> 5
    if not 1 <= n <= 8 or code > 2:
        raise ValueError("invalid stored V7 shape")
    return n, avg, _FORMATS[n * (1 + int(avg)),code].unpack(data[1:])


class _CacheRow:
    __slots__ = ("n", "avg", "values", "dirty")

    def __init__(self, data):
        self.n, self.avg, values = decode(data)
        self.values = list(values)
        self.dirty = False

    def freeze(self):
        return encode(self.n, self.avg, self.values)


class _Part:
    def __init__(self, directory, index, capacity, sqlite_cache_kib):
        self.lock = threading.Lock()
        self.cache = OrderedDict()
        self.capacity = capacity
        self.staged = False
        self.changed = False
        self.hits = self.misses = self.evictions = self.dirty_evictions = self.updates = 0
        self.db = sqlite3.connect(directory / f"shard-{index:02d}.sqlite", check_same_thread=False)
        self.db.execute("PRAGMA page_size=4096")
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.execute("PRAGMA mmap_size=0")
        self.db.execute(f"PRAGMA cache_size=-{sqlite_cache_kib}")
        self.db.execute("CREATE TABLE IF NOT EXISTS live(k INTEGER PRIMARY KEY, v BLOB NOT NULL)")
        self.db.execute("CREATE TABLE IF NOT EXISTS stage(k INTEGER PRIMARY KEY, v BLOB NOT NULL)")
        self.db.commit()

    def get(self, key):
        row = self.cache.get(key)
        if row is not None:
            self.hits += 1
            self.cache.move_to_end(key)
            return row
        self.misses += 1
        if self.staged:
            record = self.db.execute(
                "SELECT COALESCE((SELECT v FROM stage WHERE k=?),(SELECT v FROM live WHERE k=?))",
                (key, key)).fetchone()
        else:
            record = self.db.execute("SELECT v FROM live WHERE k=?", (key,)).fetchone()
        if not record or record[0] is None:
            raise KeyError(key & ((1 << 64)-1))
        row = _CacheRow(record[0])
        if self.capacity and len(self.cache) >= self.capacity:
            old_key, old = self.cache.popitem(last=False)
            self.evictions += 1
            if old.dirty:
                self.write(old_key, old)
                self.dirty_evictions += 1
        if self.capacity:
            self.cache[key] = row
        return row

    def write(self, key, row):
        self.db.execute(_STAGE, (key, row.freeze()))
        self.staged = True

    def flush(self):
        self.db.executemany(_STAGE, ((k, row.freeze()) for k,row in self.cache.items() if row.dirty))
        self.db.commit()

    def finish(self, published):
        with self.db:
            if published:
                self.db.execute("INSERT OR REPLACE INTO live(k,v) SELECT k,v FROM stage")
            self.db.execute("DELETE FROM stage")
        for row in self.cache.values():
            row.dirty = False
        self.staged = self.changed = False


def _take_process_lock(path):
    handle = path.open("a+b")
    handle.seek(0)
    try:
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        handle.close()
        raise
    return handle


class Storage:
    def __init__(self, directory, cache_rows, shards=20, sqlite_cache_kib=1024):
        if shards < 1 or cache_rows < 0 or sqlite_cache_kib < 1:
            raise ValueError("invalid cache/shard settings")
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self._owner = _take_process_lock(self.directory / "owner.lock")
        self._parts = []
        self._manifest = None
        self.closed = False
        try:
            manifest_path = self.directory / "manifest.sqlite"
            fresh = not manifest_path.exists()
            if fresh and any(self.directory.glob("shard-*.sqlite")):
                raise ValueError("found shards without checkpoint manifest")
            self._manifest = sqlite3.connect(manifest_path, check_same_thread=False)
            self._manifest.execute("PRAGMA synchronous=FULL")
            if fresh:
                with self._manifest:
                    self._manifest.execute("CREATE TABLE state(version, shards, merging, initialized)")
                    self._manifest.execute("INSERT INTO state VALUES(1,?,0,0)", (shards,))
            version, count, merging, self.initialized = self._manifest.execute("SELECT * FROM state").fetchone()
            if (version,count) != (1,shards):
                raise ValueError("wrong format or shard count")
            for i in range(shards):
                if not fresh and not (self.directory / f"shard-{i:02d}.sqlite").is_file():
                    raise ValueError(f"missing shard {i}")
                self._parts.append(_Part(self.directory, i, cache_rows//shards + (i < cache_rows%shards),
                                         sqlite_cache_kib))
            if not fresh:
                for p in self._parts:
                    p.finish(bool(merging))
                if merging:
                    with self._manifest:
                        self._manifest.execute("UPDATE state SET merging=0")
        except BaseException:
            self._release()
            raise

    def _release(self):
        for p in self._parts:
            p.db.close()
        if self._manifest:
            self._manifest.close()
        self._owner.close()
        self.closed = True

    @contextmanager
    def _quiesce(self):
        with ExitStack() as locks:
            for p in self._parts:
                locks.enter_context(p.lock)
            if self.closed:
                raise RuntimeError("closed storage")
            yield

    def _publish(self, initializing=False):
        # Each shard has durable staged data before the single publication point.
        for p in self._parts:
            p.flush()
        with self._manifest:
            self._manifest.execute("UPDATE state SET merging=1, initialized=1")
        self.initialized = 1
        for p in self._parts:
            p.finish(True)
        with self._manifest:
            self._manifest.execute("UPDATE state SET merging=0")

    def initialize(self, rows):
        with self._quiesce():
            if self.initialized:
                raise ValueError("store already initialized")
            batch = [[] for _ in self._parts]
            statement = "INSERT INTO stage(k,v) VALUES(?,?)"
            try:
                for key,n,avg,counters in rows:
                    k = signed_key(key)
                    i = partition(key, len(self._parts))
                    batch[i].append((k, encode(n, avg, counters)))
                    if len(batch[i]) == 512:
                        self._parts[i].db.executemany(statement, batch[i])
                        batch[i].clear()
                for p, records in zip(self._parts, batch):
                    p.db.executemany(statement, records)
            except BaseException as e:
                for p in self._parts:
                    p.db.rollback()
                if isinstance(e, sqlite3.IntegrityError):
                    raise ValueError("duplicate V7 key") from e
                raise
            self._publish(initializing=True)

    def update(self, key, cell, delta):
        k = signed_key(key)
        p = self._parts[partition(key, len(self._parts))]
        with p.lock:
            if self.closed:
                raise RuntimeError("closed storage")
            row = p.get(k)
            if not 0 <= cell < len(row.values):
                raise IndexError(cell)
            row.values[cell] = min(MAX_I32, max(MIN_I32, row.values[cell] + delta))
            row.dirty = True
            p.changed = True
            p.updates += 1
            if not p.capacity:
                p.write(k, row)

    def read(self, key):
        k = signed_key(key)
        p = self._parts[partition(key, len(self._parts))]
        with p.lock:
            if self.closed:
                raise RuntimeError("closed storage")
            row = p.get(k)
            return row.n, row.avg, tuple(row.values)

    def iter_rows(self):
        # Freeze writes while scanning, including pending hot and evicted rows.
        with self._quiesce():
            for p in self._parts:
                sql = ("SELECT live.k, COALESCE(stage.v,live.v) FROM live "
                       "LEFT JOIN stage ON live.k=stage.k") if p.staged else "SELECT k,v FROM live"
                for k,v in p.db.execute(sql):
                    hot = p.cache.get(k)
                    values = (hot.n, hot.avg, tuple(hot.values)) if hot else decode(v)
                    yield (k & ((1 << 64)-1), *values)

    def cache_stats(self):
        with self._quiesce():
            stats = {name:sum(getattr(p,name) for p in self._parts)
                     for name in ("hits","misses","evictions","dirty_evictions","updates","capacity")}
            stats["resident_rows"] = sum(len(p.cache) for p in self._parts)
            return stats

    def checkpoint(self):
        with self._quiesce():
            if any(p.changed for p in self._parts):
                self._publish()

    def close(self):
        if self.closed:
            return
        with self._quiesce():
            if any(p.changed for p in self._parts):
                self._publish()
            self._release()
