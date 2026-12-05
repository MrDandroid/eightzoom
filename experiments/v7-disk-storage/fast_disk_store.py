"""Bounded-view, direct-address store for a previously imported set of V7 keys.

The immutable hash index maps a 64-bit key to the same byte offset in two
counter banks. Each bank has room for that row at its maximum i32 width, but
its payload always uses the original lossless V7 encoding. Only dirty rows are
written. A single SQLite manifest publishes a synchronized cross-shard epoch.
The working epoch is uniquely reserved even across hard exits: only explicitly
committed epochs can compete with the current working copy.
"""
import mmap
import os
import sqlite3
import struct
import threading
from collections import OrderedDict
from contextlib import ExitStack, contextmanager
from pathlib import Path

from disk_store import MAX_I32, MIN_I32, _CacheRow, _take_process_lock, encode, partition, signed_key


_INDEX = struct.Struct("<QQ")  # key, offset + 1 (0 = empty bucket)
_STAMP = struct.Struct("<Q")
_MASK = (1 << 64) - 1
_HASH = 11400714819323198485
_WINDOW = 4 * 1024 * 1024


class _FileWindow:
    """One mapping per file; a dirty view is flushed before it is unmapped."""

    def __init__(self, path, writable):
        self.file = path.open("r+b" if writable else "rb")
        self.size = os.fstat(self.file.fileno()).st_size
        self.access = mmap.ACCESS_WRITE if writable else mmap.ACCESS_READ
        self.base = -_WINDOW
        self.view = None
        self.dirty = False
        self.needs_sync = False

    def at(self, offset):
        relative = offset - self.base
        if 0 <= relative < _WINDOW:
            return self.view, relative
        if not 0 <= offset < self.size:
            raise ValueError("offset outside mapped file")
        self._drop()
        self.base = offset - offset % _WINDOW
        self.view = mmap.mmap(self.file.fileno(), min(_WINDOW, self.size - self.base),
                              access=self.access, offset=self.base)
        return self.view, offset - self.base

    def _drop(self):
        if self.view is not None:
            if self.dirty:
                self.view.flush()
                self.dirty = False
            self.view.close()
            self.view = None
        self.base = -_WINDOW

    def sync(self):
        if self.needs_sync:
            if self.dirty:
                self.view.flush()
                self.dirty = False
            os.fsync(self.file.fileno())
            self.needs_sync = False

    def close(self):
        try:
            self._drop()
        finally:
            self.file.close()


class _HotRow(_CacheRow):
    __slots__ = ("offset", "target")

    def __init__(self, payload, offset, target):
        super().__init__(payload)
        self.offset = offset
        self.target = target


class _Shard:
    def __init__(self, directory, number, capacity):
        self.stem = directory / f"shard-{number:02d}"
        self.capacity = capacity
        self.cache = OrderedDict()
        self.lock = threading.Lock()
        self.hits = self.misses = self.evictions = self.dirty_evictions = self.updates = 0
        self.index = None
        self.banks = []
        self.slots = 0
        self.changed = False

    def attach(self, slots, bank_bytes):
        self.slots = slots
        self.shift = 64 - (slots.bit_length() - 1)
        self.index = _FileWindow(self.stem.with_suffix(".index"), False)
        for ext in (".a",".b"):
            self.banks.append(_FileWindow(self.stem.with_suffix(ext), True))
        if self.index.size != slots * _INDEX.size or any(f.size != bank_bytes for f in self.banks):
            raise ValueError("shard length differs from the published index")

    def close(self):
        self.cache.clear()
        for opened in self.banks:
            opened.close()
        self.banks.clear()
        if self.index:
            self.index.close()
            self.index = None

    def slot(self, key):
        slot = ((key * _HASH) & _MASK) >> self.shift
        for _ in range(self.slots):
            view, j = self.index.at(slot * _INDEX.size)
            found, address = _INDEX.unpack_from(view, j)
            if not address:
                break
            if found == key:
                return address - 1
            slot = (slot + 1) & (self.slots - 1)
        raise KeyError(key)

    def load(self, offset, epoch, commits):
        a, ia = self.banks[0].at(offset)
        b, ib = self.banks[1].at(offset)
        ea = _STAMP.unpack_from(a, ia)[0]
        eb = _STAMP.unpack_from(b, ib)[0]
        if ea != epoch and ea not in commits:
            ea = 0
        if eb != epoch and eb not in commits:
            eb = 0
        if not (ea or eb):
            raise ValueError("row has no committed or current copy")
        which = int(eb > ea)
        view, pos, stamp = (b, ib, eb) if which else (a, ia, ea)
        pos += _STAMP.size
        header = view[pos]
        n, avg, code = header & 15, bool(header & 16), header >> 5
        if not 1 <= n <= 8 or code > 2:
            raise ValueError("bad counter shape")
        end = pos + 1 + ((n * (1 + int(avg))) << code)
        return _HotRow(view[pos:end], offset, which if stamp == epoch else 1 - which)

    def write(self, row, epoch):
        data = row.freeze()
        file = self.banks[row.target]
        view, at = file.at(row.offset)
        start = at + _STAMP.size
        view[start:start+len(data)] = data
        _STAMP.pack_into(view, at, epoch)
        file.dirty = file.needs_sync = True

    def get(self, key, epoch, commits):
        row = self.cache.get(key)
        if row is not None:
            self.hits += 1
            self.cache.move_to_end(key)
            return row
        self.misses += 1
        if self.index is None:
            raise KeyError(key)
        row = self.load(self.slot(key), epoch, commits)
        if self.capacity:
            if len(self.cache) == self.capacity:
                _, old = self.cache.popitem(last=False)
                self.evictions += 1
                if old.dirty:
                    self.write(old, epoch)
                    self.dirty_evictions += 1
            self.cache[key] = row
        return row

    def sync(self, epoch):
        if self.changed:
            for row in self.cache.values():
                if row.dirty:
                    self.write(row, epoch)
            for bank in self.banks:
                bank.sync()


class _Builder:
    """Two sequential import streams. Build the disk index without a RAM key list."""

    def __init__(self, part, files):
        self.part = part
        self.a = files.enter_context(part.stem.with_suffix(".a").open("wb"))
        self.keys = files.enter_context(part.stem.with_suffix(".building").open("w+b"))
        self.length = self.rows = 0

    def append(self, key, n, avg, values):
        data = encode(n, avg, values)
        width = _STAMP.size + 1 + 4 * len(values)
        remaining = _WINDOW - self.length % _WINDOW
        if remaining < width:
            self.a.write(bytes(remaining))
            self.length += remaining
        self.keys.write(_INDEX.pack(key, self.length + 1))
        self.a.write(_STAMP.pack(1) + data + bytes(width - _STAMP.size - len(data)))
        self.rows += 1
        self.length += width

    def finish(self):
        self.a.flush()
        os.fsync(self.a.fileno())
        with self.part.stem.with_suffix(".b").open("w+b") as other:
            other.truncate(self.length)
            other.flush()
            os.fsync(other.fileno())
        slots = 1 << max(1, ((10 * self.rows + 6) // 7 - 1).bit_length())
        shift = 64 - (slots.bit_length() - 1)
        index_path = self.part.stem.with_suffix(".index")
        with index_path.open("wb") as file:
            file.truncate(slots * _INDEX.size)
        mapping = _FileWindow(index_path, True)
        try:
            self.keys.seek(0)
            while chunk := self.keys.read(16 * 8192):
                for key, address in _INDEX.iter_unpack(chunk):
                    slot = ((key * _HASH) & _MASK) >> shift
                    while True:
                        view, at = mapping.at(slot * _INDEX.size)
                        stored, used = _INDEX.unpack_from(view, at)
                        if not used:
                            _INDEX.pack_into(view, at, key, address)
                            mapping.dirty = mapping.needs_sync = True
                            break
                        if stored == key:
                            raise ValueError("duplicate V7 key")
                        slot = (slot + 1) & (slots - 1)
            mapping.sync()
        finally:
            mapping.close()
        return slots, self.length


class Storage:
    def __init__(self, directory, cache_rows, shards=20, sqlite_cache_kib=1024):
        if shards < 1 or cache_rows < 0 or sqlite_cache_kib < 1:
            raise ValueError("invalid cache/shard settings")
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.owner = _take_process_lock(self.directory / "owner.lock")
        self.manifest = None
        self.closed = False
        self.parts = [_Shard(self.directory,i,cache_rows//shards + (i < cache_rows % shards))
                      for i in range(shards)]
        try:
            path = self.directory / "direct-manifest.sqlite"
            if not path.is_file() and any(p.name != "owner.lock" for p in self.directory.iterdir()):
                raise ValueError("directory is not an empty or existing direct store")
            self.manifest = sqlite3.connect(path, check_same_thread=False)
            self.manifest.execute("PRAGMA synchronous=FULL")
            with self.manifest:
                self.manifest.execute("CREATE TABLE IF NOT EXISTS state(version,shards,next_epoch,initialized)")
                self.manifest.execute("CREATE TABLE IF NOT EXISTS commits(epoch INTEGER PRIMARY KEY)")
                self.manifest.execute("CREATE TABLE IF NOT EXISTS layout(part INTEGER PRIMARY KEY, slots, bytes)")
                state = self.manifest.execute("SELECT * FROM state").fetchone()
                if state is None:
                    self.manifest.execute("INSERT INTO state VALUES(1,?,3,0)",(shards,))
                    self.epoch, self.initialized = 2, 0
                else:
                    version, count, self.epoch, self.initialized = state
                    if (version,count) != (1,shards):
                        raise ValueError("wrong store version or shard count")
                    self.manifest.execute("UPDATE state SET next_epoch=next_epoch+1")
            self.commits = {r[0] for r in self.manifest.execute("SELECT epoch FROM commits")}
            if self.initialized:
                layout = list(self.manifest.execute("SELECT * FROM layout ORDER BY part"))
                if [r[0] for r in layout] != list(range(shards)) or 1 not in self.commits:
                    raise ValueError("incomplete published layout")
                for i, slots, size in layout:
                    self.parts[i].attach(slots, size)
        except BaseException:
            self._release()
            raise

    def _release(self):
        for part in self.parts:
            part.close()
        if self.manifest:
            self.manifest.close()
        self.owner.close()
        self.closed = True

    @contextmanager
    def _quiesce(self):
        with ExitStack() as stack:
            for part in self.parts:
                stack.enter_context(part.lock)
            if self.closed:
                raise RuntimeError("closed storage")
            yield

    def initialize(self, rows):
        with self._quiesce():
            if self.initialized:
                raise ValueError("store already initialized")
            try:
                with ExitStack() as files:
                    builders = [_Builder(part,files) for part in self.parts]
                    for key,n,avg,values in rows:
                        signed_key(key)
                        builders[partition(key,len(self.parts))].append(key,n,avg,values)
                    layout = [b.finish() for b in builders]
                for part,(slots,size) in zip(self.parts,layout):
                    part.attach(slots,size)
                with self.manifest:
                    self.manifest.executemany("INSERT INTO layout VALUES(?,?,?)",
                                              ((i,*row) for i,row in enumerate(layout)))
                    self.manifest.execute("INSERT INTO commits VALUES(1)")
                    self.manifest.execute("UPDATE state SET initialized=1")
            except BaseException:
                for part in self.parts:
                    part.close()
                raise
            finally:
                for part in self.parts:
                    part.stem.with_suffix(".building").unlink(missing_ok=True)
            self.initialized = True
            self.commits.add(1)

    def read(self,key):
        signed_key(key)
        part = self.parts[partition(key,len(self.parts))]
        with part.lock:
            if self.closed:
                raise RuntimeError("closed storage")
            row = part.get(key,self.epoch,self.commits)
            return row.n,row.avg,tuple(row.values)

    def update(self,key,cell,delta):
        signed_key(key)
        part = self.parts[partition(key,len(self.parts))]
        with part.lock:
            if self.closed:
                raise RuntimeError("closed storage")
            row = part.get(key,self.epoch,self.commits)
            if not 0 <= cell < len(row.values):
                raise IndexError(cell)
            row.values[cell] = min(MAX_I32,max(MIN_I32,row.values[cell]+delta))
            row.dirty = part.changed = True
            part.updates += 1
            if not part.capacity:
                part.write(row,self.epoch)

    def _publish(self):
        if any(p.changed for p in self.parts):
            for p in self.parts:
                p.sync(self.epoch)
            with self.manifest:
                self.manifest.execute("INSERT INTO commits VALUES(?)",(self.epoch,))
                self.manifest.execute("UPDATE state SET next_epoch=next_epoch+1")
            self.commits.add(self.epoch)
            self.epoch += 1
            # Cached target slots were selected relative to the preceding epoch.
            for p in self.parts:
                p.cache.clear()
                p.changed = False

    def checkpoint(self):
        with self._quiesce():
            self._publish()

    def close(self):
        if not self.closed:
            with self._quiesce():
                self._publish()
                self._release()

    def cache_stats(self):
        with self._quiesce():
            stats = {name:sum(getattr(p,name) for p in self.parts)
                     for name in ("capacity","hits","misses","evictions","dirty_evictions","updates")}
            stats["resident_rows"] = sum(len(p.cache) for p in self.parts)
            stats["mapped_view_limit_bytes"] = 3 * len(self.parts) * _WINDOW
            return stats

    def iter_rows(self):
        with self._quiesce():
            if self.initialized:
                for p in self.parts:
                    for i in range(p.slots):
                        view, at = p.index.at(i * _INDEX.size)
                        key, address = _INDEX.unpack_from(view,at)
                        if address:
                            row = p.cache.get(key) or p.load(address-1,self.epoch,self.commits)
                            yield key,row.n,row.avg,tuple(row.values)
