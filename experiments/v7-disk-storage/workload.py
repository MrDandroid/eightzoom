"""Fixed storage-only traffic against immutable, exact V7 infoset keys.

legal-layout-test-only.bin contains 533,294 distinct V7 keys and their action
menus from 60,000 frozen, uniform-legal paths. Its signed counter payloads
come from a V6 checkpoint. The archived interrupted V7 training run retained
aggregate row counts and no per-key access trace. The three cache-locality
profiles below are therefore explicit controlled workloads.
"""
import array
import math
import mmap
import random
import struct
from pathlib import Path

HEADER = struct.Struct("<8sQQ")
RECORD = struct.Struct("<QQBB")
VALUES = tuple(struct.Struct("<" + "i" * n) for n in range(17))
LOW, HIGH = -(1 << 31), (1 << 31) - 1
WORKERS = 20
PATTERNS = {"hot": 95, "mixed": 50, "uniform": 0}
DEFAULT_SEED = 0x52C9A341


class Fixture:
    """Read-only view of PLBP4 records; a limit selects a prefix of the rows."""

    def __init__(self, path, limit=None):
        self.path = Path(path)
        with self.path.open("rb") as f:
            self.data = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            magic, self.total_rows, self.cells = HEADER.unpack_from(self.data)
            self.base = HEADER.size + self.total_rows * RECORD.size
            if magic != b"PLBP4\0\0\0" or len(self.data) != self.base + self.cells * 4:
                raise ValueError("Unexpected PLBP4 signature or file size")
            self.count = self.total_rows if limit is None else limit
            if not 0 < self.count <= self.total_rows:
                raise ValueError("Row limit outside the input table")
        except BaseException:
            self.close()
            raise

    def __len__(self):
        return self.count

    def close(self):
        self.data.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def meta(self, i):
        if not 0 <= i < self.count:
            raise IndexError(i)
        return RECORD.unpack_from(self.data, HEADER.size + i * RECORD.size)

    def row(self, i):
        key, offset, n, avg = self.meta(i)
        size = n * (1 + avg)
        if not key & 1 or not 1 <= n <= 8 or avg > 1 or offset + size > self.cells:
            raise ValueError(f"Invalid PLBP4 row {i}")
        return key, n, bool(avg), VALUES[size].unpack_from(self.data, self.base + 4 * offset)

    def __iter__(self):
        return (self.row(i) for i in range(self.count))


class Plan:
    """Each worker addresses the whole fixture; the common hot set spans all shards.

    Every access updates one counter in one row. The selected counter always
    moves in the same direction across all threads and phases so exact final
    saturation is independently reproducible under arbitrary writer ordering.
    Updates exercise the full real payload including average slots where present.
    """

    def __init__(self, fixture, pattern, worker, count, seed=DEFAULT_SEED):
        if pattern not in PATTERNS or worker < 0 or count < 0:
            raise ValueError("Invalid workload pattern, worker, or length")
        self.fixture = fixture
        self.pattern = pattern
        self.worker = worker
        self.count = count
        self.seed = seed
        self.hot_rows = min(1024, max(1, len(fixture) // 64))
        self.stride = 104729
        while math.gcd(self.stride, len(fixture)) != 1:
            self.stride += 2

    def indexed(self):
        size = len(self.fixture)
        cutoff = PATTERNS[self.pattern]
        # The hot indices are common to all workers; cold accesses also have
        # the possibility of selecting a hot row, as an unrestricted draw.
        start = 89761 % size
        rng = random.Random((self.seed << 32) + self.worker)
        for _ in range(self.count):
            if cutoff and rng.randrange(100) < cutoff:
                i = (start + self.stride * rng.randrange(self.hot_rows)) % size
            else:
                i = rng.randrange(size)
            key, _, n, avg = self.fixture.meta(i)
            slot = rng.randrange(n * (1 + avg))
            delta = 1 if slot >= n or ((key >> 7) ^ slot) & 1 else -1
            yield i, key, slot, delta

    def __iter__(self):
        for _, key, slot, delta in self.indexed():
            yield key, slot, delta


def verify(fixture, stored_rows_iter, phases, workers=WORKERS):
    """Check every row, shape and cell against the original and deterministic deltas.

    Run this independent scan in a separate process from measured writers.
    Backend iteration may return all unsigned keys in any order.
    """
    by_key = {}
    expected_cells = 0
    for i in range(len(fixture)):
        key, _, n, avg = fixture.meta(i)
        if key in by_key:
            raise ValueError(f"Duplicate source key {key}")
        by_key[key] = i
        expected_cells += n * (1 + avg)
    differences = array.array("q", [0]) * fixture.cells
    update_count = 0
    for pattern, count, seed in phases:
        for worker in range(workers):
            for i, _, slot, delta in Plan(fixture, pattern, worker, count, seed).indexed():
                _, offset, _, _ = fixture.meta(i)
                differences[offset + slot] += delta
                update_count += 1

    observed = bytearray(len(fixture))
    checked = cells = 0
    for key, n, avg, actual in stored_rows_iter:
        if key not in by_key:
            raise ValueError(f"Unexpected key {key}")
        i = by_key[key]
        if observed[i]:
            raise ValueError(f"Duplicate output key {key}")
        observed[i] = 1
        _, source_n, source_avg, baseline = fixture.row(i)
        if n != source_n or avg != source_avg or len(baseline) != len(actual):
            raise ValueError(f"Shape mismatch for key {key}")
        _, offset, _, _ = fixture.meta(i)
        for slot, (old, got) in enumerate(zip(baseline, actual)):
            expected = max(LOW, min(HIGH, old + differences[offset + slot]))
            if got != expected:
                raise ValueError(f"Key {key} slot {slot}: expected {expected}, found {got}")
        checked += 1
        cells += len(actual)
    if checked != len(fixture) or cells != expected_cells:
        raise ValueError(f"Incomplete table: {checked} rows, {cells} counters")
    return {"rows_checked": checked, "cells_checked": cells, "updates_verified": update_count}
