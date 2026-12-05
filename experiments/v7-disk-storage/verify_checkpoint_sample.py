"""Exercise the disk backend on actual V7 keys and trained counters, without self-play."""
import argparse
import hashlib
import json
import random
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

from workload import Fixture, HIGH, LOW


WORKERS = 20
SAMPLE_ROWS = 8192
DEFAULT_CHECKPOINT = Path(
    "E:/eightzoom/outputs/v7-capacity-seed11-local-v1/jobs/v7-11/"
    "run-100000000/checkpoint-760237/blueprint.bin"
)


def verify(backend, checkpoint, destination):
    if backend == "old":
        from disk_store import Storage
    else:
        from fast_disk_store import Storage

    manifest = json.loads(checkpoint.with_name("complete.json").read_text(encoding="utf8"))
    with checkpoint.open("rb") as file:
        sha = hashlib.file_digest(file, "sha256").hexdigest()
    if sha != manifest["checkpoint_sha256"]:
        raise ValueError("Source checkpoint differs from its published manifest")
    with Fixture(checkpoint) as source:
        indices = random.Random(760237).sample(range(len(source)), SAMPLE_ROWS)
        rows = [source.row(i) for i in sorted(indices)]
    expected = {key: [n, avg, list(values)] for key, n, avg, values in rows}
    if len(expected) != len(rows):
        raise ValueError("Duplicate keys in checkpoint sample")

    def equal(actual, row):
        n, avg, values = row
        return actual == (n, avg, tuple(values))

    def edit(key, worker, width):
        slot = worker % width
        amount = (worker + 1) * (1 if ((key >> 8) ^ slot) & 1 else -1)
        return slot, amount

    # Accesses and increments here are a storage stress workload, not training data.
    # Threads can change the same cell. All changes to one cell share a direction.
    for key, (_, _, values) in expected.items():
        for worker in range(WORKERS):
            slot, delta = edit(key, worker, len(values))
            values[slot] = min(HIGH, max(LOW, values[slot] + delta))

    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="trained-row-test-", dir=destination.parent) as scratch:
        store = Storage(scratch, cache_rows=128, shards=WORKERS, sqlite_cache_kib=256)
        try:
            store.initialize(iter(rows))
            for key, n, avg, values in rows:
                if not equal(store.read(key), (n, avg, values)):
                    raise ValueError(f"Initial value mismatch for {key}")
            gate = Barrier(WORKERS)

            def apply(worker):
                gate.wait(timeout=60)
                for key, _, _, values in rows:
                    slot, delta = edit(key, worker, len(values))
                    store.update(key, slot, delta)

            with ThreadPoolExecutor(WORKERS) as pool:
                list(pool.map(apply, range(WORKERS)))
            for key in expected:
                if not equal(store.read(key), expected[key]):
                    raise ValueError(f"Live value mismatch for {key}")
            store.checkpoint()
        finally:
            store.close()
        reopened = Storage(scratch, cache_rows=128, shards=WORKERS, sqlite_cache_kib=256)
        try:
            seen = set()
            for key, n, avg, values in reopened.iter_rows():
                if key in seen or not equal((n, avg, values), expected[key]):
                    raise ValueError(f"Saved row mismatch for {key}")
                seen.add(key)
            if seen != expected.keys():
                raise ValueError("A saved row was lost")
        finally:
            reopened.close()

    result = dict(
        backend=backend, source=str(checkpoint), source_sha256=sha,
        source_iteration=manifest["iteration"], sampled_rows=len(rows),
        scalar_values=sum(len(r[3]) for r in rows),
        source_rows_with_nonzero_values=sum(any(r[3]) for r in rows),
        actual_training_updates=0, storage_updates=len(rows) * WORKERS,
        checked_initial_rows=len(rows), checked_live_rows=len(rows), checked_reopened_rows=len(seen),
        workers=WORKERS, app_cache_rows=128, sample_seed=760237,
    )
    with destination.open("x", encoding="utf8") as file:
        json.dump(result, file, indent=2)
    print(json.dumps(result))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("backend", choices=("old", "fast"))
    cli.add_argument("output", type=Path)
    cli.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    args = cli.parse_args()
    verify(args.backend, args.checkpoint.resolve(), args.output.resolve())
