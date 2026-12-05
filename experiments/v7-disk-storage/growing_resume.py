"""Interrupt the million-visit storage replay, then re-execute from its saved cursor."""
import argparse
import hashlib
from itertools import islice
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

from growing_bench import WORKERS, play_half, settings
from growing_store import GrowingStore
from growing_trace import Trace, verify
from run import write_result
from windows_metrics import Monitor


def fingerprint(rows):
    digest = hashlib.sha256()
    count = 0
    for key, n, avg, values in rows:
        digest.update(struct.pack("<QBB", key, n, avg))
        digest.update(struct.pack(f"<{len(values)}i", *values))
        count += 1
    return {"rows": count, "sha256": digest.hexdigest()}


def interrupt(input_dir, output):
    db = output / "db"
    db.mkdir()
    monitor = Monitor(db).start()
    with Trace(input_dir) as trace, ThreadPoolExecutor(WORKERS) as pool:
        store = GrowingStore(db, **settings(256))
        streams = [iter(trace.partition(w)) for w in range(WORKERS)]
        cursors = [length // 2 for length in trace.counts]
        play_half(store, pool, streams, cursors, monitor)
        store.checkpoint()
        saved = fingerprint(store.iter_rows())
        batches_before = store.stats()["batch_writes"]
        extra = [min(1024, length - cursor) for length, cursor in zip(trace.counts, cursors)]
        work = play_half(store, pool, streams, extra, monitor)
        flushed = store.stats()["batch_writes"] - batches_before
        if not flushed or work["created"] == 0:
            raise ValueError("Crash must include new rows and SQL writes after the checkpoint")
        write_result(output / "before_exit.json", dict(
            saved=saved, cursors=cursors, uncommitted_visits=sum(extra),
            uncommitted_created=work["created"], uncommitted_batches_written=flushed,
        ))
        os._exit(73)


def run(input_dir, output):
    output.mkdir(parents=True, exist_ok=False)
    child = subprocess.run([sys.executable, "-B", __file__, input_dir, output, "--interrupt"])
    if child.returncode != 73:
        raise RuntimeError(f"Unexpected writer exit code {child.returncode}")
    before = json.loads((output / "before_exit.json").read_text(encoding="utf8"))
    db = output / "db"
    monitor = Monitor(db).start()
    store = GrowingStore(db, **settings(256))
    try:
        restored = fingerprint(store.iter_rows())
        if restored != before["saved"]:
            raise ValueError("Uncommitted data visible after simulated crash")
        with Trace(input_dir) as trace, ThreadPoolExecutor(WORKERS) as pool:
            cursors = before["cursors"]
            streams = [islice(trace.partition(w), cursors[w], None) for w in range(WORKERS)]
            lengths = [length - cursor for length, cursor in zip(trace.counts, cursors)]
            play_half(store, pool, streams, lengths, monitor)
        store.checkpoint()
    finally:
        store.close()
        monitor.stop()
    reopened = GrowingStore(db, **settings(256))
    try:
        final = verify(input_dir, reopened.iter_rows())
    finally:
        reopened.close()
    write_result(output / "summary.json", dict(
        forced_exit_code=child.returncode, saved_visits=sum(before["cursors"]),
        uncommitted_visits=before["uncommitted_visits"],
        uncommitted_created=before["uncommitted_created"],
        uncommitted_batches_written=before["uncommitted_batches_written"],
        restored=restored, resumed_visits=sum(lengths), final=final,
        scope="Application process killed after uncommitted SQL writes; storage replay only.",
    ))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("input", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--interrupt", action="store_true")
    args = cli.parse_args()
    (interrupt if args.interrupt else run)(args.input.resolve(), args.output.resolve())
