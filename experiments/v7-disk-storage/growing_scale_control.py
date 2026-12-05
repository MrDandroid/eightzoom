"""Replay the same new/repeat mix in copies of a populated 16M-row database.

python -B growing_scale_control.py INPUT FRESH_OUTPUT --phase build
python -B growing_scale_control.py INPUT SAME_OUTPUT --phase replay
"""
import argparse
import json
import shutil
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

from disk_store import decode, encode, partition
from growing_bench import WORKERS, settings
from growing_store import GrowingStore, _FILTER_BYTES, _positions
from growing_trace import Trace, digest, verify
from legal_replay import check_capacity
from run import write_result
from windows_metrics import Monitor, disk_snapshot


BACKGROUND = 1 << 24
LOW_BITS = 40
MASK = (1 << LOW_BITS) - 1
FACTOR = 0x7F4A7C15
BIAS = 0xB4D01231
UINT64 = (1 << 64) - 1
GROUPS = 8
CHUNK = 1 << 16


def signed_background_key(rank):
    high = rank - BACKGROUND // 2
    return (high << LOW_BITS) | (((rank * FACTOR + BIAS) & MASK) | 1)


def is_background(key):
    signed = key if key < 1 << 63 else key - (1 << 64)
    rank = (signed >> LOW_BITS) + BACKGROUND // 2
    return signed == signed_background_key(rank)


def payloads():
    # Synthetic fillers of distinguishable cardinality and value width. Resource
    # estimates must distinguish this spread from a real fully trained database.
    return tuple(encode(n, avg, vals) for n, avg, vals in (
        (2, True, (0,)*4), (2, False, (0,)*2), (3, True, (0,)*6),
        (3, False, (0,)*3), (4, False, (-113, 66, 0, 0)),
        (2, True, (-7500, 18900, 0, 0)), (3, False, (0,)*3),
        (4, True, (120501, 0, -17839, 0, 0, 0, 0, 0)),
    ))


def bound_values():
    return {f"p{i}": p for i,p in enumerate(payloads())} | {
        "factor":FACTOR, "bias":BIAS, "mask":MASK}


def expected_payload(rank_sql):
    clauses = " ".join(f"WHEN {i} THEN :p{i}" for i in range(GROUPS))
    return f"CASE (({rank_sql}) & 7) {clauses} END"


RANK_SQL = "((k >> 40) + 8388608)"
BACKGROUND_PREDICATE = f"((k & :mask) = (((({RANK_SQL}) * :factor + :bias) & :mask) | 1))"


def validate_filler(db_path):
    with sqlite3.connect(f"{db_path.as_uri()}?mode=ro", uri=True) as con:
        total = con.execute("SELECT COUNT(*) FROM records").fetchone()[0]
        # At most one prescribed key per each of the 2^24 possible high prefixes.
        # Primary-key uniqueness + 2^24 matches checks every background identity.
        matches, wrong = con.execute(
            f"SELECT COUNT(*), SUM(v <> {expected_payload(RANK_SQL)}) "
            f"FROM records WHERE {BACKGROUND_PREDICATE}", bound_values()
        ).fetchone()
        if matches != BACKGROUND or wrong != 0:
            raise ValueError(f"Background mismatch: {matches=} {wrong=}")
        check = con.execute("PRAGMA quick_check").fetchall()
        if check != [("ok",)]:
            raise ValueError(f"SQLite structural integrity: {check}")
        return dict(total_rows=total, verified_background=matches, mismatched_payloads=wrong,
                    quick_check="ok")


def generate_base(root, input_dir):
    root.mkdir(parents=True, exist_ok=False)
    base = root/"base"
    base.mkdir()
    monitor = Monitor(base, interval=.25).start()
    t0 = time.perf_counter()
    try:
        check_capacity(monitor)
        GrowingStore(base, **settings(256)).close()
        with Trace(input_dir) as trace:
            for worker in range(WORKERS):
                for key, *_ in trace.partition(worker):
                    if is_background(key):
                        raise ValueError("Synthetic background intersects fixed real V7 keys")
        db_path = base/"growing.sqlite"
        bits = [bytearray(_FILTER_BYTES) for _ in range(WORKERS)]
        counts = [0] * WORKERS
        parameters = bound_values()
        sql = ("WITH RECURSIVE ranks(r) AS (SELECT :lo UNION ALL SELECT r+1 FROM ranks WHERE r+1<:hi) "
               "INSERT INTO records(k,v) SELECT ((r-8388608) << 40) | (((r*:factor+:bias)&:mask)|1), "
               f"{expected_payload('r')} FROM ranks")
        with sqlite3.connect(db_path) as db:
            db.execute("PRAGMA synchronous=FULL")
            db.execute("PRAGMA cache_size=-5120")
            for lo in range(0, BACKGROUND, CHUNK):
                check_capacity(monitor)
                hi = min(BACKGROUND, lo+CHUNK)
                # One transaction per build block; not used during replay.
                db.execute("BEGIN IMMEDIATE")
                db.execute(sql, parameters | dict(lo=lo, hi=hi))
                db.commit()
                for rank in range(lo, hi):
                    key = signed_background_key(rank) & UINT64
                    shard = partition(key, WORKERS)
                    bitmap = bits[shard]
                    for pos in _positions(key):
                        bitmap[pos >> 3] |= 1 << (pos & 7)
                    counts[shard] += 1
            db.executemany("UPDATE filters SET bits=? WHERE shard=?", ((b,i) for i,b in enumerate(bits)))
            db.commit()
        elapsed = time.perf_counter()-t0
        initial = validate_filler(db_path)
        if initial["total_rows"] != BACKGROUND:
            raise ValueError("Unexpected initial rows")
        probe = GrowingStore(base, **settings(256))
        try:
            for rank in [0,1,BACKGROUND-1, *(i * 4093 % BACKGROUND for i in range(1024))]:
                if probe.read(signed_background_key(rank)&UINT64) != decode(payloads()[rank%GROUPS]):
                    raise ValueError(f"Stored filter did not resolve background rank {rank}")
        finally:
            probe.close()
        data = dict(source_sha256=digest(db_path), records=BACKGROUND, source_kind="synthetic background",
                    immutable_filler_identity="one predetermined odd 64-bit key in each high-24-bit bucket",
                    synthetic_payloads_hex=[p.hex() for p in payloads()], per_shard_background=counts,
                    filter_fill=[sum(b.bit_count() for b in bitmap)/(8*len(bitmap)) for bitmap in bits],
                    build_s=elapsed, background_check=initial, closed_disk=disk_snapshot(base))
    finally:
        resources = monitor.stop()
    check_capacity(monitor)
    write_result(root/"base.json", data | dict(resources=resources))


def verify_replay(trial, input_dir):
    db_path = trial/"db"/"growing.sqlite"
    base_check = validate_filler(db_path)
    with sqlite3.connect(f"{db_path.as_uri()}?mode=ro",uri=True) as con:
        records = con.execute(f"SELECT k,v FROM records WHERE NOT {BACKGROUND_PREDICATE}",bound_values())
        training_check = verify(input_dir, ((signed & UINT64, *decode(blob)) for signed,blob in records))
    if base_check["total_rows"] != training_check["verified_rows"] + BACKGROUND:
        raise ValueError("Training/background count mismatch")
    # Exercise the public reader after reopen as a separate check on SQL filter persistence.
    with Trace(input_dir) as trace:
        samples = [event[0] for w in range(WORKERS) for _,event in zip(range(128), trace.partition(w))]
    store = GrowingStore(trial/"db", **settings(256))
    try:
        for key in samples:
            store.read(key)
    finally:
        store.close()
    write_result(trial/"verify-scale.json",dict(background=base_check,trace=training_check,
                                               trace_reads_after_reopen=len(samples)))


def run_trials(root, input_dir):
    meta = json.loads((root/"base.json").read_text(encoding="utf8"))
    template = root/"base"/"growing.sqlite"
    if digest(template) != meta["source_sha256"]:
        raise ValueError("Original template changed")
    summaries = []
    for batch in (1,256):
        trial = root/f"b{batch}"
        dest = trial/"db"
        dest.mkdir(parents=True)
        monitor = Monitor(dest).start()
        try:
            check_capacity(monitor)
            clone = dest/"growing.sqlite"
            shutil.copyfile(template, clone)
            if digest(clone) != meta["source_sha256"]:
                raise ValueError("Initial database clone differs from template")
            initial = disk_snapshot(dest)
        finally:
            monitor.stop()
        check_capacity(monitor)
        subprocess.run([sys.executable, "-B",str(Path(__file__).with_name("growing_bench.py")),
                        input_dir,trial,"--phase","replay","--batch",str(batch)], check=True)
        verify_replay(trial,input_dir)
        replay = json.loads((trial/"replay.json").read_text(encoding="utf8"))
        h = replay["halves"]
        work = sum(item["work"]["seconds"] for item in h)
        save = sum(item["checkpoint"]["seconds"] for item in h)
        summaries.append(dict(batch=batch, visits=replay["visits"], new=replay["created"],
            visits_per_s=replay["visits"]/work, durable_visits_per_s=replay["visits"]/(work+save),
            work_s=work, save_s=save, initial_bytes=initial["allocated_bytes"],
            final_bytes=replay["closed_disk"]["allocated_bytes"],
            transient_peak_bytes=replay["resources"]["peak_sampled_allocated_bytes"],
            peak_rss_bytes=replay["resources"]["peak_working_set_bytes"],
            peak_private_bytes=replay["resources"]["peak_private_commit_bytes"],
            stats=h[-1]["after_checkpoint"],
            per_half_latencies=[{k:d["work"]["result"][k] for k in (
                "first_visit_latency","repeat_visit_latency")} for d in h],
            verification=json.loads((trial/"verify-scale.json").read_text(encoding="utf8")),
            volume_io=[{k:d[k]["volume_io"] for k in ("work","checkpoint")} for d in h]))
        print(json.dumps({k:summaries[-1][k] for k in
                         ("batch","visits_per_s","durable_visits_per_s","final_bytes")}), flush=True)
    write_result(root/"summary.json",dict(trials=summaries, background_rows=BACKGROUND,
        scope="One paired run, signed-key-order packed synthetic template in both arms; "
              "default OS cache, source and copies checksummed before timing; data fits in system RAM; "
              "trace keys match seed11 identities, chronology reconstructed."))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("input",type=Path)
    cli.add_argument("output",type=Path)
    cli.add_argument("--phase",choices=("build","replay"),required=True)
    args = cli.parse_args()
    if args.phase == "build":
        generate_base(args.output.resolve(), args.input.resolve())
    else:
        run_trials(args.output.resolve(), args.input.resolve())
