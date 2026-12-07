"""Read-only complete PLBP4 index census; no attempt to invert hashed action histories."""
import argparse
import hashlib
import json
from pathlib import Path
import struct

import numpy as np


SOURCE = Path("E:/eightzoom/outputs/v7-disk-live-seed11/run/checkpoint-2571670")
SHA = "c11e475b3f0f99e0d3cd9437c2028460fff128b857cd80afd8d99609e1666695"
DTYPE = np.dtype([("key", "<u8"), ("offset", "<u8"), ("actions", "u1"), ("has_average", "u1")])
STREETS = ("preflop", "flop", "turn", "river")
COUNTERS = ("new_rows", "repeat_visits", "repeat_rows", "updated_rows")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def census(source):
    marker = json.loads((source / "complete.json").read_text(encoding="utf-8-sig"))
    require((marker["seed"], marker["iteration"], marker["checkpoint_sha256"]) ==
            (11, 2571670, SHA), "unexpected checkpoint identity")
    digest = hashlib.sha256()
    histogram = np.zeros(18, dtype=np.int64)
    packed = source / "blueprint.bin"
    with packed.open("rb") as f:
        header = f.read(24)
        digest.update(header)
        magic, rows, slots = struct.unpack("<8sQQ", header)
        require((magic, rows, slots) == (b"PLBP4\0\0\0", marker["infosets"], marker["slots"]), "bad header")
        require(packed.stat().st_size == 24 + DTYPE.itemsize*rows + 4*slots, "bad archive length")
        remaining = rows
        while remaining:
            count = min(remaining, 1<<19)
            block = f.read(count*DTYPE.itemsize)
            digest.update(block)
            records = np.frombuffer(block, dtype=DTYPE, count=count)
            width = records["actions"]
            avg = records["has_average"]
            require(np.all((records["key"] & 1) != 0) and np.all((width >= 1) & (width <= 8) & (avg <= 1)), "invalid row")
            require(np.all(records["offset"] <= slots - (width.astype(np.uint64)*(1+avg))), "invalid counter offset")
            histogram += np.bincount((width+9*avg).astype(np.int64), minlength=18)
            remaining -= count
        for block in iter(lambda: f.read(8<<20), b""):
            digest.update(block)
    require(digest.hexdigest() == SHA, "archive checksum mismatch")
    expected_slots = sum((1+int(i>=9))*(i%9)*int(count) for i,count in enumerate(histogram))
    require(expected_slots == slots and int(histogram.sum()) == rows, "counter allocation mismatch")
    with (source / "v7-street-stats.bin").open("rb") as f:
        header = f.read(8*(1+5+16))
        values = struct.unpack("<8s21Q",header)
        require(values[:6] == (b"V7STAT01", marker["iteration"], 0, 0, rows, slots), "sidecar epoch mismatch")
        h = hashlib.sha256(header)
        for block in iter(lambda:f.read(8<<20),b""):
            h.update(block)
    require(h.hexdigest()==marker["street_stats_sha256"], "sidecar checksum mismatch")
    streets = {}
    for i,name in enumerate(STREETS):
        counts = dict(zip(COUNTERS, values[6+i*4:10+i*4]))
        require(counts==marker["street_stats"][name],"street stats mismatch")
        streets[name] = counts["new_rows"]
    require(sum(streets.values()) == rows and streets["preflop"] == int(histogram[9:].sum()), "street totals mismatch")
    return {"source_sha256":SHA,"iteration":marker["iteration"],"seed":marker["seed"],
            "scanned_rows":rows,"scanned_native_bytes":packed.stat().st_size,
            "counter_cells":slots,"distinct_record_count_by_street":streets,
            "record_bytes":DTYPE.itemsize,"fields_in_record":list(DTYPE.names),
            "histogram":{kind:{str(j):int(histogram[9*avg+j]) for j in range(1,9)}
                         for avg,kind in enumerate(("postflop","preflop"))},
            "full_distinct_action_routes":None,"full_route_bucket_count":None,
            "full_public_summary_multiplicity":None,
            "reason":"Only the fused key survives; route, bucket and public-state inputs are not separate record columns. Street counters do not contain historical paths.",
            "new_training_iterations":0}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--source", type=Path, default=SOURCE)
    args = parser.parse_args()
    result = census(args.source)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open("x",encoding="utf8") as f:
        json.dump(result,f,indent=2)
    print("Verified full checkpoint:",result["scanned_rows"],"rows")
