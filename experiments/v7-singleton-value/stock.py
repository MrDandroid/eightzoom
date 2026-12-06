"""Read-only census of once-visited postflop rows in the frozen 2,571,670 checkpoint."""
import argparse
import hashlib
import json
import struct
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "v7-disk-storage"))
from growing_trace import read_flags

ROWS = np.dtype([("key", "<u8"), ("offset", "<u8"), ("actions", "u1"), ("pre", "u1")])
STREETS = ("flop", "turn", "river")
GROUPS = ("once_never_updated", "repeated_never_updated", "once_updated", "repeated_updated")
SOURCE_SHA256 = "c11e475b3f0f99e0d3cd9437c2028460fff128b857cd80afd8d99609e1666695"
BLOCK = 1 << 19


def require(test, message):
    if not test:
        raise ValueError(message)


def chunk(stream, size, digest):
    raw = stream.read(size)
    require(len(raw) == size, "incomplete checkpoint")
    digest.update(raw)
    return raw


def read_postflop_shapes(stream, digest, n, slots, flags):
    # Native rows are unordered. Install widths at their stable offsets, then scan
    # the arena once in order. The single byte per slot is memory-only.
    shape_at = np.zeros(slots, np.uint8)
    for i in range(0, n, BLOCK):
        rec = np.frombuffer(chunk(stream, min(BLOCK, n - i) * ROWS.itemsize, digest), ROWS)
        require(np.all(rec["pre"] <= 1), "invalid average marker")
        full_width = rec["actions"] * (1 + rec["pre"])
        require(np.all((rec["actions"] >= 1) & (rec["actions"] <= 8))
                and np.all(rec["offset"] + full_width <= slots), "invalid offset or width")
        post = rec[rec["pre"] == 0]
        off = post["offset"]
        bits = ((flags[off // 4] >> (2 * (off % 4))) & 3).astype(np.uint8)
        # Width is 1..8; zero cannot be confused with a live row start.
        shape_at[off] = post["actions"] | (bits << 4)
    return shape_at


def count_arena(stream, digest, shapes):
    counts = np.zeros((4, 9), np.int64)
    raw_nonzero = np.zeros(4, np.int64)
    raw_nonuniform = np.zeros(4, np.int64)
    slots = len(shapes)
    carry = b""
    for start in range(0, slots, BLOCK):
        count = min(BLOCK, slots - start)
        end = min(start + count + 7, slots)
        # Keep seven lookahead values for records crossing a read boundary.
        raw = carry + chunk(stream, 4 * (end - start) - len(carry), digest)
        values = np.frombuffer(raw, "<i4")
        carry = raw[4 * count:]
        shape = shapes[start:start + count]
        idx = np.flatnonzero(shape)
        group = shape[idx] >> 4
        actions = shape[idx] & 15
        counts += np.bincount(group * 9 + actions, minlength=36).reshape(4, 9)
        first = np.maximum(values[idx], 0)
        nz = values[idx] != 0
        nonuniform = np.zeros(len(idx), dtype=bool)
        for lane in range(1, 8):
            alive = np.flatnonzero(actions > lane)
            v = values[idx[alive] + lane]
            nz[alive] |= v != 0
            # An all-nonpositive raw regret vector maps to uniform under regret matching.
            nonuniform[alive] |= np.maximum(v, 0) != first[alive]
        raw_nonzero += np.bincount(group[nz], minlength=4)
        raw_nonuniform += np.bincount(group[nonuniform], minlength=4)
    require(carry == b"" and not stream.read(1), "unexpected trailing values")
    return counts, raw_nonzero, raw_nonuniform


def census(source, compact):
    began = time.perf_counter()
    marker = json.loads((source / "complete.json").read_bytes())
    frozen = json.loads((compact / "state.json").read_bytes())
    require(marker == frozen["source_marker"] and marker["seed"] == 11
            and marker["iteration"] == 2_571_670 and marker["checkpoint_sha256"] == SOURCE_SHA256,
            "unexpected frozen source")
    require(marker["snapshot_count"] == 0 and marker["snapshot_sha256"] is None
            and not (source / "snapshots.sum").exists(), "formal export is no longer empty postflop")
    counts = marker["street_stats"]
    stats = source / "v7-street-stats.bin"
    with stats.open("rb") as stream:
        require(hashlib.file_digest(stream, "sha256").hexdigest() == marker["street_stats_sha256"],
                "stats content hash mismatch")
    flags = np.frombuffer(read_flags(stats, marker, counts), dtype=np.uint8)
    digest = hashlib.sha256()
    with (source / "blueprint.bin").open("rb") as stream:
        magic, n, slots = struct.unpack("<8sQQ", chunk(stream, 24, digest))
        require((magic, n, slots) == (b"PLBP4\0\0\0", marker["infosets"], marker["slots"]),
                "invalid archive header")
        shapes = read_postflop_shapes(stream, digest, n, slots, flags)
        del flags
        row_counts, nonzero, nonuniform = count_arena(stream, digest, shapes)
    require(digest.hexdigest() == SOURCE_SHA256, "native checkpoint hash mismatch")
    packed_size = (compact / "index/records.bin").stat().st_size
    require(packed_size % n == 0, "nonintegral compact row width")
    packed_width = packed_size // n
    groups = {}
    for i, name in enumerate(GROUPS):
        widths = row_counts[i]
        rows = int(widths.sum())
        cells = int(widths @ np.arange(9))
        groups[name] = dict(rows=rows, i32_cells=cells, action_width_histogram=widths.tolist(),
                            raw_regret_nonzero_rows=int(nonzero[i]),
                            raw_regret_matching_nonuniform_rows=int(nonuniform[i]),
                            formal_average_positive_rows=0, native_index_bytes=rows * ROWS.itemsize,
                            compact_index_bytes=rows * packed_width, arena_bytes=cells * 4)
    totals = {field: sum(counts[s][field] for s in STREETS)
              for field in ("new_rows", "repeat_rows", "updated_rows")}
    require(sum(group["rows"] for group in groups.values()) == totals["new_rows"]
            and groups["repeated_never_updated"]["rows"] + groups["repeated_updated"]["rows"] == totals["repeat_rows"]
            and groups["once_updated"]["rows"] + groups["repeated_updated"]["rows"] == totals["updated_rows"],
            "per-offset observations do not reconcile with per-street counts")
    require(nonzero[0] == 0 and nonzero[1] == 0, "never-updated records have nonzero raw regrets")
    return dict(seed=11, iteration=marker["iteration"], checkpoint_sha256=SOURCE_SHA256,
                sidecar_sha256=marker["street_stats_sha256"], coverage_from_iteration=0,
                training_iterations=0, distinct_by_street={
                    s: dict(once=counts[s]["new_rows"]-counts[s]["repeat_rows"],
                            repeated=counts[s]["repeat_rows"], updated=counts[s]["updated_rows"])
                    for s in STREETS}, postflop_groups=groups, snapshot_count=0,
                index_width_native=ROWS.itemsize, index_width_compact=packed_width,
                scope="Full rows/arena scan. Byte counts are occupied record payload in each format, "
                      "excluding shared directories, statistics, and filesystem overhead. Repacking "
                      "and rebuilding offsets would be required for space to be reclaimed. Aggregate "
                      "street totals are available; individual row keys do not encode a readable street. "
                      "Update means a main-CFR regret counter ever changed. Raw regrets are separate "
                      "from formally exported average probabilities.",
                elapsed_seconds=time.perf_counter()-began)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "compact", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    result = census(args.source, args.compact)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("x", encoding="utf-8") as out:
        json.dump(result, out, indent=2)
    print(json.dumps(result))
