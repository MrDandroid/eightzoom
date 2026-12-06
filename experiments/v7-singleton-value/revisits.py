"""Look forward from an earlier real checkpoint without running any training."""
import argparse
import hashlib
import json
import struct
from pathlib import Path

import numpy as np

STREETS = ("flop", "turn", "river")
ROW = np.dtype([("key", "<u8"), ("offset", "<u8"), ("actions", "u1"), ("preflop", "u1")])
PAGE_SLOTS = 32768


def bytes_digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def flags(checkpoint, marker, prefix_slots):
    path = checkpoint / "v7-street-stats.bin"
    if bytes_digest(path) != marker["street_stats_sha256"]:
        raise ValueError("Unverified visit flags")
    dest = bytearray()
    with path.open("rb") as f:
        magic, iteration, epoch, unknown, rows, slots = struct.unpack("<8s5Q", f.read(48))
        if (magic, iteration, epoch, unknown, rows, slots) != (
            b"V7STAT01", marker["iteration"], 0, 0, marker["infosets"], marker["slots"]
        ):
            raise ValueError("Incompatible visit flags")
        f.read(16 * 8)
        for start in range(0, prefix_slots, PAGE_SLOTS):
            length = ((min(slots - start, PAGE_SLOTS) + 31) // 32) * 8
            tag = f.read(1)
            if tag not in (b"\x00", b"\x01"):
                raise ValueError("Invalid page tag")
            part = f.read(length) if tag == b"\x01" else bytes(length)
            if len(part) != length:
                raise ValueError("Truncated statistics")
            dest.extend(part)
    return np.frombuffer(dest, dtype=np.uint8)


def count(old, new):
    a, b = [json.loads((p / "complete.json").read_bytes()) for p in (old, new)]
    assert a["seed"] == b["seed"] == 11 and a["iteration"] == 760237 and b["iteration"] == 2571670
    assert a["config_sha256"] == b["config_sha256"]
    before, after = [flags(p, m, a["slots"]) for p, m in ((old, a), (new, b))]
    cells = np.zeros((2, 2, 2), dtype=np.int64)
    covered = 0
    with (old / "blueprint.bin").open("rb") as f:
        magic, rows, slots = struct.unpack("<8sQQ", f.read(24))
        assert (magic, rows, slots) == (b"PLBP4\0\0\0", a["infosets"], a["slots"])
        for start in range(0, rows, 524288):
            n = min(rows - start, 524288)
            data = np.frombuffer(f.read(n * ROW.itemsize), dtype=ROW, count=n)
            offset = data["offset"]
            assert int(offset.max()) < slots and np.all(data["preflop"] <= 1)
            index, shift = offset >> 2, ((offset & 3) * 2).astype(np.uint8)
            old_flag = (before[index] >> shift) & 3
            new_flag = (after[index] >> shift) & 3
            if np.any((old_flag & new_flag) != old_flag):
                raise ValueError("A cumulative flag disappeared")
            code = (data["preflop"] * 4 + (old_flag & 1) * 2 + (new_flag & 1))
            cells += np.bincount(code, minlength=8).reshape(2, 2, 2)
            covered += n
    old_post_once = sum(a["street_stats"][s]["new_rows"] - a["street_stats"][s]["repeat_rows"] for s in STREETS)
    old_pf_once = a["street_stats"]["preflop"]["new_rows"] - a["street_stats"]["preflop"]["repeat_rows"]
    assert covered == a["infosets"] and cells[0, 0].sum() == old_post_once and cells[1, 0].sum() == old_pf_once
    return dict(training_iterations=0, start=a["iteration"], end=b["iteration"], old_rows_checked=covered,
                old_post_singletons=old_post_once, revisited_post_singletons=int(cells[0, 0, 1]),
                revisited_post_rate=float(cells[0, 0, 1] / old_post_once),
                old_pre_singletons=old_pf_once, revisited_pre_singletons=int(cells[1, 0, 1]),
                baseline_checkpoint=a["checkpoint_sha256"], end_checkpoint=b["checkpoint_sha256"],
                meaning="Ever revisited during the observed subsequent training interval. No inference about later visits or value.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for k in ("old", "new", "out"):
        parser.add_argument(k, type=Path)
    args = parser.parse_args()
    result = count(args.old, args.new)
    with args.out.open("x", encoding="utf8") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result))
