"""Verify one shared 20-thread legacy checkpoint and two ordered continuations.

Requires Python 3.14. The independent reader reconstructs PLBP4 from V7COL1.
Physical index order may vary. Stable arena offsets identify action positions
and must also match because the averaging sidecars use them as addresses.
"""
from array import array
import argparse
from compression import zstd
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys


BUCKETS = Path("E:/eightzoom/data/eightzoom-real-v1-20261124/buckets-200")
ORIGIN, HORIZON, TARGETS = 10048, 138240, (12032, 20032)
MAGIC, TAG = b"PLBP4\0\0\0", b"V7COL1\0\0"
SIDE = {"snapshots.sum": "snapshot_sha256", "preflop-fill.bin": "preflop_fill_sha256",
        "v7-street-stats.bin": "street_stats_sha256"}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def decode(encoded):
    """Undo the optional byte planes, then each block's modular key differences."""
    data = bytearray(zstd.decompress(encoded))
    magic, count, used = struct.unpack_from("<8sQQ", data)
    assert magic == TAG and len(data) == 24 + count * 18 + used * 4
    data[:8] = MAGIC
    for start in range(0, count, 65536):
        rows = min(count - start, 65536)
        lo = 24 + 18 * start
        end = lo + 18 * rows
        planes = data[lo:end]
        for j in range(18):
            data[lo+j:end:18] = planes[j*rows:(j+1)*rows]
        previous = 0
        for pos in range(lo, end, 18):
            previous = (previous + struct.unpack_from("<Q", data, pos)[0]) % (1 << 64)
            struct.pack_into("<Q", data, pos, previous)
    return data


def compare(a, b):
    """Check every key, width, flag, stable offset and signed 32-bit cell."""
    magic, count, used = struct.unpack_from("<8sQQ", a)
    assert magic == MAGIC and count and a[:24] == b[:24]
    end = 24 + 18 * count
    assert len(a) == len(b) == end + 4 * used
    keys = array("Q", [0]) * used
    shapes = bytearray(used)
    cells = actions = 0
    for k, off, width, avg in struct.iter_unpack("<QQBB", memoryview(a)[24:end]):
        assert k & 1 and 1 <= width <= 8 and avg in (0, 1) and not keys[off]
        assert off + width * (1 + avg) <= used
        keys[off] = k
        shapes[off] = 2 * width + avg
        actions += width
        cells += width * (1 + avg)
    assert cells == used
    boundary = 0
    for _ in range(count):
        shape = shapes[boundary]
        assert shape
        boundary += (shape // 2) * (1 + (shape & 1))
    assert boundary == used
    for k, off, width, avg in struct.iter_unpack("<QQBB", memoryview(b)[24:end]):
        assert k and keys[off] == k and avg <= 1 and shapes[off] == width * 2 + avg, (k, off)
        keys[off] = 0  # exactly one match for this row
    assert memoryview(a)[end:] == memoryview(b)[end:], "action values differ"
    return {"keys": count, "actions": actions, "cells": used, "identical_bytes": a == b}


def manifest(cp):
    return json.loads((cp / "complete.json").read_bytes())


def audit_pair(left, right):
    old, new = manifest(left), manifest(right)
    for key in ("iteration", "infosets", "slots", "stage_iterations", "stage_nodes",
                "visits_by_street", "regret_update_calls_by_street", "base_average_trigger_calls",
                "snapshot_count", "last_snapshot_iteration", "street_stats", "config_sha256"):
        assert old[key] == new[key], key
    assert new["checkpoint_encoding"] == "zstd-deferred-1"
    assert not old["collisions"] and not new["collisions"]
    a = (left / "blueprint.bin").read_bytes()
    encoded = (right / "blueprint.bin.zst").read_bytes()
    assert digest(encoded) == new["checkpoint_storage_sha256"]
    b = decode(encoded)
    assert digest(a) == old["checkpoint_sha256"] and digest(b) == new["checkpoint_sha256"]
    result = compare(a, b)
    del a, b
    for name, field in SIDE.items():
        raw = (left / name).read_bytes()
        assert raw == (right / name).read_bytes() and digest(raw) == old[field] == new[field], field
        result[field] = old[field]
    result.update(iteration=new["iteration"], snapshots=new["snapshot_count"],
                  triggers=new["base_average_trigger_calls"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "exe", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--buckets", type=Path, default=BUCKETS)
    opt = parser.parse_args()
    out = opt.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    src, ref, test = (out / name for name in ("legacy", "reference", "deferred"))
    old, new, buckets = (p.resolve(strict=True) for p in (opt.baseline, opt.exe, opt.buckets))
    env = {k: v for k, v in os.environ.items() if not k.startswith(("ATTR_", "ZOOM8_"))}
    env.update(ZOOM8_ZSTD_PYTHON=sys.executable, ZOOM8_BUCKETS=str(buckets),
               ZOOM8_STORE_GB="0.72", ZOOM8_INDEX_GB="0.32", ZOOM8_ARENA_GB="0.40")

    def cli(tag, exe, args, candidate=False, workers=1):
        if shutil.disk_usage(out).free < 50 << 30:
            raise RuntimeError("disk reserve")
        options = dict(env, ZOOM8_THREADS=str(workers), RAYON_NUM_THREADS=str(workers))
        if candidate:
            options.update(ZOOM8_V7_DEFERRED="1", ZOOM8_CHECKPOINT_ZSTD="1")
        with (out / (tag + ".log")).open("xb") as log:
            subprocess.run([exe, *map(str, args)], env=options, stdout=log,
                           stderr=subprocess.STDOUT, check=True, timeout=180)

    def export(cp, exe, candidate):
        name = f"{cp.parent.name}-{cp.name}"
        output = out / (name + ".bin")
        cli("export-" + name, exe, ["export-average", cp, output], candidate, 20)
        raw = output.read_bytes()
        meta = json.loads(Path(str(output) + ".export.json").read_bytes())
        assert digest(raw) == meta["policy_sha256"]
        return raw

    src.mkdir()
    cli("init", old, ["init-mixed-v7", src / "config.json", buckets, 11, HORIZON, 20, "0.72"], workers=20)
    cli("source", old, ["train-v7-timed", src, ORIGIN], workers=20)
    origin = src / f"checkpoint-{ORIGIN}"
    base = manifest(origin)
    assert base["runtime_threads"] == 20 and base["base_average_trigger_calls"] and base["snapshot_count"]
    for dest in (ref, test):
        dest.mkdir()
        shutil.copyfile(src / "config.json", dest / "config.json")
        shutil.copytree(origin, dest / origin.name)
    results = {"baseline": digest(old.read_bytes()), "candidate": digest(new.read_bytes()),
               "origin": ORIGIN, "origin_sha256": base["checkpoint_sha256"], "steps": []}
    for target in (ORIGIN, *TARGETS):
        name = f"checkpoint-{target}"
        if target == ORIGIN:
            row = {"iteration": target, "snapshots": base["snapshot_count"]}
        else:
            cli(f"reference-{target}", old, ["train-v7-timed", ref, target])
            cli(f"deferred-{target}", new, ["train-v7-timed", test, target], True)
            row = audit_pair(ref / name, test / name)
            assert row["snapshots"] > results["steps"][-1]["snapshots"]
        row["export"] = compare(export(ref / name, old, False), export(test / name, new, True))
        reference = out / f"reference-{name}.bin"
        verified = out / f"verified-{name}.bin"
        cli("verify-" + name, new, ["verify-average-export", test / name, reference, verified], True, 20)
        row["ordered_policy_sha256"] = digest(verified.read_bytes())
        assert row["ordered_policy_sha256"] == digest(reference.read_bytes())
        results["steps"].append(row)
        (out / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(json.dumps(row), flush=True)
    assert results["steps"][-1]["triggers"] > 0
    assert digest((origin / "blueprint.bin").read_bytes()) == base["checkpoint_sha256"]


if __name__ == "__main__":
    main()
