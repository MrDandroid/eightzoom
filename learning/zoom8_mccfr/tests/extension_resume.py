"""Integration regression: one-thread child resumed across a real V6 snapshot boundary.

Run with EXE BUCKETS NEW_OUTPUT_DIRECTORY. Only uses a fresh 1,000-iteration fixture.
"""
import hashlib
import json
import os
import struct
import subprocess
import sys
from pathlib import Path


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def evidence(checkpoint):
    with (checkpoint / "blueprint.bin").open("rb") as raw:
        magic, count, slots = struct.unpack("<8sQQ", raw.read(24))
        assert magic == b"PLBP4\0\0\0"
        index = sorted(struct.iter_unpack("<QQBB", raw.read(18 * count)))
        arena = raw.read()
        assert len(arena) == 4 * slots
    return (index, arena, digest(checkpoint / "snapshots.sum"), digest(checkpoint / "preflop-fill.bin"))


def main(exe, buckets, output):
    output.mkdir()
    env = {key: val for key, val in os.environ.items() if not key.upper().startswith("ZOOM8_")}
    env.update(RAYON_NUM_THREADS="1", ZOOM8_BUCKETS=str(buckets))
    def run(label, args, expected=True):
        with (output / f"{label}.log").open("x", encoding="utf8") as log:
            process = subprocess.run([str(exe), *map(str, args)], env=env, stdout=log,
                                     stderr=subprocess.STDOUT, timeout=180)
        assert (process.returncode == 0) == expected, (label, process.returncode)

    config, parent = output / "setup.json", output / "parent"
    run("init", ["init-mixed-v6", config, buckets, 6719, 1000, 1, .3])
    run("parent", ["train", config, parent, 1000, 150])
    source = parent / "checkpoint-1000"
    identities = {p: digest(p) for p in source.iterdir()}
    policy = output / "known.bin"
    run("export", ["export-average", source, policy])
    branches = [output / "single", output / "split"]
    for branch in branches:
        run(f"prepare-{branch.name}", ["prepare-extension", source, branch, 1500])
        assert (branch / "config.json").read_bytes() == (parent / "config.json").read_bytes()
        reproduced = output / (branch.name + "-zero.bin")
        run(f"zero-{branch.name}", ["verify-extension-zero", branch, policy, reproduced])
        assert reproduced.read_bytes() == policy.read_bytes()
    a,b = branches
    run("ordinary-limit", ["train", config, b, 1200, 150], False)
    run("extension-limit", ["train-extension", b, 1501, 150], False)
    run("full", ["train-extension", a, 1500, 150])
    run("first-snapshot", ["train-extension", b, 1200, 150])
    first = json.loads((b / "checkpoint-1200/complete.json").read_bytes())
    assert (first["snapshot_count"], first["last_snapshot_iteration"]) == (3, 1200)
    manifest = b / "extension.json"
    saved = manifest.read_bytes()
    edited = json.loads(saved)
    edited["target_iteration"] = 1501
    manifest.write_text(json.dumps(edited), encoding="utf8")
    run("lineage-damage", ["train-extension", b, 1501, 150], False)
    manifest.write_bytes(saved)
    run("resume", ["train-extension", b, 1500, 150])
    data = lambda root: json.loads((root / "checkpoint-1500/complete.json").read_bytes())
    for branch in branches:
        marker = data(branch)
        assert marker["extension_sha256"] == digest(branch / "extension.json")
        assert marker["snapshot_count"] == 4 and marker["last_snapshot_iteration"] == 1400
        assert marker["iteration"] == 1500 and not marker["full"] and marker["collisions"] == 0
    assert evidence(a / "checkpoint-1500") == evidence(b / "checkpoint-1500")
    assert all(digest(p) == d for p, d in identities.items())
    report = {"fixture_seed": 6719, "parent":1000, "split":1200, "target":1500,
              "threads":1, "zero_step_equal":True, "parent_hashes_preserved":True,
              "raw_regrets_preflop_counts_fill_and_snapshots_equal":True,
              "out_of_plan_and_corrupt_lineage_rejected":True}
    (output / "proof.json").write_text(json.dumps(report,indent=2),encoding="utf8")
    print(json.dumps(report))


if __name__ == "__main__":
    main(*(Path(arg).resolve() for arg in sys.argv[1:]))
