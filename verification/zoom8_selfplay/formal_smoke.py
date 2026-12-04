"""Compare continuous and resumed formal-profile Release training using real bucket tables."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import time


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def canonical_policy(path):
    # Disk hash-table order may change on reload. Compare every indexed record,
    # its action count and the complete accumulator arena.
    data = path.read_bytes()
    magic, count, slots = struct.unpack_from("<8sQQ", data)
    end = 24 + 18 * count
    if magic != b"PLBP4\x00\x00\x00" or end + 4 * slots != len(data):
        raise ValueError("wrong checkpoint layout")
    signature = hashlib.sha256(data[:24])
    for entry in sorted(struct.iter_unpack("<QQBB", data[24:end])):
        signature.update(struct.pack("<QQBB", *entry))
    signature.update(data[end:])
    return signature.hexdigest()


def run(trainer, evaluator, buckets, dest, profile='v4'):
    trainer, evaluator, buckets = (p.resolve(strict=True) for p in (trainer, evaluator, buckets))
    dest = dest.resolve()
    dest.mkdir(parents=True, exist_ok=False)
    cfg = dest / "setup.json"
    env = {k: v for k, v in os.environ.items() if not k.startswith("ZOOM8_")}
    begin = time.monotonic()

    def execute(label, *command):
        with (dest / (label + ".log")).open("xb") as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=env, check=True)

    # The frozen horizon gives an 8,000 first fold, then one every 2,000.
    # End after the 10,000 preflop average update as well as a non-fold save.
    execute("init", trainer, "init-mixed-" + profile, cfg, buckets, "11", "115200", "1", "0.30")
    for stage, target, label in [
        ("continuous", 10500, "continuous"), ("resumed", 8511, "first"),
        ("resumed", 10500, "resume"),
    ]:
        execute(label, trainer, "train", cfg, dest / stage, str(target), "300")
    checkpoints = [dest / stage / "checkpoint-10500" for stage in ("continuous", "resumed")]
    saves = [read(cp / "complete.json") for cp in checkpoints]
    for cp, meta in zip(checkpoints, saves):
        assert meta["iteration"] == 10500 and meta["snapshot_count"] == 2
        assert meta["last_snapshot_iteration"] == 10000 and not meta["new_snapshot"]
        assert meta["collisions"] == 0 and not meta["full"]
        assert digest(cp / "blueprint.bin") == meta["checkpoint_sha256"]
        assert digest(cp / "snapshots.sum") == meta["snapshot_sha256"]
        assert canonical_policy(cp / "blueprint.bin") == canonical_policy(checkpoints[0] / "blueprint.bin")
    assert saves[0]["snapshot_sha256"] == saves[1]["snapshot_sha256"]
    for stage, cp in zip(("continuous", "resumed"), checkpoints):
        execute("export-" + stage, trainer, "export-average", cp, dest / (stage + ".bin"))
    assert canonical_policy(dest / "continuous.bin") == canonical_policy(dest / "resumed.bin")
    score = dest / "inference.jsonl"
    execute("inference", evaluator, cfg, buckets, "24", "34566847", score, dest / "resumed.bin")
    summaries = [rec for line in score.read_text(encoding="utf-8").splitlines()
                 if (rec := json.loads(line))["type"] == "summary"]
    arm = summaries[0]
    assert Path(arm["arm"]) == dest / "resumed.bin"
    assert arm["complete_hands"] == 24 * 3 * 8 and arm["accepted"]
    assert not (arm["illegal_count"] or arm["conservation_failures"] or any(arm["shape_mismatch_by_street"]))
    assert sum(arm["matched_by_street"]) > sum(arm["empty_export_weights_by_street"])
    result = dict(profile=read(cfg)["format"], trainer_sha256=digest(trainer), iterations=10500, split_at=8511,
                  first_average=8000, average_interval=2000, average_samples=2,
                  snapshot_sha256=saves[0]["snapshot_sha256"], identical_raw_and_exported_policy=True,
                  export_canonical_sha256=canonical_policy(dest / "resumed.bin"),
                  complete_verification_hands=arm["complete_hands"], illegal_actions=arm["illegal_count"],
                  settlement_errors=arm["conservation_failures"],
                  nonempty_queries_by_street=[a-b for a,b in zip(arm["matched_by_street"],
                                                                  arm["empty_export_weights_by_street"])],
                  seconds=round(time.monotonic() - begin, 3))
    (dest / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("trainer", "evaluator", "buckets", "dest"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--profile", choices=("v4", "v5", "v6"), default="v4")
    run(**vars(parser.parse_args()))
