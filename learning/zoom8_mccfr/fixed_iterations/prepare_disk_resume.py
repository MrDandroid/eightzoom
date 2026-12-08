"""Create an independent V7 disk-training run from an immutable native checkpoint."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

if __package__:
    from ..equal_compute.checkpoint_payload import verify_encoded_checkpoint
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from learning.zoom8_mccfr.equal_compute.checkpoint_payload import verify_encoded_checkpoint


def digest(path):
    with path.open("rb") as reader:
        return hashlib.file_digest(reader, "sha256").hexdigest()


def prepare(source, run, target, *, native=None):
    source = source.resolve(strict=True)
    run = run.resolve()
    if source.parent in run.parents or run.exists():
        raise ValueError("Choose a fresh directory outside the original run")
    marker = json.loads((source / "complete.json").read_bytes())
    cfg = json.loads((source.parent / "config.json").read_bytes())
    start = marker["iteration"]
    if (source.name != f"checkpoint-{start}" or marker["rules"] != "zoom8-mixed-depth-v7"
            or marker["rules"] != cfg["format"] or marker["seed"] != cfg["seed"]
            or marker["v7_checkpoint_schema"] != 1 or marker["full"] or marker["collisions"]
            or target <= start or (target - cfg["schedule"]["avg_after"]) // cfg["snapshot_every"] + 1 > 257):
        raise ValueError("Incompatible checkpoint, target or strategy-averaging horizon")
    encoded = verify_encoded_checkpoint(source, marker, native)
    payloads = {"v7-street-stats.bin": marker["street_stats_sha256"],
                "preflop-fill.bin": marker["preflop_fill_sha256"]}
    if encoded:
        payloads["blueprint.bin.zst"] = marker["checkpoint_storage_sha256"]
    else:
        payloads["blueprint.bin"] = marker["checkpoint_sha256"]
    if marker["snapshot_sha256"]:
        payloads["snapshots.sum"] = marker["snapshot_sha256"]
    origin_sha = digest(source / "complete.json")
    run.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(run.parent).free < 50 * 2**30 + sum((source/n).stat().st_size for n in payloads):
        raise ValueError("Insufficient disk space to make a private copy and retain 50 GiB free")
    with tempfile.TemporaryDirectory(prefix=".prepare-v7-", dir=run.parent) as tmp:
        stage = Path(tmp) / "run"
        copied = stage / source.name
        copied.mkdir(parents=True)
        for src, dst, expected in [(source / n, copied / n, sha) for n, sha in payloads.items()] + [
                (source.parent / "config.json", stage / "config.json", marker["config_sha256"]),
                (source / "complete.json", copied / "complete.json", origin_sha)]:
            with src.open("rb") as reader, dst.open("xb") as writer:
                shutil.copyfileobj(reader, writer, length=4 << 20)
                writer.flush()
                os.fsync(writer.fileno())
            if digest(dst) != expected:
                raise ValueError(f"Checkpoint checksum mismatch: {src.name}")
        lineage = dict(schema="v7-disk-resume-1", seed=cfg["seed"], start=start, target=target,
                       source_marker_sha256=origin_sha, config_sha256=marker["config_sha256"],
                       source=str(source))
        with (stage / "disk-origin.json").open("x", encoding="utf8") as out:
            json.dump(lineage, out, indent=2)
            out.flush()
            os.fsync(out.fileno())
        stage.rename(run)
    return lineage


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("target", type=int)
    parser.add_argument("--native", type=Path, help="Version-matched verifier required for compressed checkpoints")
    args = parser.parse_args()
    print(json.dumps(prepare(args.source, args.run, args.target, native=args.native), indent=2))
