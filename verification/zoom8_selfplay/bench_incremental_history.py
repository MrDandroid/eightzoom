"""Run isolated 1.4M history verification, speed and new-process recovery on Windows."""
import argparse
import json
from pathlib import Path
import re

from . import live_training as live
from .checkpoint_cycle_bench import digest
from .ntfs_storage import allocated_data_bytes
from .profile_mature_batches import measure_continuation


def verified_frames(events, expected_boundaries):
    checks = [e for e in events if e.get("event") == "incremental-history-verified"]
    if [e.get("boundary") for e in checks] != expected_boundaries:
        raise ValueError("missing, duplicated or unexpected frame comparison")
    for e in checks:
        if type(e.get("rows")) is not int or e["rows"] <= 0 or not re.fullmatch("[a-f0-9]{64}", e.get("sha256", "")):
            raise ValueError("invalid full-frame row count or evidence digest")
    return checks


def recorded_frames(events, expected_boundaries):
    frames = [e for e in events if e.get("event") == "incremental-history-frame"]
    if [e.get("boundary") for e in frames] != expected_boundaries or not frames or frames[0].get("full") is not True:
        raise ValueError("incomplete incremental frame receipts or missing full anchor")
    for e in frames:
        if (type(e.get("full")) is not bool or type(e.get("source_rows")) is not int
                or type(e.get("recorded_rows")) is not int or not 0 <= e["recorded_rows"] <= e["source_rows"]):
            raise ValueError("invalid incremental frame row counters")
    return frames


def experiment(executable, root, arm, iterations):
    if not (1 <= iterations <= 32_000 and iterations % 1000 == 0):
        raise ValueError("use 1,000..32,000 iterations in multiples of 1,000")
    root = root.resolve()
    if not root.is_relative_to((live.REPO/"experiments/generated").resolve()):
        raise ValueError("benchmark requires an isolated experiments/generated directory")
    protocol = live.read(live.REPO/"experiments/zoom8-resident-cycle-v1/measured/protocol.json")
    source = Path(protocol["source"])
    expected_digest = protocol["manifest_sha256"]
    shadow = arm in {"shadow", "restore"}
    flags = ["--verify-incremental-history"] if shadow else ["--legacy-full-history"] if arm == "legacy" else []
    job = root/arm
    if arm == "restore":
        speed = live.read(root/"speed/profile.json")
        if speed["source_sha256"] != expected_digest or speed["exe_sha256"] != digest(executable):
            raise ValueError("invalid parent for independent recovery")
        source = root / "speed" / f"manifest-{speed['end']}.json"
        expected_digest = speed["final_manifest_sha256"]
        iterations = 1_000
    profile = measure_continuation(executable, job, protocol, source, expected_digest, iterations,
                                   flags=flags, seconds=3600)
    final = job / f"manifest-{profile['end']}.json"
    checkpoint = live.read(final)
    if checkpoint != live.read(job/"manifest.json") or checkpoint["completed_boundary"] != profile["end"]:
        raise ValueError("native did not publish the verified generation")
    parent = live.read(source)
    if (checkpoint["parent_raw_sha256"] != parent["raw_proofs"][str(profile["start"])]["sha256"]
            or checkpoint["last_session"]["resume_from"] != profile["start"]):
        raise ValueError("parent raw training state mismatch")
    events = [json.loads(line) for line in (job/"batches.jsonl").read_bytes().splitlines()]
    boundaries = list(range(profile["start"]+1000, profile["end"]+1, 1000))
    frames = recorded_frames(events, boundaries) if arm != "legacy" else []
    if arm == "legacy" and any(e.get("event") == "incremental-history-frame" for e in events):
        raise ValueError("old recorder comparison was not isolated")
    checks = verified_frames(events, boundaries if shadow else [])
    training_files = [p for p in job.rglob("*") if p.is_file()
                      and (p.suffix in {".pack", ".bin", ".sum"} or p.name == "preflop.history.json")]
    profile.update(mode=arm, shadow_verified_frames=len(checks), final_manifest_sha256=digest(final),
                   anchor_frames=sum(e["full"] for e in frames),
                   incremental_rows=sum(e["recorded_rows"] for e in frames if not e["full"]),
                   new_history_files_bytes=sum(p.stat().st_size for p in training_files if p.suffix == ".pack"),
                   private_payloads_logical_bytes=sum(p.stat().st_size for p in training_files),
                   private_payloads_allocated_bytes=sum(allocated_data_bytes(p) for p in training_files))
    live.atomic(job/"profile.json", profile)
    print(json.dumps(profile, sort_keys=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("arm", choices=["shadow", "speed", "restore", "legacy"])
    parser.add_argument("--iterations", type=int, default=32_000)
    experiment(**vars(parser.parse_args()))
