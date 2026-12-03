"""Compare checkpoint schedules on the same frozen 20k checkpoint, then test recovery."""
import argparse
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from verification.zoom8_selfplay import live_training as live
from verification.zoom8_selfplay.checkpoint_cycle_bench import admit_next_cycle, digest, measure
from verification.zoom8_selfplay.growth50k_audit import wide_header
from verification.zoom8_selfplay.timed_checkpoint_smoke import stage

SOURCE = live.OUTPUTS / "zoom8-history-validation-1796221423564348500/deterministic-wide-disk/manifest-20000.json"
SOURCE_SHA = "a650ff754fe99e8c4174a38085a084c1693e7b4f80f1a12d9fbfad6317868570"
MODES = ("timer", "fold", "eight")


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")


def expected_saves(mode, start, end):
    if mode == "fold":
        return list(range((start // 10_000 + 1) * 10_000, end, 10_000)) + [end]
    if mode == "eight":
        return list(range(start + 4_000, end, 4_000)) + [end]
    return [end]


def inspect_save(parent, directory, boundary):
    saved = live.read(directory / f"manifest-{boundary}.json")
    previous = parent["completed_boundary"]
    if (saved["last_session"]["resume_from"] != previous or saved["completed_boundary"] != boundary
            or saved["parent_raw_sha256"] != parent["raw_proofs"][str(previous)]["sha256"]
            or saved["game"] != parent["game"] or saved["seed"] != 11):
        raise ValueError("saved checkpoint has the wrong model or parent")
    records = [saved["raw_proofs"][str(boundary)], saved["post_sums"], saved["storage_archive"]]
    files = [Path(r["path"]) for r in records]
    for path, record in zip(files, records):
        if not path.parent.samefile(directory / f"checkpoint-{boundary}") or digest(path) != record["sha256"]:
            raise ValueError(f"saved payload failed independent verification: {path}")
    if wide_header(files[1])[0] != boundary // 10_000 or len(saved["snapshots"]) != boundary // 1000:
        raise ValueError("incorrect average count after saving")
    return saved, dict(boundary=boundary, parent=previous, raw_sha256=records[0]["sha256"],
                       sums_sha256=records[1]["sha256"], history_sha256=records[2]["sha256"],
                       raw_and_sums_bytes=sum(f.stat().st_size for f in files[:2]))


def run_arm(exe, source, case, mode, end, workers, directory, output):
    stage(source, directory)
    parent = live.read(source)
    start = parent["completed_boundary"]
    boundaries = expected_saves(mode, start, end)
    budget = live.continuous_budget()
    arena, index = parent["runtime_allocation_slots"], parent["runtime_index_max_infosets"]
    if (12*arena + 16*max(16, index*10//7) + 4*live.GIB > budget or
            shutil.disk_usage(directory).free < 50*live.GIB + len(boundaries)*live.checkpoint_disk_reserve(parent)):
        raise RuntimeError("insufficient safe RAM or disk capacity")
    command = [str(exe), "--resume", "--temporal", "--disk-history", "--rolling", "--buckets", str(live.BUCKETS),
               "--out-dir", str(directory), "--seed", "11", "--target", str(end), "--threads", str(workers),
               "--allocation-slots", str(arena), "--index-infosets", str(index), "--live-memory-bytes", str(budget),
               "--seconds", "900", "--live-stop", str(directory/"STOP"), "--resident-ack", str(directory/"ack.json")]
    command += (["--resident-checkpoint-every", "4000"] if mode == "eight" else
                ["--resident-checkpoint-seconds", "1800"])
    if mode == "fold":
        command.append("--checkpoint-on-postflop-average")

    previous = parent
    def acknowledge(event):
        nonlocal previous
        admit_next_cycle(event, directory, directory/"ack.json", previous)
        previous = live.read(directory / f"manifest-{event['boundary']}.json")

    measured = measure(command, output/case, start, end, acknowledge)
    log = output / f"{case}.jsonl"
    events = [json.loads(line) for line in log.read_bytes().splitlines()]
    actual = [e["boundary"] for e in events if e.get("event") == "live-checkpoint"]
    folds = [e["boundary"] for e in events if e.get("event") == "batch-profile" and e["average_fold_s"] > 0]
    frames = [e["boundary"] for e in events if e.get("event") == "incremental-history-frame"]
    if (actual != boundaries or frames != list(range(start+1000, end+1, 1000))
            or folds != list(range((start//10_000+1)*10_000, end+1, 10_000))):
        raise ValueError(f"unexpected boundaries {actual}, folds {folds} or frames {frames}")
    saves = []
    for boundary in actual:
        parent, receipt = inspect_save(parent, directory, boundary)
        saves.append(receipt)
    if parent != live.read(directory / "manifest.json") or parent["runtime_workers"] != workers:
        raise ValueError("final checkpoint publication mismatch")
    additions = [record for record in live.read(parent["storage_archive"]["path"])["chunks"]
                 if Path(record["path"]).parent.samefile(directory / "history-parts")]
    for chunk in additions:
        if digest(Path(chunk["path"])) != chunk["sha256"]:
            raise ValueError("new history segment checksum mismatch")
    return dict(name=case, mode=mode, workers=workers, start=start, end=end, saves=saves,
                total_raw_and_sums_bytes=sum(row["raw_and_sums_bytes"] for row in saves),
                new_history_pack_bytes=sum(x["bytes"] for x in additions), postflop_folds=folds,
                preflop_frames=len(frames), source_sha256=digest(source),
                nodes=[e["native_nodes_local"] for e in events if e.get("event") == "growth-boundary"][-1],
                measured=measured)


def run(exe, scratch, output):
    source = SOURCE.resolve()
    exe, scratch, output = exe.resolve(), scratch.resolve(), output.resolve()
    if not scratch.is_relative_to((ROOT/"experiments/generated").resolve()) or digest(source) != SOURCE_SHA:
        raise ValueError("use a private scratch directory and the frozen checkpoint")
    scratch.mkdir(exist_ok=False, parents=True)
    output.mkdir(exist_ok=False, parents=True)
    receipt = dict(executable_sha256=digest(exe), start_manifest_sha256=SOURCE_SHA,
                   order=list(MODES + MODES[::-1]), runs=[], deterministic=[])
    for i, mode in enumerate(receipt["order"], 1):
        with TemporaryDirectory(dir=scratch) as tmp:
            name = f"{i}-{mode}"
            row = run_arm(exe, source, name, mode, 52_000, 20, Path(tmp)/name, output)
            receipt["runs"].append(row)
            write(output/"results.json", receipt)
            print(name, row["measured"]["wall_seconds"], flush=True)
    with TemporaryDirectory(dir=scratch) as tmp:
        base = Path(tmp)
        for mode in ("timer", "fold"):
            name = "single-" + mode
            receipt["deterministic"].append(run_arm(exe, source, name, mode, 31_000, 1, base/name, output))
        mid = base/"single-fold/manifest-30000.json"
        receipt["deterministic"].append(run_arm(exe, mid, "single-restart", "fold", 31_000, 1,
                                                 base/"single-restart", output))
        final = [r["saves"][-1] for r in receipt["deterministic"]]
        for key in ("raw_sha256", "sums_sha256"):
            if len({r[key] for r in final}) != 1:
                raise ValueError(f"single-worker strategy mismatch: {key}")
    if digest(source) != SOURCE_SHA or digest(exe) != receipt["executable_sha256"]:
        raise ValueError("immutable input changed")
    receipt["single_worker_raw_and_sums_equal_after_restart"] = True
    write(output/"results.json", receipt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("exe", "scratch", "output"):
        parser.add_argument(name, type=Path)
    run(**vars(parser.parse_args()))
