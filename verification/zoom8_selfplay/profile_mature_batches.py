"""Measure the production batch operations on a private continuation of the frozen 1.4M model."""
import argparse
import json
from pathlib import Path
import shutil

from . import live_training as live
from .checkpoint_cycle_bench import digest, measure


def run(executable, output_path):
    protocol = live.read(live.REPO/"experiments/zoom8-resident-cycle-v1/measured/protocol.json")
    source = Path(protocol["source"])
    profile = measure_continuation(executable, output_path, protocol, source, protocol["manifest_sha256"], 32_000)
    live.atomic(output_path/"profile.json", profile)
    print(json.dumps(profile))


def measure_continuation(executable, output_path, protocol, source, expected_digest, iterations, flags=(), seconds=900):
    if digest(source) != expected_digest:
        raise ValueError("different starting checkpoint")
    executable_digest = digest(executable)
    manifest = live.read(source)
    geometry = protocol["capacity"]
    job = output_path.resolve()
    job.mkdir(parents=True, exist_ok=False)
    budget = live.continuous_budget()
    if (budget < geometry["planned_bytes"]
            or shutil.disk_usage(job).free < 50 * live.GIB + 2 * live.checkpoint_disk_reserve(manifest)):
        raise RuntimeError("insufficient RAM or disk for the frozen store")
    shutil.copyfile(source, job/"manifest.json")
    shutil.copyfile(source.parent/"config.json", job/"config.json")
    start = manifest["completed_boundary"]
    end = start + iterations
    cmd = [str(executable.resolve()), "--resume", "--temporal", "--disk-history", "--rolling",
           "--buckets", str(live.BUCKETS), "--out-dir", str(job), "--seed", str(manifest["seed"]),
           "--target", str(end), "--threads", str(protocol["workers"]), "--live-stop", str(job/"STOP"),
           "--live-memory-bytes", str(budget), "--seconds", str(seconds), "--resident-checkpoint-seconds", "1800",
           "--allocation-slots", str(geometry["allocation_slots"]), "--index-infosets", str(geometry["index_max_infosets"]), *flags]
    measured = measure(cmd, job/"batches", start, end)
    lines = [json.loads(line) for line in (job/"batches.jsonl").read_bytes().splitlines()]
    profiles = [r for r in lines if r.get("event") == "batch-profile"]
    batches = [r for r in lines if r.get("event") == "growth-boundary"]
    boundaries = list(range(start+1000, end+1, 1000))
    if ([r["boundary"] for r in profiles] != boundaries or [r["boundary"] for r in batches] != boundaries
            or digest(source) != expected_digest or digest(executable) != executable_digest):
        raise ValueError("incomplete phase records or altered input artifact")
    phases = {k: sum(r[k] for r in profiles) for k in ("traversal_s", "capture_s", "archive_s", "average_fold_s", "other_s")}
    final = batches[-1]
    snapshots = live.read(job / f"manifest-{end}.json")["snapshots"][-len(batches):]
    if [s["boundary"] for s in snapshots] != boundaries:
        raise ValueError("checkpoint history does not match profiled batches")
    profile = dict(start=start, end=end, workers=protocol["workers"], phases=phases, measured=measured,
                   source_sha256=expected_digest, exe_sha256=executable_digest, new_iterations=end-start,
                   full_batch_iter_s=(end-start)/measured["phases_seconds"]["training"],
                   pure_iterations_per_second=(end-start)/phases["traversal_s"], nonterminal_nodes=final["native_nodes_local"],
                   nodes_per_iteration=final["native_nodes_local"]/(end-start),
                   nonterminal_nodes_per_traversal_second=final["native_nodes_local"]/phases["traversal_s"],
                   first_frame_bytes=batches[0]["snapshot_bytes"], last_frame_bytes=final["snapshot_bytes"],
                   logical_frame_bytes=sum(r["snapshot_bytes"] for r in batches),
                   source_infosets=geometry["source_infosets"], end_infosets=final["infosets"],
                   first_profiled_preflop_source_rows=snapshots[0]["total_source_rows"],
                   last_profiled_preflop_source_rows=snapshots[-1]["total_source_rows"])
    return profile


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("output_path", type=Path)
    run(**vars(parser.parse_args()))
