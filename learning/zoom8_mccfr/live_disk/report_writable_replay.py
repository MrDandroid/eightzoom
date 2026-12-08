"""Summarize the sealed disk replay before reclaiming its disposable payloads."""
import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "experiments/v7-disk-storage"))
from windows_metrics import _size

GIB = 2**30
STREETS = ("preflop", "flop", "turn", "river")


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def required(ok, message):
    if not ok:
        raise ValueError(message)


def report(folder, original, compact):
    native = read(original / "complete.json")
    if "checkpoint_encoding" in native or (original / "blueprint.bin.zst").exists():
        raise ValueError("This sealed replay verifies its original raw blueprint.bin only; compressed checkpoints are unsupported.")
    history = read(folder / "measured-history.json")
    job = read(folder / "million-run.json")
    check = read(folder / "million-verify.json")
    verified = json.loads((folder / "million-verify.child.log").read_bytes().splitlines()[-1])
    log = [json.loads(line) for line in (folder / "million-run.child.log").read_bytes().splitlines()
           if line.startswith(b"{")]
    initial = next(x for x in log if x.get("phase") == "replay_start")
    windows = [x for x in log if x.get("phase") == "replay_window"]
    sealed = read(folder / "million/replay.json")
    required(job["passed"] and check["passed"] and verified["passed"], "resource guard or verification failed")
    required(sealed == log[-1] and sealed["training_iterations"] == 0, "incomplete replay")
    equiv = sum(w["iterations_equivalent"] for w in windows)
    required(equiv == sealed["iterations_equivalent"] == 1_000_000 and sealed["threads"] == 20,
             "incomplete workload")
    required([w["number"] for w in windows] == list(range(1, sealed["windows"] + 1)), "missing window")
    required(verified["mismatches"] == 0 and verified["new_rows"] == sealed["new_rows"], "row mismatch")
    required(verified["verified_touched_rows"] == verified["new_rows"] + verified["modified_base_rows"],
             "missing verified row")
    cohort = read(folder / "cohort.json")
    required(cohort["stage_iterations"] == history["iterations"], "unrelated visit flags")
    counts = {}
    for field, truth in [("inserted", initial["source_inserts"]),
                         ("repeat_visits", initial["source_repeat_visits"]),
                         ("counter_add_requests", initial["source_regret_calls"])]:
        counts[field] = [sum(w[field][s] for w in windows) for s in range(4)]
        exact = [(n * equiv + history["iterations"] // 2) // history["iterations"] for n in truth]
        required(counts[field] == exact, "workload proportions differ from original stage")
    actual_slots = sum(w["new_slots"] for w in windows)
    required(actual_slots == sealed["new_slots"] ==
             (history["stage_new_slots"] * equiv + history["iterations"] // 2) // history["iterations"],
             "slot growth mismatch")
    files = [f for f in (folder / "million/delta").iterdir() if f.is_file()]
    sizes = [_size(f) for f in files]
    allocated = sum(s[1] for s in sizes)
    worker = sum(w["worker_seconds"] for w in windows)
    visits = sum(counts["repeat_visits"]) + sum(counts["inserted"])
    visits_old = cohort["counters"]["first_flags_old_rows"]["first_numerical_change_distinct"]
    base = read(compact / "state.json")
    required(native == base["source_marker"] and native["checkpoint_sha256"] == sealed["source_sha256"],
             "base marker changed")
    expected = {compact / "arena.i32": base["arena_sha256"],
                original / "blueprint.bin": native["checkpoint_sha256"]}
    for name, value in base["index_sha256"].items():
        expected[compact / "index" / name] = value
    for name, field in [("v7-street-stats.bin", "street_stats_sha256"),
                        ("preflop-fill.bin", "preflop_fill_sha256"), ("snapshots.sum", "snapshot_sha256")]:
        if native.get(field):
            expected.update({compact / name: native[field], original / name: native[field]})
    for file, value in expected.items():
        required(digest(file) == value, f"base payload changed: {file}")
    source_status = read(original.parent.parent / "runtime/status.json")
    required(source_status["state"] == "stopped" and source_status["iteration"] == native["iteration"],
             "formal training run has changed")
    storage = dict(sealed_ntfs_bytes=allocated, sealed_logical_bytes=sum(x[0] for x in sizes),
                   initial_delta_allocated_bytes=initial["initial_delta_bytes"],
                   net_gib_per_million=(allocated - initial["initial_delta_bytes"]) / GIB,
                   working_allocated_max_at_flushed_window_bytes=max(w["allocated_bytes"] for w in windows),
                   while_open_after_seal_bytes=sealed["sealed_allocated_bytes"],
                   previous_real_compact_gib_per_million=history["frozen_compact_normalized_gib_per_million"],
                   previous_real_native_gib_per_million=history["native_normalized_gib_per_million"])
    return dict(seed=native["seed"], formal_iteration=native["iteration"], training_iterations=0,
                million_iterations_equivalent=equiv, threads=sealed["threads"], windows=len(windows),
                verification_mismatches=verified["mismatches"], verified=verified,
                count_by_street=dict(streets=STREETS, **counts), visits=visits, new_slots=actual_slots,
                new_records=sum(counts["inserted"]), repeat_visits=sum(counts["repeat_visits"]),
                counter_update_requests=sum(counts["counter_add_requests"]),
                source_bank_keys=sum(initial["stratified_base_bank_size"]),
                historical_first_changed_old_rows_per_million=visits_old * equiv / history["iterations"],
                disk=storage, replay_seconds=job["elapsed_seconds"], cumulative_worker_seconds=worker,
                worker_equivalent_per_second=equiv / worker, total_equivalent_per_second=equiv / job["elapsed_seconds"],
                worker_visits_per_second=visits / worker, cumulative_flush_seconds=sum(w["flush_seconds"] for w in windows),
                seal_seconds=sealed["save_seconds"], verify_seconds=check["elapsed_seconds"],
                runtime_peak_working_set_bytes=job["peak_working_set_bytes"],
                min_system_available_ram_bytes=job["min_available_ram_bytes"],
                verify_peak_working_set_bytes=check["peak_working_set_bytes"], protected_files_rehashed=len(expected),
                remaining_target_iterations=300_000_000-native["iteration"],
                remaining_frozen_gib_if_historical_rate_persists=history["projected_remaining_frozen_gib_if_rate_holds"],
                free_disk_before_cleanup_bytes=shutil.disk_usage(folder).free,
                scope="Exact historical proportions for new rows, repeat visits, counter update requests, and new "
                      "slots. Existing keys are sampled from the frozen checkpoint. The limited bank reuses old rows "
                      "more often than the historical run. New keys, visit order, postflop street assignment for "
                      "sampled rows, and positive unit deltas are generated. Windows cache is uncontrolled. Poker "
                      "traversal, global discounts, sidecar updates, future average snapshots and compaction are excluded.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for arg in ("folder", "original", "compact"):
        cli.add_argument(arg, type=Path)
    args = cli.parse_args()
    measured = report(args.folder, args.original, args.compact)
    with (args.folder / "result.json").open("x", encoding="utf8") as f:
        json.dump(measured, f, ensure_ascii=False, indent=2)
    print(json.dumps(measured))
