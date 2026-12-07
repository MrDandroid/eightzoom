"""Size the restricted-route certificate against the existing server; no simulation or training."""

import argparse
import hashlib
import json
import struct
from pathlib import Path


GIB = 1024**3
HERE = Path(__file__).resolve().parent
OUTPUTS = Path("E:/eightzoom/outputs")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def account(routes, buckets, ram_bytes, disk_bytes):
    # Every endpoint included by the witness must be a decision with >=2 actions.
    rows = routes * buckets
    slots = 2 * rows
    primary = 24 + 18 * rows + 4 * slots
    min_index_slots = (rows * 20 + 16) // 17  # PackedStore stops at an 85% load.
    return {
        "buckets_per_route": buckets,
        "semantic_rows_at_least": rows,
        "resident_packed_index_alone_bytes_at_least": 12 * min_index_slots,
        "explicit_uncompressed_i32_regrets_only_bytes_at_least": 4 * slots,
        "two_native_primary_files_bytes_at_least": 2 * primary,
        "two_with_fully_covered_average_u16_payload_bytes_at_least": 2 * (primary + 2 * slots),
        "two_with_fully_covered_average_u64_payload_bytes_at_least": 2 * (primary + 8 * slots),
        "index_only_exceeds_all_ram": 12 * min_index_slots > ram_bytes,
        "two_native_primaries_exceed_available_data_disk": 2 * primary > disk_bytes,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("witness", type=Path)
    parser.add_argument("--count-field", choices=("river_routes_lower_bound", "conservative_prefixes"),
                        default="river_routes_lower_bound")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    witness = read(args.witness)
    count = int(witness[args.count_field])
    if count <= 0:
        raise ValueError("empty witness")
    hardware = read(OUTPUTS / "remote-resource-audit-20261206/hardware.json")
    config = OUTPUTS / "v7-disk-live-seed11/run/config.json"
    checkpoint = config.parent / "checkpoint-2571670"
    marker = read(checkpoint / "complete.json")
    assert hashlib.sha256(config.read_bytes()).hexdigest() == marker["config_sha256"]
    archive = checkpoint / "blueprint.bin"
    with archive.open("rb") as stream:
        magic, entries, cells = struct.unpack("<8sQQ", stream.read(24))
    assert magic == b"PLBP4\0\0\0"
    assert (entries, cells) == (marker["infosets"], marker["slots"])
    assert archive.stat().st_size == 24 + 18 * entries + 4 * cells

    card_evidence = read(HERE.parent / "generated/v7-pl-route-census-2571670/depth-ablation.json")
    assert card_evidence["source_sha256"] == marker["checkpoint_sha256"]
    assert card_evidence["reachable_bucket_ids"][3] == 200
    ram = hardware["memory"]["MemTotal"]
    disk_nominal = 2024 * GIB  # Provider console, not a fresh filesystem measurement.
    disk_available = disk_nominal - 50 * GIB
    result = {
        "scope": "Capacity for separately learnable semantic routes. No claim about traffic at any fixed iteration, profitable strategy, or a compression ratio.",
        "new_training_iterations": 0,
        "config_sha256": marker["config_sha256"],
        "witness_sha256": hashlib.sha256(args.witness.read_bytes()).hexdigest(),
        "count_field": args.count_field,
        "server": {"physical_cores": hardware["allowed_cores"], "logical_cpus": hardware["allowed_threads"],
                   "measured_ram_bytes": ram, "data_disk_provider_bytes": disk_nominal,
                   "data_disk_after_guard_bytes": disk_available, "guard_gib": 50},
        "native_calibration": {"iteration": marker["iteration"], "rows": entries, "cells": cells,
                               "actual_primary_bytes": archive.stat().st_size,
                               "actual_all_checkpoint_files_bytes": sum(p.stat().st_size for p in checkpoint.iterdir() if p.is_file()),
                               "source_sha256_from_verified_manifest": marker["checkpoint_sha256"]},
        "verified_route_lower_bound": count,
        "bounds": [account(count, b, ram, disk_available) for b in (1, 200)],
        "optimistic_max_two_action_rows": {
            "resident_index_only_all_ram": (ram // 12) * 17 // 20,
            "two_native_primaries": (disk_available - 48) // 52,
            "two_with_complete_avg_u16": (disk_available - 48) // 60,
            "two_with_complete_avg_u64": (disk_available - 48) // 84,
        },
        "omissions": ["No reserve deducted from RAM. The index lower bound excludes training values and workers.",
                      "Disk figures count native full generations without physical deduplication. Sidecars, staging, filesystem overhead and live work files are omitted.",
                      "Snapshot averages only enter full-coverage scenarios. Compressed/incremental archives have no assumed ratio.",
                      "The full ordered token sequence defines identity. An accidental hash collision would lose that distinction."],
    }
    raw = json.dumps(result, indent=2) + "\n"
    if args.output is None:
        print(raw, end="")
    else:
        args.output.write_text(raw, encoding="utf-8")


if __name__ == "__main__":
    main()
