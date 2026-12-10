"""Replay controlled V7 records across process exits. No training or self-play is executed."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import time


STREETS = ("preflop", "flop", "turn", "river")
PAYLOADS = ("blueprint.bin", "snapshots.sum", "preflop-fill.bin", "v7-street-stats.bin")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def expected_counts(batches):
    counts = {}
    for street_index, street in enumerate(STREETS):
        counts[street] = dict(
            new_rows=3 * batches,
            repeat_rows=(2 if street_index == 0 else 3) * batches,
            repeat_visits=(38 + street_index) * batches + 40 * (batches - 1),
            updated_rows=2 * batches - 1,
        )
    return counts


def history_from_identity(key, tag):
    # Invert the two odd products and right-xor operations. In the fixture
    # every bucket in the same street uses exactly the same public history.
    mask = (1 << 64) - 1
    bucket, low_bit = divmod(tag - 1, 2)
    raw = (key & ~1) | low_bit
    for shift, factor in [(31, 0x94D049BB133111EB), (27, 0xBF58476D1CE4E5B9)]:
        raw ^= raw >> shift
        raw ^= raw >> (2 * shift)
        raw = raw * pow(factor, -1, 1 << 64) & mask
    raw ^= raw >> 30
    raw ^= raw >> 60
    return raw ^ ((bucket + 1) * 0x9E3779B97F4A7C15 & mask)


def decode_rows(checkpoint, batches):
    """Independent PLBP4/PLBP5 reader and arithmetic oracle for every regret and base average."""
    data = (checkpoint / "blueprint.bin").read_bytes()
    magic, count, used = struct.unpack_from("<8sQQ", data)
    tagged = magic == b"PLBP5\0\0\0"
    assert (tagged or magic == b"PLBP4\0\0\0") and count == batches * 12
    rows = [(key, descriptor & ((1 << 46) - 1), n, avg, descriptor >> 46)
            for key, descriptor, n, avg in struct.iter_unpack("<QQBB", data[24:24 + count * 18])]
    assert len({(key, tag) for key, _, _, _, tag in rows}) == count
    histories = {}
    arena = struct.unpack(f"<{used}i", data[24 + count * 18:])
    rows.sort(key=lambda row: row[1])
    expected_offset = 0
    for i, (key, offset, n, with_avg, tag) in enumerate(rows):
        batch, j = divmod(i, 12)
        street, kind = divmod(j, 3)
        assert key & 1
        if tagged:
            assert 1 <= tag <= 510 and (tag - 1) // 2 == batch * 3 + kind
            h = history_from_identity(key, tag)
            assert histories.setdefault(street, h) == h
        else:
            assert tag == 0
        assert offset == expected_offset and with_avg == (street == 0)
        expected_offset += n * (1 + with_avg)
        increments = (20 if kind == 0 else 0) + (20 if kind < 2 and batch < batches - 1 else 0)
        assert arena[offset:offset + n] == (increments * 2,) + (0,) * (n - 1), (i, offset)
        if with_avg:
            assert arena[offset + n:expected_offset] == (0, increments) + (0,) * (n - 2)
    assert used == expected_offset
    fill = (checkpoint / "preflop-fill.bin").read_bytes()
    assert struct.unpack("<8sQQQ", fill) == (b"Z8FILL1\0", 1, rows[0][1], 31)
    snapshot = (checkpoint / "snapshots.sum").read_bytes()
    magic, folds = struct.unpack_from("<8sQ", snapshot)
    assert magic == b"PLSA1\0\0\0" and folds == 1 + (batches - 1) // 3
    lengths = struct.unpack_from(f"<{folds + 1}Q", snapshot, 16)
    assert lengths[-2] == lengths[-1] and lengths[-1] <= used
    sums = struct.unpack_from(f"<{lengths[-1]}H", snapshot, 16 + 8 * len(lengths))
    assert any(sums) and max(sums) <= 255 * folds
    return rows, arena


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, type=Path, help="Frozen V7 profile with real buckets")
    parser.add_argument("--out", required=True, type=Path, help="New artifact directory")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    profile = args.profile.resolve(strict=True)
    build = subprocess.run(
        ["cargo", "test", "--locked", "--release", "--bin", "zoom8_mccfr", "--no-run",
         "--message-format=json"], cwd=root, check=True, capture_output=True, text=True)
    executable, = [item["executable"] for line in build.stdout.splitlines()
                   if (item := json.loads(line)).get("executable") and item["profile"]["test"]
                   and item["target"]["name"] == "zoom8_mccfr"]
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    for name in ("control", "split", "arena", "corrupted"):
        folder = out / name
        folder.mkdir()
        shutil.copyfile(profile, folder / "config.json")
        (folder / ".v4-checkpoint-rotation.lock").touch()
    runtimes = {}

    def process(name, mode, expect_error=False):
        folder = out / name
        before = time.perf_counter()
        run = subprocess.run(
            [executable, "--exact", "v7_capacity_replay::fixed_records", "--ignored", "--nocapture",
             "--test-threads=1"], cwd=root,
            env={**os.environ, "ZOOM8_V7_REPLAY_MODE": mode, "ZOOM8_V7_REPLAY_DIR": str(folder)},
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=180)
        (out / f"{mode}.log").write_bytes(run.stdout)
        runtimes[mode] = round(time.perf_counter() - before, 4)
        if expect_error:
            if mode == "midbatch":
                assert run.returncode == 72 and b"six new rows" in run.stdout, run.stdout[-4000:]
            else:
                assert run.returncode != 0 and b"checksum" in run.stdout.lower(), run.stdout[-4000:]
            assert not (folder / f"result-{mode}.json").exists()
            return
        assert run.returncode == 0 and b"1 passed" in run.stdout, run.stdout[-5000:]
        result = json.loads((folder / f"result-{mode}.json").read_bytes())
        batches = result["fixture_batches_complete"]
        check = folder / result["checkpoint"]
        assert result["self_play_iterations"] == 0 and result["worker_threads"] == 20
        for street, counts in expected_counts(batches).items():
            assert counts == result["street_stats"][street], (mode, street, counts, result["street_stats"])
        assert result["street_stats"]["baseline_unclassified_rows"] == 0
        assert result["street_stats"]["coverage_from_iteration"] == 0
        decode_rows(check, batches)
        return result, check

    control, end_control = process("control", "control")
    assert control["fixture_batches_complete"] == control["fixture_target"]
    small, stop = process("split", "small")
    assert 0 < small["fixture_batches_complete"] < control["fixture_target"]
    assert small["first_batch_allowed"]
    marker = json.loads((stop / "complete.json").read_bytes())
    guard = marker["capacity_guard"]
    assert marker["checkpoint_reason"] == "capacity_checkpoint" and guard["stop_before_next_batch"]
    assert guard["rows"] >= guard["soft_index_rows"] and guard["slots"] < guard["soft_arena_slots"]
    assert not marker["new_snapshot"], "capacity must force a save even between scheduled snapshots"
    original_hashes = {k: sha(stop / k) for k in (*PAYLOADS, "complete.json")}
    unchanged, same_stop = process("split", "unchanged")
    assert unchanged["first_batch_allowed"] is False
    assert same_stop == stop and unchanged["fixture_batch_start"] == unchanged["fixture_batches_complete"]
    assert original_hashes == {k: sha(stop / k) for k in original_hashes}
    # Run the shipping CLI with this already-blocked checkpoint. An existing stop-file
    # additionally prevents even a single training iteration if capacity admission regresses.
    fail_safe = out / "do-not-train.stop"
    fail_safe.touch()
    native = subprocess.run(
        ["cargo", "run", "--locked", "--release", "--bin", "zoom8_mccfr", "--", "train",
         str(stop.parent / "config.json"), str(stop.parent), str(marker["iteration"] + 1), "1"],
        cwd=root, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=240,
        env={**os.environ, "ZOOM8_THREADS": "20", "ZOOM8_STORE_GB": "0.001",
             "ZOOM8_INDEX_GB": str(16 * 128 / 1e9), "ZOOM8_ARENA_GB": "0.0001",
             "ZOOM8_INDEX_GUARD_PCT": "65", "ZOOM8_STOP_FILE": str(fail_safe)})
    (out / "native-preflight.log").write_bytes(native.stdout)
    assert native.returncode == 0, native.stdout[-3500:]
    terminal = next(json.loads(line) for line in native.stdout.splitlines()
                    if line.startswith(b"{") and b'"finished_at"' in line)
    assert terminal["reason"] == "capacity_checkpoint" and terminal["capacity_stop_at"] == "preflight"
    assert terminal["finished_at"] == marker["iteration"] and not terminal["checkpoint_written_this_run"]
    assert original_hashes == {k: sha(stop / k) for k in original_hashes}
    damaged = out / "corrupted" / stop.name
    shutil.copytree(stop, damaged)
    sidecar = damaged / "v7-street-stats.bin"
    content = bytearray(sidecar.read_bytes())
    content[-1] ^= 1
    sidecar.write_bytes(content)
    process("corrupted", "corrupted", expect_error=True)
    published = sorted(p.name for p in stop.parent.glob("checkpoint-*"))
    process("split", "midbatch", expect_error=True)
    assert sorted(p.name for p in stop.parent.glob("checkpoint-*")) == published
    assert original_hashes == {k: sha(stop / k) for k in original_hashes}
    resumed, end_split = process("split", "resumed")
    assert resumed["fixture_batch_start"] == small["fixture_batches_complete"]
    assert resumed["fixture_batches_complete"] == control["fixture_batches_complete"]
    assert control["street_stats"] == resumed["street_stats"]
    assert decode_rows(end_split, control["fixture_target"]) == decode_rows(end_control, control["fixture_target"])
    assert len({x["process_id"] for x in (small, unchanged, resumed, control)}) == 4
    hashes = {k: [sha(end_control / k), sha(end_split / k)] for k in PAYLOADS}
    assert all(x == y for x, y in hashes.values())
    pressure, constrained = process("arena", "arena")
    arena_guard = pressure["guard"]
    assert 0 < pressure["fixture_batches_complete"] < pressure["fixture_target"]
    assert arena_guard["slots"] >= arena_guard["soft_arena_slots"] and arena_guard["rows"] < arena_guard["soft_index_rows"]
    assert json.loads((constrained / "complete.json").read_bytes())["checkpoint_reason"] == "capacity_checkpoint"
    summary = dict(
        outcome="PASS", workers=20, training_iterations_executed=0, profile_sha256=sha(profile),
        control=control, index_stop=small, unchanged_capacity_restart=unchanged, resumed=resumed,
        arena_stop=pressure, checked_all_rows_and_all_regret_and_preflop_average_cells=True,
        corrupted_street_sidecar_rejected=True, identical_final_payload_sha256=hashes,
        native_cli_same_capacity=terminal, midbatch_process_exit_preserved_checkpoint=True,
        process_seconds=runtimes, snapshot_counts=[small["snapshot_count"], control["snapshot_count"]],
        note="The iteration field of complete.json is a synthetic clock for the production snapshot schedule.")
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"PASS — 20 workers, {control['fixture_target']} record batches, {control['store_rows']} rows, "
          f"{control['slots']} cells. Results: {out / 'summary.json'}")


if __name__ == "__main__":
    main()
