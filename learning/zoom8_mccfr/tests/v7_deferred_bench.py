"""Windows V7, paired short storage benchmark. Each run starts in a new directory.

The training interval includes the scheduled average fold, excludes checkpointing
and initialization. The process interval includes both. Peak working set is the
trainer process only, excluding the external compressor. Different thread schedules
make this a performance check, not an equality oracle.
"""
import argparse
import ctypes as ct
import hashlib
import json
import msvcrt
import os
from pathlib import Path
import shutil
import subprocess
import threading
import time
import tempfile


BUCKETS = Path("E:/eightzoom/data/eightzoom-real-v1-20261124/buckets-200")
TARGET, HORIZON, THREADS = 32_768, 414_720, 20
GIB = 1 << 30
KERNEL = ct.WinDLL("kernel32", use_last_error=True)
PSAPI = ct.WinDLL("psapi", use_last_error=True)
U32, U64, SIZE = ct.c_uint32, ct.c_uint64, ct.c_size_t


class Memory(ct.Structure):
    _fields_ = [("size", U32), ("load", U32), ("physical", U64),
                ("available", U64), ("other", U64 * 5)]


class Counters(ct.Structure):
    _fields_ = [("size", U32), ("faults", U32), ("peak", SIZE),
                ("working", SIZE), ("other", SIZE * 6)]


class FileStandardInfo(ct.Structure):
    _fields_ = [("allocated", U64), ("length", U64), ("links", U32),
                ("deleting", ct.c_byte), ("directory", ct.c_byte)]


def available():
    mem = Memory(ct.sizeof(Memory))
    if not KERNEL.GlobalMemoryStatusEx(ct.byref(mem)):
        raise ct.WinError(ct.get_last_error())
    return mem.available


def memory(proc):
    counters = Counters(ct.sizeof(Counters))
    if not PSAPI.GetProcessMemoryInfo(ct.c_void_p(int(proc._handle)), ct.byref(counters), counters.size):
        raise ct.WinError(ct.get_last_error())
    return counters


def disk(path):
    # NTFS allocation size, not logical end-of-file or whole volume free-space delta.
    info = FileStandardInfo()
    with open(path, "rb") as f:
        handle = ct.c_void_p(msvcrt.get_osfhandle(f.fileno()))
        if not KERNEL.GetFileInformationByHandleEx(handle, 1, ct.byref(info), ct.sizeof(info)):
            raise ct.WinError(ct.get_last_error())
    return {"allocated": info.allocated, "bytes": info.length, "links": info.links}


def guard(path, deadline):
    remaining = available()
    if remaining < 4 * GIB or shutil.disk_usage(path).free < 50 * GIB or time.monotonic() >= deadline:
        raise RuntimeError("resource or time limit reached")
    return remaining


def measure(exe, run, env, log, deadline):
    low = guard(run, deadline)
    marks, events = {}, []
    started = time.monotonic()
    with subprocess.Popen([exe, "train-v7-timed", run, str(TARGET)], env=env,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as proc:
        def reader():
            with log.open("xb") as f:
                for line in proc.stdout:
                    t = time.monotonic() - started
                    f.write(line)
                    f.flush()
                    try:
                        row = json.loads(line)
                    except (ValueError, UnicodeError):
                        continue
                    if row.get("phase") == "restored":
                        marks["start"] = t
                    if row.get("phase") == "checkpoint_stage" and row["step"] == "prepare":
                        marks["save"] = t
                    if "finished_at" in row:
                        marks["end"] = t
                    events.append(row)

        worker = threading.Thread(target=reader)
        worker.start()
        peak = active_peak = 0
        try:
            while proc.poll() is None:
                low = min(low, guard(run, deadline))
                try:
                    counters = memory(proc)
                except OSError:
                    if proc.poll() is not None:
                        break
                    raise
                peak = max(peak, counters.peak)
                if "start" in marks and "save" not in marks:
                    active_peak = max(active_peak, counters.working)
                time.sleep(0.04)
        finally:
            if proc.poll() is None:
                proc.kill()
            proc.wait()
            worker.join()
    if proc.returncode or not events or events[-1].get("reason") != "target":
        raise RuntimeError(f"short run did not reach its target, inspect {log}")
    training = marks["save"] - marks["start"]
    assert events[-1]["finished_at"] == TARGET and 0 < training < marks["end"]
    return {"train_s": training, "training_ips": TARGET / training,
            "checkpoint_s": marks["end"] - marks["save"], "total_s": marks["end"],
            "overall_ips": TARGET / marks["end"], "peak_ws": peak,
            "sampled_train_peak_ws": active_peak, "min_available": low}


def run_one(opt, seed, mode, deadline):
    run = opt.out / f"{seed}-{mode}"
    run.mkdir()
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("ZOOM8_", "ATTR_")) or "PYTHON" in k or "ZSTD" in k}
    env.update(ZOOM8_THREADS=str(THREADS), RAYON_NUM_THREADS=str(THREADS),
               ZOOM8_STORE_GB="0.72", ZOOM8_INDEX_GB="0.32", ZOOM8_ARENA_GB="0.40",
               ZOOM8_BUCKETS=str(opt.buckets), ZOOM8_CHECKPOINT_ZSTD="1")
    if mode == "deferred":
        env["ZOOM8_V7_DEFERRED"] = "1"
    guard(run, deadline)
    with (run / "init.log").open("xb") as log:
        subprocess.run([opt.exe, "init-mixed-v7", run / "config.json", opt.buckets,
                        str(seed), str(HORIZON), str(THREADS), env["ZOOM8_STORE_GB"]],
                       env=env, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=60)
    row = measure(opt.exe, run, env, run / "train.log", deadline)
    cp = run / f"checkpoint-{TARGET}"
    meta = json.loads((cp / "complete.json").read_bytes())
    assert meta["seed"] == seed and meta["iteration"] == meta["stage_iterations"] == TARGET
    assert meta["runtime_threads"] == THREADS and not meta["full"] and not meta["collisions"]
    assert meta["snapshot_count"] >= 1 and meta["base_average_trigger_calls"] > 0
    encoding = "zstd-deferred-1" if mode == "deferred" else "zstd-1"
    assert meta["checkpoint_encoding"] == encoding, "storage option was not applied"
    files = {p.name: disk(p) for p in sorted(cp.iterdir()) if p.is_file()}
    assert "blueprint.bin.zst" in files and "snapshots.sum" in files
    row.update(seed=seed, mode=mode, files=files, encoding=encoding,
               cp_allocated=sum(v["allocated"] for v in files.values()),
               cp_bytes=sum(v["bytes"] for v in files.values()))
    for key in ("infosets", "slots", "stage_nodes", "snapshot_count", "runtime_batch",
                "runtime_allocated_index_gb", "runtime_allocated_arena_gb", "street_stats",
                "base_average_trigger_calls", "checkpoint_uncompressed_bytes", "config_sha256"):
        row[key] = meta[key]
    row["nodes_per_second"] = row["stage_nodes"] / row["train_s"]
    return row


def cross_read(exe, root):
    """After timing, load each 20-worker file with both in-memory layouts."""
    data = json.loads((root / "results.json").read_bytes())
    assert hashlib.sha256(exe.read_bytes()).hexdigest() == data["exe_sha256"]
    results = []
    deadline = time.monotonic() + 900
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("ZOOM8_", "ATTR_")) or k == "ZOOM8_ZSTD_PYTHON"}
    env.update(ZOOM8_THREADS="20", RAYON_NUM_THREADS="20")
    for row in data["runs"]:
        run = root / f"{row['seed']}-{row['mode']}"
        cp = run / f"checkpoint-{data['iterations']}"
        marker = json.loads((cp / "complete.json").read_bytes())
        assert marker["runtime_threads"] == 20
        guard(root, deadline)
        with tempfile.TemporaryDirectory(dir=root) as temp, (run / "readback.log").open("xb") as log:
            reference, other = (Path(temp) / name for name in ("policy.bin","other.bin"))
            for mode, args in [(0, ["export-average", cp, reference]),
                               (1, ["verify-average-export", cp, reference, other])]:
                env["ZOOM8_V7_DEFERRED"] = str(mode)
                subprocess.run([exe, *args], env=env, check=True, timeout=180,
                               stdout=log, stderr=subprocess.STDOUT)
            with reference.open("rb") as a, other.open("rb") as b:
                digest = hashlib.file_digest(a, "sha256").hexdigest()
                assert hashlib.file_digest(b, "sha256").hexdigest() == digest
            results.append(dict(seed=row["seed"], mode=row["mode"], keys=row["infosets"],
                                policy_sha256=digest))
            print("verified",row["seed"],row["mode"],row["infosets"],flush=True)
    with (root / "cross-read.json").open("x", encoding="utf-8") as dest:
        json.dump(results,dest,indent=2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="new directory, or an existing benchmark for --cross-read")
    parser.add_argument("--buckets", type=Path, default=BUCKETS)
    parser.add_argument("--cross-read", action="store_true", help="verify both loaders against an existing benchmark directory")
    parser.add_argument("--reverse", action="store_true", help="reverse A/B order for a paired second pass")
    parser.add_argument("--smoke", action="store_true", help="seed 11 pair only")
    opt = parser.parse_args()
    opt.exe = opt.exe.resolve(strict=True)
    opt.buckets = opt.buckets.resolve(strict=True)
    opt.out = opt.out.resolve()
    if opt.cross_read:
        return cross_read(opt.exe, opt.out)
    opt.out.mkdir(parents=True, exist_ok=False)
    deadline = time.monotonic() + 900
    data = {"exe_sha256": hashlib.sha256(opt.exe.read_bytes()).hexdigest(),
            "iterations": TARGET, "horizon": HORIZON, "threads": THREADS, "runs": []}
    for i, seed in enumerate([11] if opt.smoke else [11, 22, 33]):
        order = ["original", "deferred"][::1 if i % 2 == int(opt.reverse) else -1]
        for mode in order:
            row = run_one(opt, seed, mode, deadline)
            data["runs"].append(row)
            (opt.out / "results.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
            print(seed, mode, {k: row[k] for k in ("infosets", "peak_ws", "cp_allocated",
                                                   "training_ips", "overall_ips")}, flush=True)
        left, right = data["runs"][-2:]
        for field in ("config_sha256", "runtime_batch", "snapshot_count", "base_average_trigger_calls"):
            assert left[field] == right[field], field


if __name__ == "__main__":
    main()
