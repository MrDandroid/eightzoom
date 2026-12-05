"""Compare first access to fresh, unbuffered copies on Windows without purging its cache.

Each destination is used once. No file-content read of that destination precedes
the timed replay. Disk counters refer to the whole E: volume. The database still
fits within physical RAM; this is a first-access test, not sustained over-RAM I/O.
"""
import argparse
import ctypes
from ctypes import wintypes
import json
from pathlib import Path
import subprocess
import sys
import time

from growing_scale_control import BACKGROUND, verify_replay
from legal_replay import check_capacity
from run import digest, write_result
from windows_metrics import disk_snapshot, Monitor, volume_io


def clone_closed(template, destination):
    sources = sorted(p for p in template.rglob("*") if p.is_file() and p.name != "owner.lock")
    if not sources or any(p.name.endswith(("-journal", "-wal", "-shm")) for p in sources):
        raise ValueError("A closed, checkpointed template is required")
    copy = ctypes.WinDLL("kernel32", use_last_error=True).CopyFileExW
    copy.argtypes = [wintypes.LPCWSTR, wintypes.LPCWSTR, ctypes.c_void_p, ctypes.c_void_p,
                     ctypes.c_void_p, wintypes.DWORD]
    copy.restype = wintypes.BOOL
    inventory = {}
    for source in sources:
        rel = source.relative_to(template)
        target = destination / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        fingerprint = digest(source)
        # COPY_FILE_NO_BUFFERING | COPY_FILE_FAIL_IF_EXISTS
        if not copy(str(source), str(target), None, None, None, 0x1001):
            raise ctypes.WinError(ctypes.get_last_error())
        if target.stat().st_size != source.stat().st_size:
            raise ValueError("Short unbuffered copy")
        inventory[str(rel)] = {"bytes": target.stat().st_size, "source_sha256": fingerprint}
    return inventory


def measure(arm, template, input_dir, output, exe, page_cache_mib):
    if arm == "native" and (exe is None or not exe.is_file()):
        raise ValueError("Supply the native replay executable")
    if page_cache_mib is not None and (arm != "native" or page_cache_mib < 1):
        raise ValueError("Page cache overrides apply only to native replay")
    output.mkdir(parents=True, exist_ok=False)
    db = output / "db"
    db.mkdir()
    monitor = Monitor(db).start()
    try:
        check_capacity(monitor)
        files = clone_closed(template, db)
        check_capacity(monitor)
        before = volume_io(db)
        started = time.perf_counter()
        if arm == "sqlite":
            subprocess.run([sys.executable, "-B", Path(__file__).with_name("growing_bench.py"),
                            input_dir, output, "--phase", "replay", "--batch", "256"], check=True)
        else:
            from native_binary_bench import guarded, json_result
            args = [exe, "replay", db, input_dir]
            if page_cache_mib is not None:
                args.extend(["--page-cache-mib", str(page_cache_mib)])
            process = guarded(args, db, output / "writer.log")
            raw = json_result(output / "writer.log")
        wall = time.perf_counter() - started
        after = volume_io(db)
    finally:
        usage = monitor.stop()
    check_capacity(monitor)
    if arm == "sqlite":
        replay = json.loads((output / "replay.json").read_text(encoding="utf8"))
        peak_ws = replay["resources"]["peak_working_set_bytes"]
        halves = replay["halves"]
        visits = sum(h["work"]["result"]["visits"] for h in halves)
        work = sum(h["work"]["seconds"] for h in halves)
        save = sum(h["checkpoint"]["seconds"] for h in halves)
        verify_replay(output, input_dir)
        verified = json.loads((output / "verify-scale.json").read_text(encoding="utf8"))
    else:
        peak_ws = process["peak_working_set_bytes"]
        if page_cache_mib is not None and raw["page_cache_mib"] != page_cache_mib:
            raise ValueError("Benchmark process did not apply requested page cache")
        write_result(output / "replay.json", raw)
        visits, work, save = raw["visits"], raw["work_s"], raw["save_s"]
        from native_binary_bench import native_verify
        native_verify(exe, output, input_dir, BACKGROUND)
        verified = json.loads((output / "native-verify.json").read_text(encoding="utf8"))
    for filename, recorded in files.items():
        if recorded["source_sha256"] != digest(template / filename):
            raise ValueError("Template changed during the run")
    result = dict(arm=arm, source=str(template), files=files, visits=visits, work_s=work, save_s=save,
                  page_cache_mib=page_cache_mib, process_peak_ws_bytes=peak_ws,
                  durable_visits_per_s=visits / (work + save), open_to_close_wall_s=wall,
                  volume_delta={k: after[k] - before[k] for k in ("read_bytes", "write_bytes",
                                "read_count", "write_count") if k in before and k in after},
                  initial_copy_flags="NO_BUFFERING|FAIL_IF_EXISTS", verified=verified,
                  db_closed=disk_snapshot(db), directory_peak_bytes=usage["peak_sampled_allocated_bytes"])
    write_result(output / "first-touch.json", result)
    print(arm, result["durable_visits_per_s"], result["volume_delta"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("arm", choices=("sqlite", "native"))
    cli.add_argument("template", type=Path)
    cli.add_argument("input", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--exe", type=Path)
    cli.add_argument("--page-cache-mib", type=int)
    args = cli.parse_args()
    measure(args.arm, args.template.resolve(), args.input.resolve(), args.output.resolve(), args.exe,
            args.page_cache_mib)
