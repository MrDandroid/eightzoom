"""Run an offline V7 checkpoint command with a Windows job commit limit."""
import argparse
from contextlib import closing
import ctypes as ct
from ctypes import wintypes as wt
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

import psutil

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "experiments/v7-disk-storage"))
from verification.sharingan_large.guard import JobObject
from windows_metrics import ProcessMemory, _memory

GIB = 1024**3
INTERVAL = 0.1
RAM_STOP = 5 * GIB
DISK_STOP = 50 * GIB
EXTENDED_LIMIT_INFORMATION = 9
LIMIT_PROCESS_MEMORY = 0x100
LIMIT_JOB_MEMORY = 0x200


class BasicLimits(ct.Structure):
    _fields_ = [
        ("process_time", ct.c_int64), ("job_time", ct.c_int64), ("flags", wt.DWORD),
        ("min_ws", ct.c_size_t), ("max_ws", ct.c_size_t), ("process_count", wt.DWORD),
        ("affinity", ct.c_size_t), ("priority", wt.DWORD), ("scheduling", wt.DWORD),
    ]


class ExtendedLimits(ct.Structure):
    _fields_ = [
        ("basic", BasicLimits), ("io", ct.c_uint64 * 6),
        ("process_commit", ct.c_size_t), ("job_commit", ct.c_size_t),
        ("peak_process_commit", ct.c_size_t), ("peak_job_commit", ct.c_size_t),
    ]


def job_limits(job):
    query = job.kernel.QueryInformationJobObject
    query.argtypes = [wt.HANDLE, ct.c_int, ct.c_void_p, wt.DWORD, ct.c_void_p]
    info = ExtendedLimits()
    if not query(job.handle, EXTENDED_LIMIT_INFORMATION, ct.byref(info), ct.sizeof(info), None):
        raise ct.WinError(ct.get_last_error())
    return info


def limit_commit(job, size):
    info = job_limits(job)
    info.basic.flags |= LIMIT_PROCESS_MEMORY | LIMIT_JOB_MEMORY
    info.process_commit = info.job_commit = size
    if not job.kernel.SetInformationJobObject(job.handle, EXTENDED_LIMIT_INFORMATION,
                                             ct.byref(info), ct.sizeof(info)):
        raise ct.WinError(ct.get_last_error())
    active = job_limits(job)
    flags = LIMIT_PROCESS_MEMORY | LIMIT_JOB_MEMORY
    if (active.basic.flags & flags != flags or active.process_commit != size
            or active.job_commit != size):
        raise RuntimeError("Windows did not apply the requested commit limits")


def available(volume):
    return psutil.virtual_memory().available, shutil.disk_usage(volume).free


def stop_reason(ram, disk):
    if ram <= RAM_STOP:
        return "ram_headroom"
    if disk <= DISK_STOP:
        return "disk_floor"
    return None


def sample(summary, phase, ram, disk, mem):
    for data in (summary, summary["phases"].setdefault(phase, {})):
        data["sample_count"] = data.get("sample_count", 0) + 1
        for name, value in (("min_available_ram_bytes", ram), ("min_free_disk_bytes", disk)):
            data[name] = min(data.get(name, value), value)
        if mem is not None:
            for name, value in (("peak_sampled_working_set_bytes", mem.ws),
                                ("peak_sampled_private_commit_bytes", mem.private)):
                data[name] = max(data.get(name, value), value)
    if mem is not None:
        summary["peak_working_set_bytes"] = max(summary.get("peak_working_set_bytes", 0), mem.peak_ws)


def update_phase(reader, state, summary):
    # Bound per-poll log work so an unexpectedly verbose child cannot stall the guard.
    chunk = reader.read(128*1024)
    lines = (state["pending"] + chunk).split(b"\n")
    state["pending"] = lines.pop()[-65536:]
    for line in lines:
        if line.startswith(b"{"):
            try:
                event = json.loads(line)
            except (UnicodeDecodeError, ValueError):
                continue
            phase = event.get("phase") if isinstance(event, dict) else None
            if isinstance(phase, str) and phase and phase != state["phase"]:
                state["phase"] = phase
                summary["phase_events"].append(phase)


def run(out, cwd, volume, private_mib, command):
    out = Path(out).resolve()
    cwd = Path(cwd).resolve(strict=True)
    volume = Path(volume).resolve(strict=True)
    if private_mib < 1 or not command:
        raise ValueError("Supply a positive commit limit and a command")
    log_path = out.with_suffix(".child.log")
    if log_path == out or log_path.exists():
        raise FileExistsError(log_path)
    started = time.monotonic()
    summary = dict(command=command, cwd=str(cwd), disk_root=str(volume), child_log=str(log_path),
                   started_utc=datetime.now(timezone.utc).isoformat(), interval_seconds=INTERVAL,
                   ram_stop_bytes=RAM_STOP, ram_floor_bytes=4*GIB, disk_stop_bytes=DISK_STOP,
                   job_commit_limit_bytes=private_mib*1024**2, child_returncode=None,
                   peak_working_set_bytes=0, max_sample_gap_seconds=0.0,
                   stop_reason=None, phases={}, phase_events=[], passed=False)
    with out.open("x", encoding="utf8") as result:
        try:
            ram, disk = available(volume)
            sample(summary, "before_start", ram, disk, None)
            summary["stop_reason"] = stop_reason(ram, disk)
            if not summary["stop_reason"]:
                with closing(JobObject()) as job, log_path.open("xb") as log, log_path.open("rb") as reader:
                    limit_commit(job, summary["job_commit_limit_bytes"])
                    proc = subprocess.Popen(command, cwd=cwd, stdin=subprocess.DEVNULL,
                                            stdout=log, stderr=subprocess.STDOUT, close_fds=True,
                                            creationflags=0x4 | subprocess.CREATE_NO_WINDOW)
                    try:
                        job.assign(proc)
                        job.resume(proc)
                        state = dict(phase="startup", pending=b"")
                        last = time.monotonic()
                        while True:
                            now = time.monotonic()
                            summary["max_sample_gap_seconds"] = max(summary["max_sample_gap_seconds"], now-last)
                            last = now
                            ram, disk = available(volume)
                            summary["stop_reason"] = stop_reason(ram, disk)
                            if summary["stop_reason"]:
                                job.kill()
                            update_phase(reader, state, summary)
                            mem = ProcessMemory()
                            mem.cb = ct.sizeof(mem)
                            if not _memory(wt.HANDLE(proc._handle), ct.byref(mem), mem.cb):
                                error = ct.get_last_error()
                                if proc.poll() is None:
                                    raise ct.WinError(error)
                                mem = None
                            sample(summary, state["phase"], ram, disk, mem)
                            if summary["stop_reason"] or proc.poll() is not None:
                                break
                            time.sleep(max(0, INTERVAL - (time.monotonic() - now)))
                    finally:
                        if proc.poll() is None:
                            job.kill()
                            if proc.poll() is None:
                                proc.kill()  # also handles an exception before assignment
                        summary["child_returncode"] = proc.wait()
                        summary["peak_job_commit_bytes"] = job_limits(job).peak_job_commit
                        summary.update(job.accounting())
            if not summary["stop_reason"] and summary["child_returncode"] != 0:
                summary["stop_reason"] = "child_nonzero_exit"
            summary["passed"] = summary["stop_reason"] is None and summary["child_returncode"] == 0
        except Exception as exc:
            summary["stop_reason"] = f"supervisor_error: {exc!r}"
        finally:
            summary["elapsed_seconds"] = time.monotonic() - started
            json.dump(summary, result, allow_nan=False, indent=2)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cwd", type=Path, required=True)
    parser.add_argument("--disk-root", type=Path)
    parser.add_argument("--private-mib", type=int, default=1024)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    cmd = args.command[1:] if args.command[:1] == ["--"] else args.command
    result = run(args.out, args.cwd, args.disk_root or args.cwd, args.private_mib, cmd)
    print(json.dumps({k: result.get(k) for k in ("passed", "stop_reason", "child_returncode",
                          "peak_working_set_bytes", "peak_job_commit_bytes", "min_available_ram_bytes")}))
    return 0 if result["passed"] else 125


if __name__ == "__main__":
    raise SystemExit(main())
