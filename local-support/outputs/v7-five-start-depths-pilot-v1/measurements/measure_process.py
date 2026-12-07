"""Run one archive verifier and record its own Windows working set and commit."""
import csv
import ctypes
from ctypes import wintypes
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time


class Counters(ctypes.Structure):
    _fields_ = [('size', wintypes.DWORD), ('faults', wintypes.DWORD)] + [
        (name, ctypes.c_size_t) for name in (
            'peak_rss', 'rss', 'peak_paged', 'paged', 'peak_nonpaged',
            'nonpaged', 'commit', 'peak_commit', 'private')]


class GlobalMemory(ctypes.Structure):
    _fields_ = [('size', wintypes.DWORD), ('load', wintypes.DWORD)] + [
        (name, ctypes.c_uint64) for name in (
            'total', 'avail', 'total_pages', 'avail_pages', 'virt',
            'avail_virt', 'extended')]


query = ctypes.WinDLL('psapi', use_last_error=True).GetProcessMemoryInfo
query.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
query.restype = wintypes.BOOL
query_global = ctypes.WinDLL('kernel32', use_last_error=True).GlobalMemoryStatusEx
query_global.argtypes = [ctypes.POINTER(GlobalMemory)]
query_global.restype = wintypes.BOOL


def measure(name, command):
    out = Path(__file__).resolve().parent
    samples = out / (name + '.csv')
    result = out / (name + '.json')
    start = time.monotonic()
    peaks = dict(kernel_peak_rss=0, kernel_peak_commit=0, sampled_peak_private=0)
    reason = None
    minimum = 2 ** 63
    with samples.open('x', newline='') as series, (out / (name + '.log')).open('xb') as log:
        writer = csv.writer(series)
        writer.writerow(['t_seconds', 'rss_bytes', 'private_bytes', 'system_available_bytes'])
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        try:
            while True:
                c = Counters()
                g = GlobalMemory()
                g.size = ctypes.sizeof(g)
                c.size = ctypes.sizeof(c)
                if not query(process._handle, ctypes.byref(c), c.size) or not query_global(ctypes.byref(g)):
                    raise ctypes.WinError(ctypes.get_last_error())
                peaks['kernel_peak_rss'] = max(peaks['kernel_peak_rss'], c.peak_rss)
                peaks['kernel_peak_commit'] = max(peaks['kernel_peak_commit'], c.peak_commit)
                peaks['sampled_peak_private'] = max(peaks['sampled_peak_private'], c.private)
                minimum = min(minimum, g.avail)
                writer.writerow([round(time.monotonic() - start, 3), c.rss, c.private, g.avail])
                series.flush()
                if process.poll() is not None:
                    break
                if g.avail < 4 * 1024 ** 3 or shutil.disk_usage(out).free < 50 * 1024 ** 3:
                    reason = 'resource floor'
                    process.terminate()
                    process.wait()
                    break
                time.sleep(0.25)
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait()
    report = dict(label=name, command=command, pid=process.pid,
                  elapsed_seconds=round(time.monotonic() - start, 3),
                  returncode=process.returncode, stop_reason=reason,
                  minimum_available_bytes=minimum, **peaks)
    result.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False), flush=True)
    return process.returncode or (1 if reason else 0)


if __name__ == '__main__':
    raise SystemExit(measure(sys.argv[1], sys.argv[2:]))
