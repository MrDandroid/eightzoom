"""Fail-closed Windows pilot supervisor. Does not purge caches or alter paging.

Page Reads/sec is GLOBAL hard-fault read I/O operations, not fault events.
The severe-paging and sample-gap rules are global operational proxies; they
include activity from unrelated processes and are not child attribution.
"""
from __future__ import annotations

import argparse
import ctypes
from ctypes import wintypes
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import subprocess
import threading
import time

GIB = 1024 ** 3
DEFAULT_ROOT = Path(__file__).resolve().parents[2] / 'experiments/generated/sharingan-large-v2'
DEFAULT_DATA = Path('E:/eightzoom-large-v2-20261124')
HARD_DEADLINE = datetime(2026, 11, 24, 7, 20, 13, tzinfo=timezone.utc).timestamp()
COUNTERS = {
    'page_reads': r'\Memory\Page Reads/sec',
    'pages_input': r'\Memory\Pages Input/sec',
    'pages_output': r'\Memory\Pages Output/sec',
    'page_writes': r'\Memory\Page Writes/sec',
    'pagefile_usage': r'\Paging File(_Total)\% Usage',
    'cpu_percent': r'\Processor(_Total)\% Processor Time',
    'disk_read_bytes_sec': r'\PhysicalDisk(_Total)\Disk Read Bytes/sec',
    'disk_write_bytes_sec': r'\PhysicalDisk(_Total)\Disk Write Bytes/sec',
}
CRITICAL = ('page_reads', 'pages_input', 'pages_output', 'page_writes', 'pagefile_usage')


class StopPolicy:
    """Pure evaluator. Call rate rules only once per new one-second sample."""
    def __init__(self, *, deadline, job_deadline, pagefile_start):
        self.deadline = deadline
        self.job_deadline = job_deadline
        self.pagefile_start = pagefile_start
        self.paging_streak = 0
        self.lag_streak = 0

    def check(self, *, now, available_ram, child_rss, disk_free, allocated,
              pages_output=None, page_writes=None, pagefile_usage=None,
              sample_gap=1, counters_ok=True, new_sample=True):
        if now >= self.deadline:
            return 'session_deadline'
        if now >= self.job_deadline:
            return 'job_timeout'
        if available_ram < 4 * GIB:
            return 'available_ram_below_4gib'
        if child_rss >= 2 * GIB:
            return 'child_rss_reached_2gib'
        if disk_free < 500_000_000_000:
            return 'e_free_below_500gb'
        if allocated > 45_000_000_000:
            return 'new_allocation_exceeds_45gb'
        if not counters_ok:
            return 'critical_counter_unavailable'
        if new_sample:
            severe = (pages_output is not None and page_writes is not None
                      and pagefile_usage is not None and self.pagefile_start is not None
                      and pages_output > 4096 and page_writes > 32
                      and pagefile_usage - self.pagefile_start >= 0.5)
            self.paging_streak = self.paging_streak + 1 if severe else 0
            self.lag_streak = self.lag_streak + 1 if sample_gap > 2 else 0
            if self.paging_streak >= 5:
                return 'severe_global_paging_proxy'
            if self.lag_streak >= 2:
                return 'telemetry_lag_proxy'
        return None


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def append_json(path, value):
    with Path(path).open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(value, allow_nan=False) + '\n')
        stream.flush()


class PDH:
    """English counter names work on localized Windows; errors remain null."""
    def __init__(self):
        self.dll = ctypes.WinDLL('pdh')
        self.query = wintypes.HANDLE()
        self.handles = {}
        self.errors = {}
        self.dll.PdhOpenQueryW.argtypes = [wintypes.LPCWSTR, ctypes.c_size_t, ctypes.POINTER(wintypes.HANDLE)]
        self.dll.PdhAddEnglishCounterW.argtypes = [wintypes.HANDLE, wintypes.LPCWSTR, ctypes.c_size_t, ctypes.POINTER(wintypes.HANDLE)]
        self.dll.PdhCollectQueryData.argtypes = [wintypes.HANDLE]
        self.dll.PdhCloseQuery.argtypes = [wintypes.HANDLE]
        self.dll.PdhGetFormattedCounterValue.argtypes = [wintypes.HANDLE, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD), ctypes.c_void_p]
        status = self.dll.PdhOpenQueryW(None, 0, ctypes.byref(self.query))
        if status:
            raise OSError(f'PdhOpenQueryW: {status & 0xffffffff:#x}')
        for key, path in COUNTERS.items():
            handle = wintypes.HANDLE()
            status = self.dll.PdhAddEnglishCounterW(self.query, path, 0, ctypes.byref(handle))
            if status:
                self.errors[key] = f'add:{status & 0xffffffff:#x}'
            else:
                self.handles[key] = handle
        self.dll.PdhCollectQueryData(self.query)

    def sample(self):
        class ValueUnion(ctypes.Union):
            _fields_ = [('doubleValue', ctypes.c_double), ('largeValue', ctypes.c_longlong), ('longValue', wintypes.LONG)]
        class Value(ctypes.Structure):
            _anonymous_ = ('value',)
            _fields_ = [('CStatus', wintypes.DWORD), ('value', ValueUnion)]
        values = dict.fromkeys(COUNTERS)
        errors = dict(self.errors)
        status = self.dll.PdhCollectQueryData(self.query)
        if status:
            errors['collect'] = f'{status & 0xffffffff:#x}'
            return values, errors
        for key, handle in self.handles.items():
            value = Value()
            status = self.dll.PdhGetFormattedCounterValue(handle, 0x200, None, ctypes.byref(value))
            if status or value.CStatus not in (0, 1) or not math.isfinite(value.doubleValue):
                errors[key] = f'format:{status & 0xffffffff:#x};CStatus:{value.CStatus:#x}'
            else:
                values[key] = value.doubleValue
        return values, errors

    def close(self):
        self.dll.PdhCloseQuery(self.query)


def tree_sizes(*roots):
    """Actual compressed/sparse allocation plus logical bytes; never open contents."""
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.GetCompressedFileSizeW.argtypes = [wintypes.LPCWSTR, ctypes.POINTER(wintypes.DWORD)]
    kernel.GetCompressedFileSizeW.restype = wintypes.DWORD
    kernel.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    kernel.CreateFileW.restype = wintypes.HANDLE
    kernel.GetFileInformationByHandleEx.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    class StandardInfo(ctypes.Structure):
        _fields_ = [('AllocationSize', ctypes.c_longlong), ('EndOfFile', ctypes.c_longlong),
                    ('NumberOfLinks', wintypes.DWORD), ('DeletePending', wintypes.BOOLEAN), ('Directory', wintypes.BOOLEAN)]
    allocated = logical = count = compressed = 0
    seen = set()
    for root in roots:
        root = Path(root).resolve()
        if not root.exists():
            continue
        for directory, dirs, files in os.walk(root, followlinks=False):
            dirs[:] = [d for d in dirs if not Path(directory, d).is_junction() and not Path(directory, d).is_symlink()]
            for filename in files:
                path = Path(directory, filename)
                if path.is_symlink():
                    raise RuntimeError(f'Unexpected symlink: {path}')
                stat = path.stat()
                identity = (stat.st_dev, stat.st_ino)
                if identity in seen:
                    continue
                seen.add(identity)
                high = wintypes.DWORD()
                ctypes.set_last_error(0)
                low = kernel.GetCompressedFileSizeW(str(path), ctypes.byref(high))
                if low == 0xffffffff and ctypes.get_last_error():
                    raise ctypes.WinError(ctypes.get_last_error())
                compressed += (high.value << 32) | low
                # GetCompressedFileSizeW alone returns logical length for ordinary
                # uncompressed files. FileStandardInfo counts allocated clusters.
                handle = kernel.CreateFileW(str(path), 0x80, 7, None, 3, 0, None)
                if handle == ctypes.c_void_p(-1).value:
                    raise ctypes.WinError(ctypes.get_last_error())
                try:
                    info = StandardInfo()
                    if not kernel.GetFileInformationByHandleEx(handle, 1, ctypes.byref(info), ctypes.sizeof(info)):
                        raise ctypes.WinError(ctypes.get_last_error())
                    allocated += info.AllocationSize
                finally:
                    kernel.CloseHandle(handle)
                logical += stat.st_size
                count += 1
    return {'allocated_bytes': allocated, 'logical_bytes': logical, 'file_count': count,
            'compressed_file_size_bytes': compressed,
            'allocation_semantics': 'FileStandardInfo.AllocationSize, all files in data/root trees; hardlinks deduplicated'}


class JobObject:
    """Kill-on-close covers descendants even if the immediate child exits."""
    def __init__(self):
        class Basic(ctypes.Structure):
            _fields_ = [('PerProcessUserTimeLimit', ctypes.c_longlong), ('PerJobUserTimeLimit', ctypes.c_longlong),
                        ('LimitFlags', wintypes.DWORD), ('MinimumWorkingSetSize', ctypes.c_size_t),
                        ('MaximumWorkingSetSize', ctypes.c_size_t), ('ActiveProcessLimit', wintypes.DWORD),
                        ('Affinity', ctypes.c_size_t), ('PriorityClass', wintypes.DWORD), ('SchedulingClass', wintypes.DWORD)]
        class IO(ctypes.Structure):
            _fields_ = [(name, ctypes.c_ulonglong) for name in ('ReadOperationCount', 'WriteOperationCount', 'OtherOperationCount', 'ReadTransferCount', 'WriteTransferCount', 'OtherTransferCount')]
        class Extended(ctypes.Structure):
            _fields_ = [('BasicLimitInformation', Basic), ('IoInfo', IO), ('ProcessMemoryLimit', ctypes.c_size_t),
                        ('JobMemoryLimit', ctypes.c_size_t), ('PeakProcessMemoryUsed', ctypes.c_size_t), ('PeakJobMemoryUsed', ctypes.c_size_t)]
        self.kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        self.kernel.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
        self.kernel.CreateJobObjectW.restype = wintypes.HANDLE
        self.kernel.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        self.kernel.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        self.kernel.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
        self.kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        self.handle = self.kernel.CreateJobObjectW(None, None)
        if not self.handle:
            raise ctypes.WinError(ctypes.get_last_error())
        info = Extended()
        info.BasicLimitInformation.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not self.kernel.SetInformationJobObject(self.handle, 9, ctypes.byref(info), ctypes.sizeof(info)):
            self.close()
            raise ctypes.WinError(ctypes.get_last_error())

    def assign(self, process):
        if not self.kernel.AssignProcessToJobObject(self.handle, wintypes.HANDLE(process._handle)):
            process.kill()
            raise ctypes.WinError(ctypes.get_last_error())

    def resume(self, process):
        """The child starts suspended so no descendant can escape assignment."""
        import psutil
        self.kernel.OpenThread.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        self.kernel.OpenThread.restype = wintypes.HANDLE
        self.kernel.ResumeThread.argtypes = [wintypes.HANDLE]
        self.kernel.ResumeThread.restype = wintypes.DWORD
        threads = psutil.Process(process.pid).threads()
        if len(threads) != 1:
            raise RuntimeError('Unexpected suspended child thread count')
        handle = self.kernel.OpenThread(0x0002, False, threads[0].id)
        if not handle:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            if self.kernel.ResumeThread(handle) == 0xffffffff:
                raise ctypes.WinError(ctypes.get_last_error())
        finally:
            self.kernel.CloseHandle(handle)

    def accounting(self):
        class Accounting(ctypes.Structure):
            _fields_ = [(name, ctypes.c_longlong) for name in ('user', 'kernel', 'period_user', 'period_kernel')] + [
                (name, wintypes.DWORD) for name in ('page_faults', 'processes', 'active', 'terminated')]
        self.kernel.QueryInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD, ctypes.c_void_p]
        info = Accounting()
        if not self.kernel.QueryInformationJobObject(self.handle, 1, ctypes.byref(info), ctypes.sizeof(info), None):
            raise ctypes.WinError(ctypes.get_last_error())
        return {'child_cpu_seconds': (info.user + info.kernel) / 10_000_000,
                'child_page_faults_total': info.page_faults, 'job_process_count': info.processes,
                'job_active_process_count': info.active}

    def kill(self):
        if self.handle:
            self.kernel.TerminateJobObject(self.handle, 125)

    def close(self):
        if self.handle:
            self.kernel.CloseHandle(self.handle)
            self.handle = None


def _session_deadline(root):
    session = json.loads((root / 'session.json').read_text(encoding='utf-8-sig'))
    value = session.get('deadline_utc', session.get('deadline'))
    if not value:
        raise ValueError('session.json requires deadline_utc')
    deadline = datetime.fromisoformat(value.replace('Z', '+00:00')).timestamp()
    return min(deadline, HARD_DEADLINE)


def run_job(name, command, root=DEFAULT_ROOT, data_dir=DEFAULT_DATA, max_seconds=600):
    """Run exactly one serialized child job; return durable ledger summary.

    Critical PDH failure, STOP sentinel or any resource breach is fail-closed.
    There is no retry. Every job after a failed job is refused.
    """
    if os.name != 'nt':
        raise RuntimeError('Windows native execution required')
    import msvcrt
    import psutil
    if not re.fullmatch(r'[A-Za-z0-9_.-]+', name):
        raise ValueError('name must be a safe filename component')
    if not command or max_seconds <= 0:
        raise ValueError('command and positive max_seconds required')
    root, data_dir = Path(root).resolve(), Path(data_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    if any((root / (name + suffix)).exists() for suffix in ('.stdout.log', '.stderr.log', '.metrics.jsonl')):
        raise ValueError('Job evidence already exists; never overwrite or retry a recorded name')
    session_data = json.loads((root / 'session.json').read_text(encoding='utf-8-sig'))
    resource_root = Path(session_data.get('resource_accounting_root', str(root))).resolve()
    if not root.is_relative_to(resource_root):
        raise ValueError('resource accounting root must include this controller directory')
    lock = (root / 'controller.lock').open('a+b')
    lock.seek(0)
    if lock.read(1) == b'':
        lock.write(b'0')
        lock.flush()
    lock.seek(0)
    try:
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError:
        lock.close()
        raise RuntimeError('Another guarded job is active')
    process = job = pdh = None
    worker = None
    stop_event = threading.Event()
    summary = dict(name=name, command=list(command), start_utc=utc_now(), end_utc=None,
                   pid=None, peak_child_tree_rss_bytes=0, child_cpu_seconds=0,
                   child_page_faults_total=0, stop_reason=None, returncode=None,
                   fault_semantics='psutil num_page_faults: total soft+hard, not hard faults',
                   paging_semantics='Global Page Reads/sec: hard-fault read I/O operations, not fault events',
                   proxies_include_nonchild=True, ram_poll_seconds=0.05,
                   allocation_scan_seconds=5, telemetry_seconds=1,
                   min_available_ram_bytes=None, max_ram_poll_gap_seconds=0,
                   disk_io_before=None, disk_io_after=None, pdh_final=None)
    append_json(root / 'ledger.jsonl', dict(event='start', **summary))
    started = time.time()
    shared = {'snapshot': None, 'error': None, 'child': {}}
    stats_by_pid = {}

    def capture_disk_window(phase):
        # Cumulative raw counters bracket the entire workload, including startup
        # I/O before the first 1 Hz sample. They remain global, not child I/O.
        summary[f'disk_io_{phase}_utc'] = utc_now()
        summary[f'disk_io_{phase}_monotonic'] = time.monotonic()
        try:
            disks = psutil.disk_io_counters(perdisk=True, nowrap=True)
            summary[f'disk_io_{phase}'] = ({key: value._asdict() for key, value in disks.items()}
                                          if disks is not None else None)
            if disks is None:
                summary[f'disk_io_{phase}_error'] = 'per-disk counters unavailable'
        except Exception as exc:
            summary[f'disk_io_{phase}_error'] = repr(exc)

    try:
        if (root / 'FAILED').exists():
            raise RuntimeError('A prior guarded job failed; no retries permitted')
        if (root / 'STOP').exists():
            raise RuntimeError('user_stop_sentinel')
        deadline = _session_deadline(root)
        if time.time() >= deadline:
            raise RuntimeError('session_deadline')
        if psutil.virtual_memory().available < 4 * GIB:
            raise RuntimeError('available_ram_below_4gib')
        if psutil.disk_usage('E:/').free < 500_000_000_000:
            raise RuntimeError('e_free_below_500gb')
        sizes = tree_sizes(data_dir, resource_root)
        if sizes['allocated_bytes'] > 45_000_000_000:
            raise RuntimeError('new_allocation_exceeds_45gb')
        pdh = PDH()
        time.sleep(1)  # rate counter warm-up, before any workload starts
        baseline, errors = pdh.sample()
        append_json(root / f'{name}.metrics.jsonl', dict(event='baseline', utc=utc_now(), counters=baseline, pdh_errors=errors,
                                                       counter_paths=COUNTERS, sizes=sizes,
                                                       disk_io_raw={key: value._asdict() for key, value in (psutil.disk_io_counters(perdisk=True, nowrap=True) or {}).items()}))
        if any(baseline[key] is None for key in CRITICAL):
            raise RuntimeError('critical_counter_unavailable')
        policy = StopPolicy(deadline=deadline, job_deadline=min(deadline, started + max_seconds), pagefile_start=baseline['pagefile_usage'])
        job = JobObject()
        with (root / f'{name}.stdout.log').open('wb') as stdout, (root / f'{name}.stderr.log').open('wb') as stderr:
            # CREATE_SUSPENDED prevents even an immediate grandchild from escaping.
            if psutil.virtual_memory().available < 4 * GIB:
                raise RuntimeError('available_ram_below_4gib')
            if time.time() >= min(deadline, started + max_seconds):
                raise RuntimeError('session_deadline_or_job_timeout')
            capture_disk_window('before')
            process = subprocess.Popen(list(command), stdout=stdout, stderr=stderr,
                                       stdin=subprocess.DEVNULL, creationflags=0x00000004)
            summary['pid'] = process.pid
            job.assign(process)
            job.resume(process)
            parent = psutil.Process(process.pid)

            def collect():
                last = time.monotonic()
                last_scan = last
                next_tick = last + 1
                current_sizes = sizes
                sequence = 0
                try:
                    while not stop_event.wait(max(0, next_tick - time.monotonic())):
                        next_tick += 1
                        counters, errors = pdh.sample()
                        if time.monotonic() - last_scan >= 5:
                            current_sizes = tree_sizes(data_dir, resource_root)
                            last_scan = time.monotonic()
                        now = time.monotonic()
                        disks = psutil.disk_io_counters(perdisk=True, nowrap=True)
                        snapshot = dict(event='sample', utc=utc_now(), monotonic=now,
                                        sample_gap_seconds=now-last, sequence=sequence,
                                        counters=counters, pdh_errors=errors, sizes=current_sizes,
                                        available_ram_bytes=psutil.virtual_memory().available,
                                        e_free_bytes=psutil.disk_usage('E:/').free,
                                        disk_io_raw={key: value._asdict() for key, value in (disks or {}).items()})
                        snapshot['child'] = shared['child']
                        last = now
                        sequence += 1
                        shared['snapshot'] = snapshot
                        append_json(root / f'{name}.metrics.jsonl', snapshot)
                except Exception as exc:
                    shared['error'] = repr(exc)

            worker = threading.Thread(target=collect, daemon=True)
            worker.start()
            previous_sequence = None
            born = time.monotonic()
            previous_poll = born
            while process.poll() is None:
                poll_started = time.monotonic()
                summary['max_ram_poll_gap_seconds'] = max(summary['max_ram_poll_gap_seconds'], poll_started - previous_poll)
                previous_poll = poll_started
                available_ram = psutil.virtual_memory().available
                summary['min_available_ram_bytes'] = min(summary['min_available_ram_bytes'] or available_ram, available_ram)
                if available_ram < 4 * GIB:
                    summary['stop_reason'] = 'available_ram_below_4gib'
                    break
                if (root / 'STOP').exists():
                    summary['stop_reason'] = 'user_stop_sentinel'
                    break
                rss = 0
                try:
                    children = [parent] + parent.children(recursive=True)
                    for child in children:
                        try:
                            memory = child.memory_info()
                            cpu = child.cpu_times()
                            stats_by_pid[(child.pid, child.create_time())] = (cpu.user + cpu.system, getattr(memory, 'num_page_faults', None))
                            rss += memory.rss
                        except psutil.NoSuchProcess:
                            continue
                except psutil.NoSuchProcess:
                    pass
                summary['peak_child_tree_rss_bytes'] = max(summary['peak_child_tree_rss_bytes'], rss)
                summary['child_cpu_seconds'] = sum(value[0] for value in stats_by_pid.values())
                faults = [value[1] for value in stats_by_pid.values()]
                summary['child_page_faults_total'] = sum(faults) if faults and all(value is not None for value in faults) else None
                shared['child'] = dict(rss_bytes=rss, peak_rss_bytes=summary['peak_child_tree_rss_bytes'],
                                       cpu_seconds=summary['child_cpu_seconds'], total_page_faults=summary['child_page_faults_total'])
                snapshot = shared['snapshot']
                if shared['error']:
                    summary['stop_reason'] = 'telemetry_error:' + shared['error']
                    break
                if time.monotonic() - (snapshot['monotonic'] if snapshot else born) > 5:
                    summary['stop_reason'] = 'telemetry_unresponsive'
                    break
                counters = snapshot['counters'] if snapshot else baseline
                sequence = snapshot['sequence'] if snapshot else None
                summary['stop_reason'] = policy.check(
                    now=time.time(), available_ram=available_ram,
                    child_rss=rss, disk_free=psutil.disk_usage('E:/').free,
                    allocated=snapshot['sizes']['allocated_bytes'] if snapshot else sizes['allocated_bytes'],
                    pages_output=counters['pages_output'], page_writes=counters['page_writes'], pagefile_usage=counters['pagefile_usage'],
                    counters_ok=all(counters[key] is not None for key in CRITICAL),
                    sample_gap=snapshot['sample_gap_seconds'] if snapshot else 1,
                    new_sample=snapshot is not None and sequence != previous_sequence)
                previous_sequence = sequence
                if summary['stop_reason']:
                    break
                time.sleep(max(0, 0.05 - (time.monotonic() - poll_started)))
            job.kill()  # includes surviving grandchildren on normal child exit
            process.wait(timeout=10)
            capture_disk_window('after')
            summary['returncode'] = process.returncode
            if not summary['stop_reason'] and process.returncode != 0:
                summary['stop_reason'] = 'child_nonzero_exit'
    except Exception as exc:
        summary['stop_reason'] = str(exc)
    finally:
        if job:
            job.kill()
            if process:
                try:
                    process.wait(timeout=10)
                    if summary['disk_io_after'] is None:
                        capture_disk_window('after')
                    summary.update(job.accounting())
                except Exception as exc:
                    summary['accounting_error'] = repr(exc)
                    summary['stop_reason'] = summary['stop_reason'] or 'job_accounting_failed'
            job.close()
        if process and process.poll() is None:
            process.kill()
            process.wait(timeout=10)
        stop_event.set()
        if worker:
            worker.join(timeout=3)
        if pdh:
            summary['pdh_final_utc'] = utc_now()
            summary['pdh_final_monotonic'] = time.monotonic()
            try:
                if worker and worker.is_alive():
                    summary['pdh_final'] = dict.fromkeys(COUNTERS)
                    summary['pdh_final_errors'] = {'collect': 'telemetry worker still active; concurrent PDH query refused'}
                else:
                    summary['pdh_final'], summary['pdh_final_errors'] = pdh.sample()
                    pdh.close()
                if any(summary['pdh_final'][key] is None for key in CRITICAL):
                    summary['stop_reason'] = summary['stop_reason'] or 'critical_counter_unavailable'
            except Exception as exc:
                summary['pdh_final'] = dict.fromkeys(COUNTERS)
                summary['pdh_final_errors'] = {'collect': repr(exc)}
                summary['stop_reason'] = summary['stop_reason'] or 'critical_counter_unavailable'
            append_json(root / f'{name}.metrics.jsonl', dict(event='final', utc=summary['pdh_final_utc'],
                        monotonic=summary['pdh_final_monotonic'], counters=summary['pdh_final'],
                        pdh_errors=summary['pdh_final_errors'], disk_io_raw=summary['disk_io_after'],
                        disk_io_utc=summary.get('disk_io_after_utc'),
                        disk_io_monotonic=summary.get('disk_io_after_monotonic')))
        summary['end_utc'] = utc_now()
        summary['elapsed_seconds'] = time.time() - started
        if process:
            summary['returncode'] = process.poll()
        try:
            summary['final_sizes'] = tree_sizes(data_dir, resource_root)
            if summary['final_sizes']['allocated_bytes'] > 45_000_000_000:
                summary['stop_reason'] = summary['stop_reason'] or 'new_allocation_exceeds_45gb'
        except Exception as exc:
            summary['final_size_error'] = repr(exc)
            summary['stop_reason'] = summary['stop_reason'] or 'allocation_scan_failed'
        if summary['stop_reason']:
            (root / 'FAILED').write_text(json.dumps(summary, indent=2), encoding='utf-8')
        append_json(root / 'ledger.jsonl', dict(event='end', **summary))
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
        lock.close()
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    parser.add_argument('--data-dir', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--name', required=True)
    parser.add_argument('--max-seconds', type=float, default=600)
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ['--'] else args.command
    result = run_job(args.name, command, args.root, args.data_dir, args.max_seconds)
    print(json.dumps(result, indent=2))
    return 0 if result['stop_reason'] is None else 125


if __name__ == '__main__':
    raise SystemExit(main())
