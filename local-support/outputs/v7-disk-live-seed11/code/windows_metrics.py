"""Windows accounting for the offline disk-store pilot. All sizes are bytes."""
import ctypes as ct
import os
from pathlib import Path
import shutil
import threading
import time
from ctypes import wintypes as wt


class ProcessMemory(ct.Structure):
    _fields_ = [(name, wt.DWORD) for name in ('cb', 'faults')] + [
        (name, ct.c_size_t) for name in ('peak_ws', 'ws', 'peak_page_pool', 'page_pool',
          'peak_nonpage_pool', 'nonpage_pool', 'commit', 'peak_commit', 'private')]


class Performance(ct.Structure):
    _fields_ = [('cb', wt.DWORD)] + [(name, ct.c_size_t) for name in
        ('commit', 'limit', 'peak', 'ram', 'available', 'system_cache', 'kernel',
         'paged', 'nonpaged', 'page_size')] + [(name, wt.DWORD) for name in
         ('handles', 'processes', 'threads')]


class IO(ct.Structure):
    _fields_ = [(name, ct.c_uint64) for name in ('reads', 'writes', 'other',
                                                 'read_bytes', 'write_bytes', 'other_bytes')]


class FileStandard(ct.Structure):
    _fields_ = [('allocated', ct.c_int64), ('eof', ct.c_int64), ('links', wt.DWORD),
                ('delete_pending', ct.c_ubyte), ('is_directory', ct.c_ubyte)]


class DiskPerformance(ct.Structure):
    _fields_ = [(n, ct.c_int64) for n in ('read', 'written', 'read_time', 'write_time', 'idle_time')] + [
        (n, wt.DWORD) for n in ('read_count', 'write_count', 'queue_depth', 'split_count')] + [
        ('query_time',ct.c_int64), ('device',wt.DWORD), ('provider',wt.WCHAR*8)]


def _bind(dll, name, args, result):
    f = getattr(dll, name)
    f.argtypes, f.restype = args, result
    return f


_ps = ct.WinDLL('psapi', use_last_error=True)
_kernel = ct.WinDLL('kernel32', use_last_error=True)
_self = _bind(_kernel, 'GetCurrentProcess', [], wt.HANDLE)()
_memory = _bind(_ps, 'GetProcessMemoryInfo', [wt.HANDLE, ct.POINTER(ProcessMemory), wt.DWORD], wt.BOOL)
_performance = _bind(_ps, 'GetPerformanceInfo', [ct.POINTER(Performance), wt.DWORD], wt.BOOL)
_io = _bind(_kernel, 'GetProcessIoCounters', [wt.HANDLE, ct.POINTER(IO)], wt.BOOL)
_open = _bind(_kernel, 'CreateFileW', [wt.LPCWSTR, wt.DWORD, wt.DWORD, ct.c_void_p,
             wt.DWORD, wt.DWORD, wt.HANDLE], wt.HANDLE)
_std = _bind(_kernel, 'GetFileInformationByHandleEx', [wt.HANDLE, ct.c_int, ct.c_void_p,
              wt.DWORD], wt.BOOL)
_close = _bind(_kernel, 'CloseHandle', [wt.HANDLE], wt.BOOL)
_compressed_size = _bind(_kernel, 'GetCompressedFileSizeW', [wt.LPCWSTR, ct.POINTER(wt.DWORD)], wt.DWORD)
_control = _bind(_kernel,'DeviceIoControl',[wt.HANDLE,wt.DWORD,ct.c_void_p,wt.DWORD,
                ct.c_void_p,wt.DWORD,ct.POINTER(wt.DWORD),ct.c_void_p],wt.BOOL)


def volume_io(directory):
    """Device-wide cumulative storage counters. They can include other users of the volume."""
    drive = Path(directory).resolve().drive
    handle = _open('\\\\.\\'+drive, 0, 7, None, 3, 0, None)
    if handle == wt.HANDLE(-1).value:
        return {'unavailable_windows_error':ct.get_last_error()}
    try:
        perf, returned = DiskPerformance(), wt.DWORD()
        if not _control(handle,0x70020,None,0,ct.byref(perf),ct.sizeof(perf),ct.byref(returned),None):
            return {'unavailable_windows_error':ct.get_last_error()}
        return dict(drive=drive,device_number=perf.device,provider=perf.provider,read_bytes=perf.read,
                    write_bytes=perf.written,read_count=perf.read_count,write_count=perf.write_count)
    finally:
        _close(handle)


def sample_process():
    mem, perf, ios = ProcessMemory(), Performance(), IO()
    mem.cb = ct.sizeof(mem)
    for ok in (_memory(_self, ct.byref(mem), mem.cb), _performance(ct.byref(perf), ct.sizeof(perf)),
               _io(_self, ct.byref(ios))):
        if not ok:
            raise ct.WinError(ct.get_last_error())
    return dict(working_set_bytes=mem.ws, peak_working_set_bytes=mem.peak_ws,
                private_commit_bytes=mem.private, peak_private_commit_bytes=mem.peak_commit,
                process_page_faults=mem.faults, system_available_bytes=perf.available * perf.page_size,
                system_total_bytes=perf.ram * perf.page_size, system_cache_bytes=perf.system_cache * perf.page_size,
                process_read_bytes=ios.read_bytes, process_write_bytes=ios.write_bytes, cpu_seconds=time.process_time())


def _size(path):
    # Query the open stream's allocated clusters. GetCompressedFileSizeW alone can return EOF
    # for an ordinary NTFS file; the independent value is retained for comparison.
    handle = _open(str(path), 0x80, 7, None, 3, 0, None)  # READ_ATTRIBUTES; share R/W/delete
    if handle == wt.HANDLE(-1).value:
        raise ct.WinError(ct.get_last_error())
    try:
        stat = FileStandard()
        if not _std(handle, 1, ct.byref(stat), ct.sizeof(stat)):
            raise ct.WinError(ct.get_last_error())
        high = wt.DWORD()
        ct.set_last_error(0)
        low = _compressed_size(str(path), ct.byref(high))
        if low == 0xffffffff and ct.get_last_error():
            raise ct.WinError(ct.get_last_error())
        return stat.eof, stat.allocated, high.value << 32 | low
    finally:
        _close(handle)


def disk_snapshot(directory):
    root = Path(directory)
    sizes = dict.fromkeys(('logical_bytes', 'allocated_bytes', 'compressed_size_api_bytes'), 0)
    by_kind = {kind: dict(files=0, **sizes) for kind in ('db', 'wal', 'shm', 'journal', 'other')}
    for base, _, files in os.walk(root):
        for filename in files:
            path = Path(base) / filename
            try:
                measured = _size(path)
            except FileNotFoundError:
                continue  # A WAL or journal can be removed during sampling.
            name = filename.lower()
            if name.endswith(('.db', '.sqlite', '.sqlite3')):
                kind = 'db'
            elif name.endswith(('-wal', '-shm', '-journal')):
                kind = name.rsplit('-', 1)[-1]
            else:
                kind = 'other'
            data = by_kind[kind]
            data['files'] += 1
            for metric, size in zip(sizes, measured):
                sizes[metric] += size
                data[metric] += size
    usage = shutil.disk_usage(root)
    return dict(**sizes, by_kind=by_kind, disk_free_bytes=usage.free, volume_bytes=usage.total)


class Monitor:
    """Sample transient allocation; process lifetime peaks additionally come from Windows."""
    def __init__(self, directory=None, interval=.25):
        self.directory = directory
        self.interval = interval
        self.done = threading.Event()
        self.stats = {'samples': 0}
        self.error = None

    def _sample(self):
        m = sample_process()
        maxima = {'peak_working_set_bytes': m['peak_working_set_bytes'],
                  'peak_private_commit_bytes': m['peak_private_commit_bytes'],
                  'max_system_cache_bytes': m['system_cache_bytes']}
        minima = {'min_system_available_bytes': m['system_available_bytes'],
                  'min_system_cache_bytes': m['system_cache_bytes']}
        if self.directory is not None:
            space = disk_snapshot(self.directory)
            maxima['peak_sampled_allocated_bytes'] = space['allocated_bytes']
            minima['min_disk_free_bytes'] = space['disk_free_bytes']
        for key, value in maxima.items():
            self.stats[key] = max(self.stats.get(key, value), value)
        for key, value in minima.items():
            self.stats[key] = min(self.stats.get(key, value), value)
        self.stats['samples'] += 1

    def _run(self):
        try:
            while not self.done.wait(self.interval):
                self._sample()
        except Exception as e:
            self.error = e

    def start(self):
        self._sample()
        self.thread = threading.Thread(target=self._run, name='windows-metrics', daemon=True)
        self.thread.start()
        return self

    def stop(self):
        self.done.set()
        self.thread.join()
        if self.error is not None:
            raise self.error
        self._sample()
        return self.stats.copy()
