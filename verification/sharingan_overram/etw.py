"""Bounded real-time Windows ETW attribution; never controls another trace.

Run with --pid-file target.json --output etw.jsonl --stop-file ETW_STOP
--ready-file ETW_READY. target.json = {"pid":123,"thread_id":456,"path":"E:/x.plcp"}.
Ready is atomically replaced initially and after each target update. All counters
are cumulative; windows are consumer delivery time, not precise event-time bins.
No ETL is written. Counts exclude undecodable events and unresolved attribution
stays unknown. IRP_PAGING_IO means paging I/O, NOT necessarily pagefile traffic.
HardFault ByteCount and disk TransferSize describe different layers and MUST NOT
be added. Hard faults can be mapped-file reads; total process PageFaultCount is
neither a hard-fault count nor a swap count.

Schemas: Microsoft Learn /windows/win32/etw/{diskio-typegroup1,
diskio-typegroup2,fileio-name,pagefault-hardfault,thread-v2-typegroup1}.
Session: /windows/win32/etw/configuring-and-starting-a-systemtraceprovider-session.
Only known modern schema versions accepted. Mapped accesses that hit RAM do not
produce disk/hardfault events. File-backed hard faults are attribution evidence,
not total logical mmap bytes. Device-level reads include OS prefetch/coalescing.
"""
from __future__ import annotations

import argparse
from collections import Counter, OrderedDict
import ctypes as C
import json
import os
from pathlib import Path
import struct
import threading
import time
import uuid

DISK = '3d6fa8d4-fe05-11d0-9dda-00c04fd7ba7c'
FILE = '90cbdc39-4a3e-11d1-84f4-0000f80464e3'
FAULT = '3d6fa8d3-fe05-11d0-9dda-00c04fd7ba7c'
THREAD = '3d6fa8d1-fe05-11d0-9dda-00c04fd7ba7c'
CAP = 16384
MAX_OUTPUT = 64 * 1024 * 1024


def normalize(path):
    return path.replace('/', '\\').rstrip('\x00').casefold()


class Aggregate:
    def __init__(self):
        self.lock = threading.RLock()
        self.counts = Counter()
        self.schemas = Counter()
        self.files = OrderedDict()
        self.threads = OrderedDict()
        self.irps = OrderedDict()
        self.pid = None
        self.path = ''

    def put(self, mapping, key, value, label):
        mapping.pop(key, None)
        mapping[key] = value
        if len(mapping) > CAP:
            mapping.popitem(last=False)
            self.counts[label + '_evicted.events'] += 1

    def set_target(self, pid, tid, path):
        with self.lock:
            self.pid, self.path = int(pid), normalize(path)
            if tid:
                self.put(self.threads, int(tid), self.pid, 'thread_map')

    def category(self, obj):
        name = self.files.get(obj)
        if name is None:
            return 'unknown_file'
        if name == self.path:
            return 'target_file'
        if name.rsplit('\\', 1)[-1] in ('pagefile.sys', 'swapfile.sys'):
            return 'pagefile'
        return 'other_file'

    def add_io(self, prefix, size):
        self.counts[prefix + '.events'] += 1
        self.counts[prefix + '.bytes'] += size

    def event(self, provider, opcode, version, ptr, tid, pid, data):
        with self.lock:
            schema = f'{provider}/{opcode}/v{version}/p{ptr}'
            if schema in self.schemas or len(self.schemas) < 256:
                self.schemas[schema] += 1
            else:
                self.counts['schema_overflow.events'] += 1
            try:
                self._event(provider, opcode, version, ptr, tid, pid, data)
            except (struct.error, UnicodeError, ValueError):
                self.counts['decode_error.events'] += 1

    def _event(self, provider, op, ver, ptr, tid, pid, b):
        p = 'Q' if ptr == 8 else 'I'
        if provider == THREAD and op in (1, 2, 3, 4):
            if ver not in (1, 2, 3):
                self.counts['decode_unsupported.events'] += 1
                return
            owner, thread = struct.unpack_from('<II', b)
            if op in (1, 3):
                self.put(self.threads, thread, owner, 'thread_map')
            else:
                self.threads.pop(thread, None)
        elif provider == FILE and op in (0, 32, 35, 36):
            if ver not in (1, 2, 3):
                self.counts['decode_unsupported.events'] += 1
                return
            obj = struct.unpack_from('<' + p, b)[0]
            if len(b) > 4096:
                self.files.pop(obj, None)
                self.counts['file_name_oversize.events'] += 1
                return
            name = b[ptr:].decode('utf-16le').split('\0', 1)[0]
            if op == 35:  # FileDelete: object identity can be recycled.
                self.files.pop(obj, None)
            else:
                self.put(self.files, obj, normalize(name), 'file_map')
        elif provider == DISK and op in (12, 13, 15):
            if ver not in (2, 3):
                self.counts['decode_unsupported.events'] += 1
                return
            irp = struct.unpack_from('<' + p, b)[0]
            if ver >= 3:
                tid = struct.unpack_from('<I', b, ptr)[0]
            self.put(self.irps, irp, tid, 'irp_map')
        elif provider == DISK and op in (10, 11):
            if ver not in (2, 3):
                self.counts['decode_unsupported.events'] += 1
                return
            disk, flags, size, _ = struct.unpack_from('<IIII', b)
            obj, irp = struct.unpack_from('<' + p * 2, b, 24)
            issuing = self.irps.pop(irp, None)
            if ver >= 3:
                issuing = struct.unpack_from('<I', b, 32 + 2 * ptr)[0]
            owner = self.threads.get(issuing)
            op = 'read' if op == 10 else 'write'
            base = 'disk.' + op
            self.add_io(base + '.all', size)
            self.add_io(base + '.disk_' + str(disk), size)
            category = self.category(obj)
            self.add_io(base + '.' + category, size)
            scope = ('target_process' if owner == self.pid and self.pid is not None
                     else 'unknown_process' if owner is None else 'other_process')
            self.add_io(base + '.' + scope, size)
            self.add_io(base + '.' + scope + '.' + category, size)
            if flags & 2:
                self.add_io(base + '.paging_irp', size)
                self.add_io(base + '.paging_irp.' + scope, size)
        elif provider == FAULT and op == 32:
            if ver not in (2, 3):
                self.counts['decode_unsupported.events'] += 1
                return
            obj = struct.unpack_from('<' + p, b, 16 + ptr)[0]
            thread, size = struct.unpack_from('<II', b, 16 + 2 * ptr)
            owner = self.threads.get(thread)
            scope = ('target_process' if owner == self.pid and self.pid is not None
                     else 'unknown_process' if owner is None else 'other_process')
            self.add_io('hardfault.all', size)
            self.add_io('hardfault.' + scope + '.' + self.category(obj), size)

    def snapshot(self):
        with self.lock:
            return {'counts': dict(self.counts), 'schemas': dict(self.schemas),
                    'map_sizes': {k: len(getattr(self, k)) for k in ('files', 'threads', 'irps')},
                    'target_pid': self.pid, 'target_nt_path': self.path}


U32 = C.c_uint32
U64 = C.c_uint64
U16 = C.c_uint16
U8 = C.c_uint8


class GUID(C.Structure):
    _fields_ = [('data', U8 * 16)]

    @classmethod
    def make(cls, value):
        return cls((U8 * 16).from_buffer_copy(uuid.UUID(value).bytes_le))


class WNODE(C.Structure):
    _fields_ = [('BufferSize', U32), ('ProviderId', U32), ('HistoricalContext', U64),
                ('TimeStamp', U64), ('Guid', GUID), ('ClientContext', U32), ('Flags', U32)]


class Properties(C.Structure):
    _fields_ = [('Wnode', WNODE)] + [(k, U32) for k in (
        'BufferSize', 'MinimumBuffers', 'MaximumBuffers', 'MaximumFileSize',
        'LogFileMode', 'FlushTimer', 'EnableFlags', 'AgeLimit', 'NumberOfBuffers',
        'FreeBuffers', 'EventsLost', 'BuffersWritten', 'LogBuffersLost',
        'RealTimeBuffersLost')] + [('LoggerThreadId', C.c_void_p),
                                  ('LogFileNameOffset', U32), ('LoggerNameOffset', U32)]


class Descriptor(C.Structure):
    _fields_ = [('Id', U16), ('Version', U8), ('Channel', U8), ('Level', U8),
                ('Opcode', U8), ('Task', U16), ('Keyword', U64)]


class Header(C.Structure):
    _fields_ = [(k, U16) for k in ('Size', 'HeaderType', 'Flags', 'EventProperty')] + [
        ('ThreadId', U32), ('ProcessId', U32), ('TimeStamp', U64), ('ProviderId', GUID),
        ('EventDescriptor', Descriptor), ('ProcessorTime', U64), ('ActivityId', GUID)]


class Record(C.Structure):
    _fields_ = [('EventHeader', Header), ('BufferContext', U32),
                ('ExtendedDataCount', U16), ('UserDataLength', U16),
                ('ExtendedData', C.c_void_p), ('UserData', C.c_void_p), ('UserContext', C.c_void_p)]


class ClassicEvent(C.Structure):
    _fields_ = [('Header', U64 * 6), ('InstanceId', U32), ('ParentInstanceId', U32),
                ('ParentGuid', GUID), ('MofData', C.c_void_p), ('MofLength', U32), ('BufferContext', U32)]


class LogHeader(C.Structure):
    _fields_ = [(k, U32) for k in ('BufferSize', 'Version', 'ProviderVersion', 'NumberOfProcessors')] + [
        ('EndTime', U64)] + [(k, U32) for k in ('TimerResolution', 'MaximumFileSize',
        'LogFileMode', 'BuffersWritten', 'StartBuffers', 'PointerSize', 'EventsLost', 'CpuSpeedInMHz')] + [
        ('LoggerName', C.c_void_p), ('LogFileName', C.c_void_p), ('TimeZone', U8 * 172),
        ('BootTime', U64), ('PerfFreq', U64), ('StartTime', U64), ('ReservedFlags', U32), ('BuffersLost', U32)]


class Logfile(C.Structure):
    _fields_ = [('LogFileName', C.c_wchar_p), ('LoggerName', C.c_wchar_p),
                ('CurrentTime', U64), ('BuffersRead', U32), ('ProcessTraceMode', U32),
                ('CurrentEvent', ClassicEvent), ('LogfileHeader', LogHeader),
                ('BufferCallback', C.c_void_p), ('BufferSize', U32), ('Filled', U32),
                ('EventsLost', U32), ('EventRecordCallback', C.c_void_p),
                ('IsKernelTrace', U32), ('Context', C.c_void_p)]


class Trace:
    def __init__(self, aggregate):
        if os.name != 'nt' or C.sizeof(C.c_void_p) != 8:
            raise RuntimeError('64-bit Windows Python required')
        self.aggregate = aggregate
        self.name = 'EightzoomOverram-' + str(uuid.uuid4())
        self.dll = C.WinDLL('advapi32', use_last_error=True)
        self.dll.StartTraceW.argtypes = [C.POINTER(U64), C.c_wchar_p, C.POINTER(Properties)]
        self.dll.ControlTraceW.argtypes = [U64, C.c_wchar_p, C.POINTER(Properties), U32]
        self.dll.OpenTraceW.argtypes = [C.POINTER(Logfile)]
        self.dll.OpenTraceW.restype = U64
        self.dll.ProcessTrace.argtypes = [C.POINTER(U64), U32, C.c_void_p, C.c_void_p]
        self.dll.CloseTrace.argtypes = [U64]
        self.handle = U64()
        self.consumer = None
        self.started = False
        self.status = None
        self.callback_errors = 0
        self.callback_error = None
        self.buffer = C.create_string_buffer(C.sizeof(Properties) + 1024)
        self.props = Properties.from_buffer(self.buffer)
        p = self.props
        p.Wnode.BufferSize = len(self.buffer)
        p.Wnode.Guid = GUID.make(str(uuid.uuid4()))
        p.Wnode.ClientContext = 1  # QPC; ProcessTrace converts to FILETIME.
        p.Wnode.Flags = 0x20000
        p.BufferSize, p.MinimumBuffers, p.MaximumBuffers = 64, 64, 128
        p.LogFileMode = 0x02000100  # SYSTEM_LOGGER | REAL_TIME, no ETL
        p.FlushTimer = 1
        p.EnableFlags = 0x10002702  # NO_SYSCONFIG|HARD_FAULTS|DISK_INIT|FILE_NAME|DISK|THREAD
        p.LoggerNameOffset = C.sizeof(Properties)
        name = C.create_unicode_buffer(self.name)
        C.memmove(C.addressof(self.buffer) + p.LoggerNameOffset, name, C.sizeof(name))
        self.logfile = Logfile()
        self.callback = C.WINFUNCTYPE(None, C.POINTER(Record))(self.on_event)

    def on_event(self, pointer):
        try:
            e = pointer.contents
            h = e.EventHeader
            provider = str(uuid.UUID(bytes_le=bytes(h.ProviderId.data)))
            if provider not in (DISK, FILE, FAULT, THREAD):
                return
            self.aggregate.event(provider, h.EventDescriptor.Opcode,
                                 h.EventDescriptor.Version, 4 if h.Flags & 0x20 else 8,
                                 h.ThreadId, h.ProcessId,
                                 C.string_at(e.UserData, e.UserDataLength))
        except BaseException as exc:
            self.callback_errors += 1
            self.callback_error = repr(exc)

    def start(self):
        status = self.dll.StartTraceW(C.byref(self.handle), self.name, C.byref(self.props))
        if status:
            raise OSError(f'StartTraceW={status}')
        self.started = True
        try:
            self.logfile.LoggerName = self.name
            self.logfile.ProcessTraceMode = 0x10000100
            self.logfile.EventRecordCallback = C.cast(self.callback, C.c_void_p)
            self.consumer = self.dll.OpenTraceW(C.byref(self.logfile))
            if self.consumer == 0xffffffffffffffff:
                self.consumer = None
                raise C.WinError(C.get_last_error())
            self.thread = threading.Thread(target=self.process, daemon=True)
            self.thread.start()
        except BaseException:
            self.stop()
            raise

    def process(self):
        handle = U64(self.consumer)
        self.status = self.dll.ProcessTrace(C.byref(handle), 1, None, None)

    def stats(self, query=True):
        status = self.dll.ControlTraceW(self.handle, self.name, C.byref(self.props), 0) if query else 0
        p = self.props
        return {'query_status': status, 'events_lost': p.EventsLost,
                'log_buffers_lost': p.LogBuffersLost, 'realtime_buffers_lost': p.RealTimeBuffersLost,
                'buffers_allocated': p.NumberOfBuffers, 'callback_errors': self.callback_errors,
                'last_callback_error': self.callback_error, 'process_trace_status': self.status}

    def stop(self):
        if not self.started:
            return
        status = self.dll.ControlTraceW(self.handle, self.name, C.byref(self.props), 1)
        self.started = False
        if self.consumer is not None:
            self.thread.join(timeout=10)
            self.dll.CloseTrace(self.consumer)
            self.consumer = None
            self.thread.join(timeout=2)
        if status not in (0, 4201):
            raise OSError(f'own ControlTrace STOP={status}; session={self.name}')


def nt_path(path):
    if path.startswith('\\Device\\'):
        return path
    path = os.path.abspath(path)
    drive, tail = os.path.splitdrive(path)
    if drive:
        out = C.create_unicode_buffer(32768)
        dll = C.WinDLL('kernel32', use_last_error=True)
        dll.QueryDosDeviceW.argtypes = [C.c_wchar_p, C.c_wchar_p, U32]
        if not dll.QueryDosDeviceW(drive, out, len(out)):
            raise C.WinError(C.get_last_error())
        return out.value + tail
    raise ValueError('target must have a local drive-letter path')


def atomic_json(path, value):
    tmp = Path(str(path) + '.tmp')
    tmp.write_text(json.dumps(value, allow_nan=False), encoding='utf-8')
    os.replace(tmp, path)


def main():
    from datetime import datetime, timezone
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('pid-file', 'output', 'stop-file', 'ready-file'):
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--deadline', default='2026-11-24T11:04:52+00:00')
    p.add_argument('--interval', type=float, default=5)
    args = p.parse_args()
    deadline = min(datetime.fromisoformat(args.deadline.replace('Z', '+00:00')).timestamp(),
                   datetime(2026, 11, 24, 11, 4, 52, tzinfo=timezone.utc).timestamp())
    if not 1 <= args.interval <= 60:
        p.error('--interval must be 1..60 seconds')
    a, trace = Aggregate(), None
    args.output.parent.mkdir(parents=True, exist_ok=True)
    last_target, next_write = None, 0
    def record(kind, **extra):
        value = {'kind': kind, 'utc': datetime.now(timezone.utc).isoformat(), **extra}
        if kind == 'window' and args.output.exists() and args.output.stat().st_size > MAX_OUTPUT:
            raise RuntimeError('ETW JSONL output reached 64MiB safety bound')
        with args.output.open('a', encoding='utf-8') as out:
            out.write(json.dumps(value, allow_nan=False) + '\n')
    try:
        if time.time() >= deadline:
            raise RuntimeError('absolute deadline already reached')
        trace = Trace(a)
        trace.start()
        ready = {'session_running': True, 'target_pid': None, 'session_name': trace.name,
                 'collector_pid': os.getpid(), 'mode': 'fullrun_realtime',
                 'kernel_buffers_max_bytes': 128 * 64 * 1024, 'deadline_epoch': deadline}
        atomic_json(args.ready_file, ready)
        record('start', **ready, limitations=__doc__)
        while time.time() < deadline and not args.stop_file.exists():
            if args.pid_file.exists():
                try:
                    raw = args.pid_file.read_text(encoding='utf-8-sig')
                    if raw != last_target:
                        target = json.loads(raw)
                        a.set_target(target['pid'], target.get('thread_id'), nt_path(target['path']))
                        ready['target_pid'] = a.pid
                        atomic_json(args.ready_file, ready)
                        last_target = raw
                        record('target', **a.snapshot())
                except (json.JSONDecodeError, PermissionError):
                    pass  # writer may not use atomic replacement
            if trace.status is not None:
                raise RuntimeError(f'ProcessTrace ended unexpectedly: {trace.status}')
            if trace.callback_errors:
                raise RuntimeError(f'event callback failed: {trace.callback_error}')
            if time.monotonic() >= next_write:
                record('window', **a.snapshot(), trace=trace.stats())
                next_write = time.monotonic() + args.interval
            time.sleep(0.1)
    except BaseException as exc:
        record('error', error=repr(exc))
        raise
    finally:
        if trace:
            trace.stop()
            record('final', **a.snapshot(), trace=trace.stats(query=False), session_name=trace.name)
        atomic_json(args.ready_file, {'session_running': False, 'target_pid': a.pid})


if __name__ == '__main__':
    main()
