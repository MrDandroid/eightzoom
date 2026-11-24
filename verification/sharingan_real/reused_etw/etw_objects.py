"""Supplementary bounded FileObject aggregation; does not change the primary trace.

Coverage starts at this collector's start, not at the workload's start. Names
may only arrive on final FileRundown. Unknown names stay unknown. A final name
join assumes no unobserved FileObject reuse; name conflicts are reported and
excluded from classified totals. Disk and hardfault bytes are separate layers.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import struct
import time
from .etw import Aggregate, Trace, DISK, FILE, FAULT, normalize, nt_path, atomic_json


class Objects(Aggregate):
    def __init__(self):
        super().__init__()
        self.objects = {}
        self.names = {}
        self.conflicts = set()
        self.extra = Counter()

    def event(self, provider, opcode, version, ptr, tid, pid, data):
        # Keep standard per-process/device counters and thread lifetime tracking.
        super().event(provider, opcode, version, ptr, tid, pid, data)
        p = '<Q' if ptr == 8 else '<I'
        with self.lock:
            if provider == FILE and opcode in (0, 32, 35, 36) and len(data) <= 4096:
                obj = struct.unpack_from(p, data)[0]
                name = normalize(data[ptr:].decode('utf-16le', errors='replace').split('\0', 1)[0])
                relevant = obj in self.objects or name == self.path or name.rsplit('\\', 1)[-1] in ('pagefile.sys', 'swapfile.sys')
                if relevant:
                    old = self.names.get(obj)
                    if old and old['name'] != name:
                        self.conflicts.add(obj)
                    if len(self.names) < 2048 or obj in self.names:
                        self.names[obj] = {'name': name, 'opcode': opcode, 'observed_epoch': time.time()}
                    else:
                        self.extra['name_overflow'] += 1
                return
            if provider == DISK and opcode in (10, 11) and version == 3:
                obj = struct.unpack_from(p, data, 24)[0]
                thread = struct.unpack_from('<I', data, 32 + 2 * ptr)[0]
                size = struct.unpack_from('<I', data, 8)[0]
                kind = 'disk_read' if opcode == 10 else 'disk_write'
            elif provider == FAULT and opcode == 32 and version == 2:
                obj = struct.unpack_from(p, data, 16 + ptr)[0]
                thread, size = struct.unpack_from('<II', data, 16 + 2 * ptr)
                kind = 'hardfault'
            else:
                return
            if self.threads.get(thread) != self.pid:
                return
            now = time.time()
            if obj not in self.objects:
                if len(self.objects) >= 1024:
                    self.extra[kind + '_object_overflow_events'] += 1
                    self.extra[kind + '_object_overflow_bytes'] += size
                    return
                self.objects[obj] = {'first_epoch': now, 'last_epoch': now, 'counts': Counter()}
            value = self.objects[obj]
            value['last_epoch'] = now
            value['counts'][kind + '_events'] += 1
            value['counts'][kind + '_bytes'] += size

    def object_snapshot(self):
        with self.lock:
            result, joined = [], Counter()
            for obj, value in self.objects.items():
                name = self.names.get(obj)
                category = ('ambiguous_reused_object' if obj in self.conflicts else
                            'unknown_file' if not name else
                            'target_file' if name['name'] == self.path else
                            'pagefile' if name['name'].rsplit('\\', 1)[-1] in ('pagefile.sys', 'swapfile.sys') else
                            'other_file')
                counts = dict(value['counts'])
                for key, amount in counts.items():
                    joined[category + '.' + key] += amount
                result.append({'file_object': hex(obj), 'category': category, 'observed_name': name,
                               'first_epoch': value['first_epoch'], 'last_epoch': value['last_epoch'], 'counts': counts})
            return {'target_objects': result, 'joined_counts': dict(joined), 'extra': dict(self.extra),
                    'name_join_caveat': 'Names can arrive at end-rundown. Unobserved FileObject reuse cannot be excluded; conflicting observed names are ambiguous.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('pid-file', 'output', 'stop-file', 'ready-file'):
        parser.add_argument('--' + key, type=Path, required=True)
    args = parser.parse_args()
    target = json.loads(args.pid_file.read_text(encoding='utf-8-sig'))
    a = Objects()
    a.set_target(target['pid'], target.get('thread_id'), nt_path(target['path']))
    t = Trace(a)
    t.props.EnableFlags |= 0x02000000
    deadline = datetime(2026, 11, 24, 11, 4, 52, tzinfo=timezone.utc).timestamp()
    start = time.time()
    ready = {'collector_pid': os.getpid(), 'session_name': t.name, 'session_running': False,
             'target_pid': a.pid, 'coverage_start_epoch': start, 'deadline_epoch': deadline}
    def write(kind, **extra):
        record = {'kind': kind, 'utc': datetime.now(timezone.utc).isoformat(),
                  'epoch': time.time(), 'coverage_start_epoch': start, **extra}
        if kind == 'window' and args.output.exists() and args.output.stat().st_size > 64 * 1024 * 1024:
            raise RuntimeError('supplementary output exceeded 64MiB bound')
        with args.output.open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(record) + '\n')
    try:
        if time.time() >= deadline or args.stop_file.exists():
            raise RuntimeError('deadline/stop already reached')
        t.start()
        ready['session_running'] = True
        atomic_json(args.ready_file, ready)
        write('start', **{k: v for k, v in ready.items() if k != 'coverage_start_epoch'},
              limitations=__doc__, enable_flags=t.props.EnableFlags,
              prior_workload_file_attribution='UNKNOWN; this supplementary collector did not cover earlier workload activity')
        next_write = 0
        while time.time() < deadline and not args.stop_file.exists() and not args.stop_file.with_name('STOP').exists():
            if t.status is not None or t.callback_errors:
                raise RuntimeError(f'ETW consumer ended/failed: status={t.status}, error={t.callback_error}')
            if time.monotonic() >= next_write:
                write('window', **a.object_snapshot(), aggregate=a.snapshot(), trace=t.stats())
                next_write = time.monotonic() + 5
            time.sleep(0.1)
    except BaseException as exc:
        write('error', error=repr(exc))
        raise
    finally:
        t.stop()
        write('final', **a.object_snapshot(), aggregate=a.snapshot(), trace=t.stats(query=False))
        ready['session_running'] = False
        atomic_json(args.ready_file, ready)


if __name__ == '__main__':
    main()
