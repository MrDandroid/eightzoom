"""Ten-second supplementary ETW sample. Does not query workload files or alter main trace."""
import argparse
from collections import Counter
import json
from pathlib import Path
import struct
import time
from .etw import Aggregate, Trace, DISK, FILE, FAULT, normalize, nt_path


class Diagnostic(Aggregate):
    def __init__(self):
        super().__init__()
        self.names = {}
        self.interesting_names = []
        self.objects = Counter()
        self.samples = []
        self.name_opcodes = Counter()

    def event(self, provider, opcode, version, ptr, tid, pid, data):
        super().event(provider, opcode, version, ptr, tid, pid, data)
        p = '<Q' if ptr == 8 else '<I'
        with self.lock:
            if provider == FILE and opcode in (0, 32, 35, 36) and len(data) <= 4096:
                obj = struct.unpack_from(p, data)[0]
                name = data[ptr:].decode('utf-16le', errors='replace').split('\0', 1)[0]
                self.name_opcodes[opcode] += 1
                if len(self.names) < 16384 or obj in self.names:
                    self.names[obj] = {'name': name, 'last_opcode': opcode, 'time': time.time()}
                if normalize(name) == self.path and len(self.interesting_names) < 100:
                    self.interesting_names.append({'obj': hex(obj), 'name': name, 'opcode': opcode})
            elif (provider == DISK and opcode in (10, 11) and version == 3) or (provider == FAULT and opcode == 32 and version == 2):
                if provider == DISK:
                    obj = struct.unpack_from(p, data, 24)[0]
                    thread = struct.unpack_from('<I', data, 32 + 2 * ptr)[0]
                    size = struct.unpack_from('<I', data, 8)[0]
                    offset = struct.unpack_from('<Q', data, 16)[0]
                    kind = 'disk_read' if opcode == 10 else 'disk_write'
                else:
                    obj = struct.unpack_from(p, data, 16 + ptr)[0]
                    thread, size = struct.unpack_from('<II', data, 16 + 2 * ptr)
                    offset = struct.unpack_from('<Q', data, 8)[0]
                    kind = 'hardfault'
                if self.threads.get(thread) == self.pid:
                    if len(self.objects) < 256 or (kind, obj) in self.objects:
                        self.objects[kind, obj] += 1
                    if len(self.samples) < 100:
                        self.samples.append({'kind': kind, 'obj': hex(obj), 'thread': thread, 'bytes': size,
                                             'offset': offset, 'name_at_event': self.names.get(obj),
                                             'time': time.time()})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pid-file', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    target = json.loads(args.pid_file.read_text(encoding='utf-8-sig'))
    a = Diagnostic()
    a.set_target(target['pid'], target.get('thread_id'), nt_path(target['path']))
    t = Trace(a)
    # FILE_IO additionally requests FileIo bookkeeping/rundown; no FILE_IO_INIT.
    t.props.EnableFlags |= 0x02000000
    started = time.time()
    try:
        t.start()
        time.sleep(10)
    finally:
        t.stop()
    value = {'session_name': t.name, 'start_epoch': started, 'end_epoch': time.time(),
             'trace': t.stats(query=False), 'aggregate': a.snapshot(),
             'name_opcodes': dict(a.name_opcodes), 'target_names': a.interesting_names,
             'target_objects': [{'kind': kind, 'obj': hex(obj), 'events': count,
                                 'latest_name_including_deleted': a.names.get(obj)}
                                for (kind, obj), count in a.objects.items()],
             'samples': a.samples}
    text = json.dumps(value, indent=2)
    if len(text.encode()) > 1000000:
        raise RuntimeError('diagnostic log exceeds bound')
    args.output.write_text(text, encoding='utf-8')
    print(json.dumps({k: value[k] for k in ('trace', 'name_opcodes', 'target_names', 'target_objects')}))


if __name__ == '__main__':
    main()
