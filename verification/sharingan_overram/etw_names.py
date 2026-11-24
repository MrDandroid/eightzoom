"""Bounded naming-only ETW rundown snapshot; no target-file reads.

Snapshots establish pointer/name identity during their own interval only.
Joining older object counters assumes no unobserved pointer reuse between
snapshots. A snapshot cannot establish a continuous object lifetime.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import struct
import time
from .etw import Trace, FILE, normalize, nt_path


class Names:
    def __init__(self, objects, target):
        self.objects, self.target = objects, target
        self.observations = []
        self.overflow = 0

    def event(self, provider, opcode, version, ptr, tid, pid, data):
        if provider != FILE or opcode not in (0, 32, 35, 36) or version not in (1, 2, 3) or len(data) > 4096:
            return
        obj = struct.unpack_from('<Q' if ptr == 8 else '<I', data)[0]
        name = normalize(data[ptr:].decode('utf-16le', errors='replace').split('\0', 1)[0])
        if obj in self.objects or name == self.target:
            if len(self.observations) >= 4096:
                self.overflow += 1
                return
            self.observations.append({'obj': hex(obj), 'name': name, 'opcode': opcode,
                                      'observed_epoch': time.time()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if datetime.now(timezone.utc) >= datetime(2026, 11, 24, 11, 4, 52, tzinfo=timezone.utc):
        raise RuntimeError('hard deadline reached')
    target = json.loads((args.root / 'target.json').read_text(encoding='utf-8-sig'))
    # Read only the last bounded window, never scan the full growing JSONL.
    with (args.root / 'etw-objects.jsonl').open('rb') as stream:
        stream.seek(0, 2)
        end = stream.tell()
        stream.seek(max(0, end - 2000000))
        rows = stream.read().splitlines()
    window = next(json.loads(row) for row in reversed(rows) if row.endswith(b'}'))
    objects = {int(item['file_object'], 16) for item in window.get('target_objects', [])}
    a = Names(objects, normalize(nt_path(target['path'])))
    t = Trace(a)
    t.props.EnableFlags = 0x12000300  # NO_SYSCONFIG | FILE_IO | DISK_FILE_IO | DISK_IO
    start = time.time()
    try:
        t.start()
        time.sleep(0.25)
    finally:
        t.stop()
    value = {'session_name': t.name, 'start_epoch': start, 'end_epoch': time.time(),
             'target_pid': target['pid'], 'reference_window_epoch': window.get('epoch'),
             'reference_objects': [hex(obj) for obj in sorted(objects)],
             'name_observations': a.observations, 'overflow': a.overflow,
             'trace': t.stats(query=False), 'limitations': __doc__,
             'module_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    text = json.dumps(value, indent=2)
    if len(text.encode()) > 1000000:
        raise RuntimeError('snapshot exceeds 1MB output bound')
    args.output.write_text(text, encoding='utf-8')
    print(json.dumps(value))


if __name__ == '__main__':
    main()
